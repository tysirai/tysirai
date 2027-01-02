"""Hosts in the user configuration.

Logical names are resolved through the hosts of `~/.tysirai/config.yaml`, in order:

    hosts:
      - {name: local, kind: filesystem, root: ~/.tysirai/store}
      - {name: hf, kind: huggingface, namespace: tysirai}

An installed package can add other kinds (`tysirai.hosts.kinds`). Such a host needs
`organizations`, the names it may answer for, and has the settings of its kind:

      - {name: lab, kind: labstore, organizations: [my-lab], server: "https://store.example.org"}

The same file names the core catalog (`tysirai.catalog.source`; by default the
`tysirai/catalog` version this release was built for), lists the dataset catalogs searched
before it, and the folders where local copies of datasets are looked for:

    catalog: tysirai/catalog
    catalogs: [~/my_catalog]
    data_roots: [/data/datasets, ~/datasets]

`publishers` limits the organizations that `hf://` addresses may load from (`TYSIRAI_PUBLISHERS`,
names separated by commas, replaces it); without it, any organization:

    publishers: [tysirai, my-lab]

`weights` lists folders with copies of weights that a graph reads from another repository
(`TYSIRAI_WEIGHTS`, folders separated as in `PATH`, replaces it; `tysirai.hosts.pinned`):

    weights: [/shared/weights]

`TYSIRAI_HOME` replaces `~/.tysirai`. Without a configuration file, or without `hosts` in it,
these two hosts are the default (`hosts: []` means none); without a file, there is no extra
catalog and no data root. The cache of fetched items lives in the user cache folder given by
`platformdirs`.

Built on: pydantic, PyYAML, platformdirs.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from platformdirs import user_cache_dir
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from tysirai.core.schema import load_yaml
from tysirai.hosts.names import redact_text

CONFIG_FILE = "config.yaml"


class ConfigError(ValueError):
    """The user configuration is invalid."""


BUILT_IN = ("filesystem", "huggingface")
"""The kinds of hosts of TysirAI itself."""


class HostConfig(BaseModel):
    """One host: a name, a backend kind and its settings."""

    model_config = ConfigDict(extra="allow")  # the settings of a kind from a package

    name: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_-]+$")
    kind: str = Field(min_length=1)
    """`filesystem`, `huggingface`, or a kind of an installed package."""
    root: str | None = None
    """Root folder or fsspec URL, for `filesystem` hosts."""
    namespace: str | None = None
    """Organization on the host, for `huggingface` hosts."""
    token_env: str | None = None
    """Name of the environment variable that holds a token; never the token itself."""
    organizations: list[str] | None = None
    """The organizations whose names the host may answer, for a kind from a package."""

    @property
    def settings(self) -> dict[str, Any]:
        """What the configuration gives to a kind from a package: all but the name, the kind and
        the organizations."""
        ours = {"name", "kind", "organizations"}
        given = {k: getattr(self, k) for k in self.model_fields_set - ours}
        return {**given, **(self.model_extra or {})}

    @model_validator(mode="after")
    def _check_settings(self) -> HostConfig:
        if self.kind not in BUILT_IN:
            if not self.organizations:
                raise ValueError(
                    f"host {self.name!r}: a host of the kind {self.kind!r} needs 'organizations', "
                    "the names it may answer for"
                )
            if "tysirai" in {o.casefold() for o in self.organizations}:
                raise ValueError(
                    f"host {self.name!r}: the names of 'tysirai' come only from the kinds "
                    f"{list(BUILT_IN)}"
                )
            return self
        if extra := sorted({*(self.model_extra or {})} | self.model_fields_set & {"organizations"}):
            raise ValueError(f"host {self.name!r}: {extra} are not settings of {self.kind!r}")
        if self.kind == "filesystem" and not self.root:
            raise ValueError(f"host {self.name!r}: a filesystem host needs 'root'")
        if self.kind == "huggingface" and self.root:
            raise ValueError(f"host {self.name!r}: 'root' is only for filesystem hosts")
        return self


class UserConfig(BaseModel):
    """The user configuration: hosts in resolution order, catalogs and data roots."""

    model_config = ConfigDict(extra="forbid")

    hosts: list[HostConfig] = Field(default_factory=list)
    catalog: str | None = None
    """The core catalog: a logical name (`tysirai/catalog`, `tysirai/catalog@v3`), an `hf://`
    address or a `file://` folder; `None` for the default (`tysirai.catalog.source`)."""
    catalogs: list[str] = Field(default_factory=list)
    """Folders of dataset cards, searched in order before the core catalog."""
    data_roots: list[str] = Field(default_factory=list)
    """Folders scanned for local copies of datasets by `tysirai data scan`."""
    publishers: list[str] | None = None
    """The organizations that `hf://` addresses may load from; `None` for any."""
    weights: list[str] = Field(default_factory=list)
    """Folders with files of other repositories, as `<folder>/<org>/<name>/<path>`."""

    @model_validator(mode="after")
    def _unique_names(self) -> UserConfig:
        names = [h.name for h in self.hosts]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(f"host names must be unique, repeated: {dupes}")
        return self


def home() -> Path:
    """The TysirAI folder: `TYSIRAI_HOME`, or `~/.tysirai`."""
    env = os.environ.get("TYSIRAI_HOME")
    return Path(env).expanduser() if env else Path.home() / ".tysirai"


def cache_dir() -> Path:
    """Folder for fetched items: `TYSIRAI_CACHE`, or the user cache folder of the platform."""
    env = os.environ.get("TYSIRAI_CACHE")
    return Path(env).expanduser() if env else Path(user_cache_dir("tysirai", appauthor=False))


def weight_folders() -> list[Path]:
    """The folders of the user with files of other repositories: `TYSIRAI_WEIGHTS` (separated as
    in `PATH`), else `weights` of `config.yaml`."""
    env = os.environ.get("TYSIRAI_WEIGHTS")
    folders = load_config().weights if env is None else env.split(os.pathsep)
    return [Path(f.strip()).expanduser() for f in folders if f.strip()]


def check_publisher(org: str, address: str) -> None:
    """Refuse `address` when its organization `org` is not in the allowed publishers:
    `TYSIRAI_PUBLISHERS` (names separated by commas), else `publishers` of `config.yaml`."""
    env = os.environ.get("TYSIRAI_PUBLISHERS")
    if env is not None:
        allowed, setting = [n.strip() for n in env.split(",") if n.strip()], "TYSIRAI_PUBLISHERS"
    else:
        listed = load_config().publishers
        if listed is None:
            return
        allowed, setting = listed, f"publishers ({CONFIG_FILE})"
    if org.casefold() not in {n.casefold() for n in allowed}:  # Hub names ignore case
        raise PublisherError(f"{address}: the publisher {org!r} is not in {setting}")


class PublisherError(ValueError):
    """A model of an organization that the settings do not allow."""


def default_config() -> UserConfig:
    """Hosts used when there is no configuration file: a local store, then Hugging Face."""
    return UserConfig(
        hosts=[
            HostConfig(name="local", kind="filesystem", root=str(home() / "store")),
            HostConfig(name="hf", kind="huggingface", namespace="tysirai"),
        ]
    )


def load_config(path: str | Path | None = None) -> UserConfig:
    """Load the user configuration; return the defaults if the file does not exist."""
    file = Path(path) if path is not None else home() / CONFIG_FILE
    if not file.is_file():
        if path is not None:
            raise ConfigError(f"{file} not found")
        return default_config()
    try:
        data = load_yaml(file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ConfigError(
            f"{file}: cannot read the configuration: {redact_text(str(exc))}"
        ) from None
    if data is None:  # an empty file
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{file}: the configuration must be a mapping")
    try:
        config = UserConfig.model_validate(data)
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']}" for e in exc.errors()
        )
        raise ConfigError(f"{file}: {details}") from None
    if "hosts" not in data:  # a file that sets only catalogs or data roots keeps the defaults
        config.hosts = default_config().hosts
    for host in config.hosts:
        if host.root and "://" not in host.root:
            host.root = str(Path(host.root).expanduser())
    config.catalogs = [str(Path(p).expanduser()) for p in config.catalogs]
    config.data_roots = [str(Path(p).expanduser()) for p in config.data_roots]
    return config
