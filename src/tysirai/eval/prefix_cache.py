"""Cache of the outputs of a protocol prefix graph.

The prefix of the age protocols (face detection and alignment) gives the same crops for every
model, so it runs once per dataset: its outputs are kept per sample in the local cache folder,
`<TYSIRAI_CACHE>/prefix/<key>/`, as `safetensors` shards written batch by batch.

The key is the hash of the prefix graph, the outputs that the protocol reads from it, the media
column fed to it, the dataset (its card, the variant of the copy and the files of the splits
with their SHA-256 and the variant of the copy of each split), the resolved versions of the
prefix node types, the hash of the weights of the built prefix and the device type, so a change
of any of them starts a new cache. A prefix with randomly initialized weights gets a new key on
each run, so its outputs are never reused. The prefix must give each sample the same output
whatever the other samples of its batch; outputs of different shapes are not read from the
cache. The cache is safe to delete.

For a dataset whose card lists every file (`dataset-card/3`), the key has the card in place of the
files of the split, so all splits and folds share one cache (`tysirai data prepare`).

The files of a split are hashed, not the files they point to: an image column that holds only
the paths of local image files is not covered, and the cache must be deleted when those images
change.

Built on: safetensors.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tysirai.files import replace
from tysirai.hosts.config import cache_dir
from tysirai.runs.store import canonical_hash


def prefix_key(
    prefix_doc: dict[str, Any],
    types: dict[str, str],
    reads: dict[str, Any],
    data: dict[str, Any],
    device: str,
    *,
    weights: str = "",
) -> str:
    """The cache key of a prefix graph: `types` maps its nodes to their resolved versioned
    types, `reads` names what the protocol takes from it (the output, the found flag, the media
    column), `data` identifies the dataset entry (card, variant, files of the splits), `device`
    is the device type, `weights` the hash of the weights of the built prefix."""
    return canonical_hash(
        {
            "prefix": canonical_hash(prefix_doc),
            "types": types,
            "reads": reads,
            "data": data,
            "device": device,
            "weights": weights,
        }
    )


class PrefixCache:
    """Per-sample outputs (a tensor and a found flag) of one prefix on one dataset entry."""

    def __init__(self, key: str, root: Path | None = None) -> None:
        self.key = key
        self.folder = (root if root is not None else cache_dir() / "prefix") / key
        self._where: dict[str, Path] = {}
        for shard in sorted(self.folder.glob("*.safetensors")):
            with safe_open(shard, "pt") as f:
                for name in f.keys():  # noqa: SIM118  (safe_open is not a mapping)
                    if name.startswith("out/"):
                        self._where[name[4:]] = shard

    def __len__(self) -> int:
        return len(self._where)

    def __contains__(self, sample_id: str) -> bool:
        return sample_id in self._where

    def found(self, sample_ids: list[str]) -> list[bool]:
        """The found flags of samples that are in the cache, without their outputs."""
        by_shard: dict[Path, list[str]] = {}
        for sid in sample_ids:
            by_shard.setdefault(self._where[sid], []).append(sid)
        flags: dict[str, bool] = {}
        for shard, sids in by_shard.items():
            with safe_open(shard, "pt") as f:
                flags |= {sid: bool(f.get_tensor(f"found/{sid}")) for sid in sids}
        return [flags[sid] for sid in sample_ids]

    def get(self, sample_ids: list[str]) -> dict[str, tuple[torch.Tensor, bool]]:
        """The cached outputs of the given samples that are in the cache."""
        by_shard: dict[Path, list[str]] = {}
        for sid in sample_ids:
            if sid in self._where:
                by_shard.setdefault(self._where[sid], []).append(sid)
        found: dict[str, tuple[torch.Tensor, bool]] = {}
        for shard, sids in by_shard.items():
            with safe_open(shard, "pt") as f:
                for sid in sids:
                    found[sid] = (f.get_tensor(f"out/{sid}"), bool(f.get_tensor(f"found/{sid}")))
        return found

    def put(self, outputs: dict[str, tuple[torch.Tensor, bool]]) -> None:
        """Store the outputs of some samples as one new shard."""
        if not outputs:
            return
        tensors: dict[str, torch.Tensor] = {}
        for sid, (out, ok) in outputs.items():
            tensors[f"out/{sid}"] = out.detach().cpu().contiguous()
            tensors[f"found/{sid}"] = torch.tensor(ok, dtype=torch.bool)
        self.folder.mkdir(parents=True, exist_ok=True)
        shard = self.folder / f"{uuid.uuid4().hex}.safetensors"
        tmp = shard.with_suffix(".tmp")
        save_file(tensors, str(tmp))
        replace(tmp, shard)  # a reader never sees a half-written shard
        for sid in outputs:
            self._where[sid] = shard
