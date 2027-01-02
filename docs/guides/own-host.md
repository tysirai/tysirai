# Your own host

TysirAI loads models from a local folder store and from Hugging Face. An installed package can add another kind of host, such as the store of a laboratory. Names, cards and runs stay the same.

## 1. Use a host of a package

Install the package, then name its kind in `~/.tysirai/config.yaml`:

```yaml
hosts:
  - {name: local, kind: filesystem, root: ~/.tysirai/store}
  - {name: hf, kind: huggingface, namespace: tysirai}
  - name: lab
    kind: labstore                         # from the package
    organizations: [my-lab]                # the names that this host may answer for
    server: https://store.example.org      # a setting of this kind
```

```python
model = tysirai.load("my-lab/Reader@v1")  # the hosts are asked in order
model = tysirai.load("labstore://my-lab/Reader@v1")  # this kind of host only
```

1. `organizations` is required. The host is asked only for the names of these organizations, and `tysirai` is refused there: the models and the catalog of TysirAI come from the two kinds above. A SHA-256 says that a file did not change, and not who made it.
2. A package is imported only when `config.yaml` names its kind. Its code then runs on your computer, so install only a package that you trust.
3. An address such as `labstore://` is for your own computer. Cards, protocols and boards refuse it, since nobody else can load it. `publishers` applies to it ([Datasets](data.md), Section 3).
4. The provenance of a run has the name of the host in your configuration and its kind (`host_kind`), and no server address. The kind is not part of the run id: the same files from another host give the same id.

## 2. Write a kind of host

The package has an entry point of the group `tysirai.hosts`. Its name is the kind:

```toml
[project.entry-points."tysirai.hosts"]
labstore = "labstore.tysirai:LabStore"
```

| The class has | What it is |
|---|---|
| `Settings` | a pydantic model of its settings; an unknown setting in `config.yaml` is an error |
| `open(name, settings)` | a class method that makes the host |
| `versions(repo)`, `resolve(repo, version)`, `fetch(resolved, files)` | the methods of `tysirai.hosts.Store` |
| `scheme` | optional: the scheme of its addresses, such as `labstore` |
| `read_file`, `read_note`, `publish` | optional: the methods of `FileReader`, `NoteReader` and `Publisher` in `tysirai.hosts.base` |

1. `resolve` gives a `Resolved` with the SHA-256 of every file, and `fetch` a local folder whose files were checked against them. `tysirai.hosts.check_files` does this check.
2. Raise `NotFoundError` for a name or a version that the host does not have, so that the next host is asked. Every other error stops the search.
3. For a token, add a field `token_env` to `Settings`: the name of the environment variable, never the token.
4. The first line of an error has only the name of the host, the model and the type of the error, because it can be written into a run. The text of the package is on the lines after it.
5. Two installed packages with the same kind, or two kinds of `config.yaml` with the same scheme, are an error.
