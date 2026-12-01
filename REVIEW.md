# Review guidelines

Rules that every pull request to TysirAI is reviewed against.

1. **Existing libraries first.** New code must not reimplement what a maintained package already does (for example `fsspec`, `huggingface_hub`, `pydantic`, `torchmetrics`, `accelerate`, `timm`). Our code is a thin adapter over the library. Our own implementation is accepted only when no maintained package does the job, and the pull request says why.
2. **External services behind interfaces.** Hosting, storage, tracking and compute are reached only through the interfaces in `src/tysirai/hosts/`. Calls specific to one host (for example `huggingface_hub`) belong only in its backend module.
3. **The core stands alone.** Modules in `src/tysirai/core/` import nothing else from `tysirai`.
4. **Versions are frozen.** A published node type (`str.TPS@1`) or file format never changes behavior. A change needs a new version and, for files, a migration.
5. **Licenses.** Ported code comes only from sources under licenses compatible with Apache-2.0. Code copied from GPL, AGPL or non-commercial sources is rejected; such a method is rewritten from its paper.
6. **One issue, one pull request.** A pull request closes one issue and contains nothing unrelated.
7. **Tests.** New behavior comes with tests. Tests that need datasets or GPUs are marked and do not run in public CI.
8. **Documents.** Plain and short, numbered where useful, no em dashes. No invented facts, numbers or citations; an unknown source is marked `[CITATION NEEDED]`.
9. **No attribution lines.** Commits and pull request texts carry no `Co-Authored-By` lines and no "Generated with" lines.
