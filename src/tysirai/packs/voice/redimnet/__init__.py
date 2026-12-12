"""ReDimNet (Yakovlev et al., Interspeech 2024), from IDRnD/ReDimNet at commit
ce039a624cb99fe127702ceb94c6080090e5032f (MIT; `layers/poolings.py` is from WeSpeaker,
Apache-2.0). The files are unchanged except their imports: relative, and without the
TensorFlow-style features (`features_tf`, which needs scipy), which the `pt` models do not use.
Kept as the authors wrote them, so they are left out of ruff and mypy (`pyproject.toml`)."""
