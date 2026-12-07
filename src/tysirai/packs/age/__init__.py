"""Age estimation pack (tasks face/age/real, face/age/apparent, face/age/group).

Importing the pack registers its taxonomy, its blueprints and the label readers of the age
datasets, MiVOLO, the image classifier of age groups and the VLM parser; the face nodes are in
the face pack (`tysirai.packs.face`).
"""

from importlib.resources import files

from tysirai.core.taxonomy import register_blueprint, register_taxonomy

register_taxonomy(files("tysirai.packs.age") / "taxonomy.yaml")
for _name in ("face-age-real", "face-age-apparent", "face-age-group"):
    register_blueprint(files("tysirai.packs.age") / "blueprints" / f"{_name}.yaml")

from tysirai.packs import face as face  # noqa: E402  (the face nodes and tags)
from tysirai.packs.age import faces as faces  # noqa: E402  (old name of the face nodes)
from tysirai.packs.age import groups as groups  # noqa: E402  (age.ImageClassifier@1)
from tysirai.packs.age import labels as labels  # noqa: E402  (registers the label readers)
from tysirai.packs.age import mivolo as mivolo  # noqa: E402  (registers age.MiVOLO@1)
from tysirai.packs.age import vlm as vlm  # noqa: E402  (registers age.IntegerParser@1)
