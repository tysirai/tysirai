"""The yes/no prompt of the chest X-ray VLMs: one question per finding of `NIH14_FINDINGS`.

`CXR_YESNO_V1` is the fixed instruction (`cxr_yesno_v1`); `yesno_questions` fills it with each
finding, in protocol order, as `vlm.YesNoScore@1` takes them. The finding names are those of
the dataset, in lower case with spaces (`Pleural_Thickening`: `pleural thickening`).
"""

from __future__ import annotations

from tysirai.packs.cxr import NIH14_FINDINGS

__all__ = ["CXR_YESNO_V1", "yesno_questions"]

CXR_YESNO_V1 = "Does this chest X-ray show {finding}? Answer with yes or no."
"""The prompt `cxr_yesno_v1`."""


def yesno_questions(template: str = CXR_YESNO_V1) -> list[str]:
    """The question of each finding, in the order of `NIH14_FINDINGS`."""
    return [template.format(finding=f.replace("_", " ").lower()) for f in NIH14_FINDINGS]
