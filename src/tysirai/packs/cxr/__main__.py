"""`python -m tysirai.packs.cxr COPY`: the split of each NIH image, `KEY<tab>SPLIT` per line."""

import sys
from pathlib import Path

from tysirai.packs.cxr import nih14_assignments

for key, split in nih14_assignments(Path(sys.argv[1])).items():
    print(f"{key}\t{split}")
