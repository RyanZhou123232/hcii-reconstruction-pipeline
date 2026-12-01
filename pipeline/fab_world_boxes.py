"""T009/T010: the target person's boxes for FAB's world pipeline (scripts/fab_world.sh --subject_boxes).

python fab_world_boxes.py <track.npz> <frames> <out.npz>
The verified track (results/T001/tracks/<ep>.npz: frame, box xyxy) on the frames it was seen; NaN elsewhere, so FAB leaves
those frames missing instead of following whoever overlaps a filled box. FAB still detects people itself: the box only picks
which detection is the target (IoU > 0.2, upstream bench/sonic_motion.run_fab).
"""
import sys

import numpy as np

track, T, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
d = np.load(track)
box = np.full((T, 4), np.nan)
f = d["frame"].astype(int)
keep = (f >= 0) & (f < T)
box[f[keep]] = d["box"][keep]
np.savez(out, box=box)
print(out, f"{int(np.isfinite(box).all(1).sum())}/{T} frames boxed", flush=True)
