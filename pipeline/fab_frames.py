"""T007/T008: run FAB's single-frame model on the target, frame by frame, inside the same boxes GVHMR uses.

python fab_frames.py <run_dir>          (FAB's environment; FAB_HOME set)
Reads <run_dir>/input/clip.mp4, the target's boxes (gvhmr/clip/preprocess/bbx.pt, bbx_xyxy) and the GMU intrinsics
(fx = fy = 261.73, cx 320.70, cy 176.83). Writes <run_dir>/fab_frames.npz:
  kp17     (T, 17, 2)  the 17 COCO body keypoints from FAB's dense 2D head (MHR70 indices, fab/dense_head.py MASK_KP)
  vis17    (T, 17, 3)  P(visible / occluded / outside the crop) for the same keypoints (keypoint_visibility)
  smpl_pose (T, 72), smpl_betas (T, 10), cam_t (T, 3)  FAB's SMPL fit in the camera frame (x right, y down, z forward)
  ok       (T,)        FAB returned a person for that frame
FAB runs eagerly (fast=False); no smoothing, no tracking: one box per frame, given.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

MASK_KP = [0, 1, 2, 3, 4, 5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14]   # COCO-17 order in MHR70
K = np.array([[261.726715, 0, 320.696381], [0, 261.726715, 176.827438], [0, 0, 1]], dtype=np.float64)


def main(run):
    from fab.predictor import FABPredictor
    boxes = torch.load(run / "gvhmr/clip/preprocess/bbx.pt", map_location="cpu")["bbx_xyxy"].numpy().astype(np.float64)
    fab = FABPredictor("fab-l", fast=False)
    cap = cv2.VideoCapture(str(run / "input/clip.mp4"))
    T = len(boxes)
    out = dict(kp17=np.zeros((T, 17, 2)), vis17=np.zeros((T, 17, 3)), smpl_pose=np.zeros((T, 72)), smpl_betas=np.zeros((T, 10)),
               cam_t=np.zeros((T, 3)), ok=np.zeros(T, bool))
    for t in range(T):
        ok, f = cap.read()
        if not ok:
            break
        people = fab.predict(f[..., ::-1].copy(), K=K, boxes=boxes[t][None])
        if not people:
            continue
        p = people[0]
        out["kp17"][t] = np.asarray(p["keypoints2d"])[MASK_KP]
        out["vis17"][t] = np.asarray(p["keypoint_visibility"])[MASK_KP]
        out["smpl_pose"][t] = np.asarray(p["smpl_pose"]); out["smpl_betas"][t] = np.asarray(p["smpl_betas"])
        out["cam_t"][t] = np.asarray(p["cam_t"]); out["ok"][t] = True
    np.savez(run / "fab_frames.npz", **out)
    v = out["vis17"][out["ok"], :, 0]
    print(run.name, f"{int(out['ok'].sum())}/{T} frames", f"mean P(visible) {v.mean():.2f}",
          f"frames with <60% keypoints visible {int(((v > 0.5).mean(1) < 0.6).sum())}", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
