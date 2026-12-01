"""H-B (T004/T005): which body keypoints of the target are not actually visible, and which frames have no target at all.

python visibility.py <run_dir> <track.npz> <yolo_weights>
Reads the clip, GVHMR's ViTPose keypoints (gvhmr/clip/preprocess/vitpose.pt, COCO-17, x/y/conf in image pixels) and the
target's track (frame, box). Writes <run_dir>/visibility.npz and visibility.json:
  absent      (T,)    frames where the target was not detected (gap in its track: left the frame, or fully hidden)
  kp_hidden   (T,17)  keypoints judged not visible, for one of three reasons:
     outside   the point lies outside the image, or within 8 px of an image edge that the target's box touches
               (the body is cut by that edge, e.g. head and shoulders above the top when close to the robot)
     occluded  the point lies inside another person's box whose bottom edge is lower in the image than the
               target's (that person stands closer to the camera, so is in front)
     absent    every keypoint of an absent frame
ViTPose itself reports confidence > 0.5 for such points, so GVHMR treats them as seen; this file is what B1 / B2 use.
Other people come from YOLOv8x (person class, conf 0.5, the detector GVHMR's tracker uses). Objects are not detected,
so a person hidden by a board or a pillar is not marked.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

EDGE_PX, TOUCH_PX = 8, 2


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def main(run, track, weights):
    kp = torch.load(run / "gvhmr/clip/preprocess/vitpose.pt", map_location="cpu").numpy().astype(float)
    T = len(kp)
    tr = np.load(track)
    box = np.full((T, 4), np.nan); box[tr["frame"].astype(int)] = tr["box"]
    absent = ~np.isfinite(box[:, 0])
    cap = cv2.VideoCapture(str(run / "input/clip.mp4"))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    yolo = YOLO(weights)
    outside = np.zeros((T, 17), bool); occluded = np.zeros((T, 17), bool)
    x, y = kp[..., 0], kp[..., 1]
    for t in range(T):
        ok, f = cap.read()
        if not ok:
            break
        outside[t] = (x[t] < 0) | (x[t] >= W) | (y[t] < 0) | (y[t] >= H)
        if absent[t]:
            continue
        b = box[t]
        for touch, near in ((b[0] <= TOUCH_PX, x[t] < EDGE_PX), (b[2] >= W - TOUCH_PX, x[t] >= W - EDGE_PX),
                            (b[1] <= TOUCH_PX, y[t] < EDGE_PX), (b[3] >= H - TOUCH_PX, y[t] >= H - EDGE_PX)):
            if touch:
                outside[t] |= near
        det = yolo.predict(f, classes=[0], conf=0.5, verbose=False)[0].boxes.xyxy.cpu().numpy()
        for o in det:
            if iou(o, b) > 0.6 or o[3] <= b[3] + 5:   # the target itself, or someone standing behind it
                continue
            occluded[t] |= (x[t] >= o[0]) & (x[t] <= o[2]) & (y[t] >= o[1]) & (y[t] <= o[3])
    cap.release()
    hidden = outside | occluded | absent[:, None]
    with np.errstate(invalid="ignore"):   # the target's box touches an image edge (part of the body may be cut off)
        edge = (box[:, 0] <= TOUCH_PX) | (box[:, 2] >= W - TOUCH_PX) | (box[:, 1] <= TOUCH_PX) | (box[:, 3] >= H - TOUCH_PX)
    np.savez(run / "visibility.npz", absent=absent, kp_hidden=hidden, outside=outside, occluded=occluded, edge=edge)
    info = dict(frames=T, absent_frames=int(absent.sum()), frames_with_outside_kp=int(outside.any(1).sum()),
                frames_with_occluded_kp=int(occluded.any(1).sum()), hidden_kp_share=round(float(hidden.mean()), 3))
    (run / "visibility.json").write_text(json.dumps(info) + "\n")
    print(run.name, json.dumps(info), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
