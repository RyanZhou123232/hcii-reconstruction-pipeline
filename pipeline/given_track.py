"""Use a person track chosen beforehand (e.g. the whole-video track Ryan checked on the selection page) as GVHMR's boxes.

python given_track.py <clip.mp4> <track.npz> <first_box x1,y1,x2,y2> <preprocess_dir> <overlay.mp4> <report.json>
track.npz: frame (index within the clip), box (xyxy) for the frames where the person was tracked. The track's frame-0
box must match the given first-frame box (IoU >= 0.9), which checks that the track belongs to this clip. Frames
without a box are filled and the boxes smoothed exactly as GVHMR's Tracker.get_one_track does (linear interpolation,
edges held, two 5-frame moving averages). Writes <preprocess_dir>/bbx.pt in demo.py's format plus an overlay video
(target red, orange where filled in) and a report.
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from hmr4d.utils.geo.hmr_cam import get_bbx_xys_from_xyxy
from hmr4d.utils.net_utils import moving_average_smooth


def iou(a, b):
    x1, y1 = np.maximum(a[0], b[0]), np.maximum(a[1], b[1])
    x2, y2 = np.minimum(a[2], b[2]), np.minimum(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def main(video, track, first_box, pre, overlay, report):
    cap = cv2.VideoCapture(str(video))
    T = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H, fps = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), cap.get(cv2.CAP_PROP_FPS) or 30
    tr = np.load(track)
    fr, bx = tr["frame"].astype(int), tr["box"].astype(float)
    assert int(tr["last"]) - int(tr["first"]) + 1 == T, ("track window does not match the clip", int(tr["first"]), int(tr["last"]), T)
    ref = np.array([float(v) for v in first_box.split(",")])
    assert fr[0] == 0 and iou(bx[0], ref) >= 0.9, ("track does not start at this clip's first-frame box", fr[0], iou(bx[0], ref))
    box = np.full((T, 4), np.nan)
    box[fr] = bx
    have = np.isfinite(box[:, 0])
    for c in range(4):
        box[:, c] = np.interp(np.arange(T), fr, bx[:, c])
    x = moving_average_smooth(moving_average_smooth(torch.tensor(box, dtype=torch.float32), window_size=5, dim=0), window_size=5, dim=0)
    Path(pre).mkdir(parents=True, exist_ok=True)
    torch.save({"bbx_xyxy": x, "bbx_xys": get_bbx_xys_from_xyxy(x, base_enlarge=1.2)}, Path(pre) / "bbx.pt")
    missing = np.flatnonzero(~have)
    gaps = [len(g) for g in np.split(missing, np.flatnonzero(np.diff(missing) > 1) + 1) if len(g)]
    rep = dict(status="ok", source="given track", track=str(track), frames=T, frames_seen=int(have.sum()),
               frames_filled=int((~have).sum()), longest_gap=max(gaps, default=0))
    Path(report).write_text(json.dumps(rep) + "\n")
    print(video, json.dumps(rep), flush=True)
    box = x.numpy()
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "pipe:0",
           "-an", "-c:v", "libx264", "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(overlay)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as w:
        for t in range(T):
            ok, f = cap.read()
            if not ok:
                break
            b = box[t].astype(int)
            cv2.rectangle(f, tuple(b[:2]), tuple(b[2:]), (0, 0, 255) if have[t] else (0, 165, 255), 2)
            cv2.putText(f, f"f{t}" + ("" if have[t] else " filled"), (6, 20), 0, 0.6, (0, 255, 255), 2)
            w.stdin.write(f.tobytes())
        w.stdin.close()
        w.wait()


if __name__ == "__main__":
    main(*sys.argv[1:7])
