"""Stage 1: follow the target with GVHMR's own tracker, starting from a box drawn on the first frame.

python track.py <clip.mp4> <first_box x1,y1,x2,y2> <preprocess_dir> <overlay.mp4> <report.json>
Runs GVHMR's official Tracker (YOLOv8x, conf 0.5, ultralytics' default BoT-SORT association) on the whole clip. The target's track id is the one whose
frame-0 detection overlaps the drawn box most (IoU >= 0.3); if nothing at frame 0 overlaps, the first frame within
0.5 s that has an overlapping detection is used. From then on only that track id is followed; nothing else re-identifies
the person. Frames where that id is missing are filled and the boxes smoothed exactly as Tracker.get_one_track does
(linear interpolation, edges held, two 5-frame moving averages). Writes <preprocess_dir>/bbx.pt in demo.py's format.
The overlay video shows every tracked person (thin, grey, with id), the followed target (red; orange where filled
in), the drawn box on frame 0 (cyan) and the frame number, for checking by eye.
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
from hmr4d.utils.preproc import Tracker


def iou(a, b):
    x1, y1 = np.maximum(a[0], b[0]), np.maximum(a[1], b[1])
    x2, y2 = np.minimum(a[2], b[2]), np.minimum(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def main(video, first_box, pre, overlay, report):
    ref = np.array([float(v) for v in first_box.split(",")])
    hist = Tracker().track(str(video))
    T = len(hist)
    start, tid, best = None, None, 0.0
    for t in range(min(T, 16)):  # frame 0, or the first overlapping detection within 0.5 s
        for det in hist[t]:
            v = iou(det["bbx_xyxy"], ref)
            if v > best:
                best, tid = v, int(det["id"])
        if best >= 0.3:
            start = t
            break
    rep = dict(frames=T, first_box=ref.tolist())
    if start is None:
        rep.update(status="no_match", best_iou=round(best, 3))
        Path(report).write_text(json.dumps(rep) + "\n")
        print(video, "NO MATCH for the first-frame box", flush=True)
        box, have = None, np.zeros(T, bool)
    else:
        box = np.full((T, 4), np.nan)
        for t, frame in enumerate(hist):
            for det in frame:
                if int(det["id"]) == tid:
                    box[t] = det["bbx_xyxy"]
        have = np.isfinite(box[:, 0])
        k = np.flatnonzero(have)
        for c in range(4):
            box[:, c] = np.interp(np.arange(T), k, box[k, c])
        x = moving_average_smooth(moving_average_smooth(torch.tensor(box, dtype=torch.float32), window_size=5, dim=0), window_size=5, dim=0)
        Path(pre).mkdir(parents=True, exist_ok=True)
        torch.save({"bbx_xyxy": x, "bbx_xys": get_bbx_xys_from_xyxy(x, base_enlarge=1.2)}, Path(pre) / "bbx.pt")
        box = x.numpy()
        missing = np.flatnonzero(~have)
        rep.update(status="ok", track_id=tid, start_frame=start, start_iou=round(best, 3), frames_seen=int(have.sum()),
                   first_seen=int(k[0]), last_seen=int(k[-1]), frames_filled=int((~have).sum()),
                   longest_gap=int(max((len(g) for g in np.split(missing, np.flatnonzero(np.diff(missing) > 1) + 1) if len(g)), default=0)),
                   other_ids=sorted({int(d["id"]) for f in hist for d in f} - {tid}))
        Path(report).write_text(json.dumps(rep) + "\n")
        print(video, json.dumps(rep)[:240], flush=True)

    cap = cv2.VideoCapture(str(video))
    W, H, fps = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), cap.get(cv2.CAP_PROP_FPS) or 30
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "pipe:0",
           "-an", "-c:v", "libx264", "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(overlay)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as w:
        for t in range(T):
            ok, f = cap.read()
            if not ok:
                break
            for det in hist[t]:
                b = np.asarray(det["bbx_xyxy"]).astype(int)
                cv2.rectangle(f, tuple(b[:2]), tuple(b[2:]), (170, 170, 170), 1)
                cv2.putText(f, str(int(det["id"])), (b[0] + 2, b[1] + 14), 0, 0.45, (200, 200, 200), 1)
            if t == 0:
                r = ref.astype(int)
                cv2.rectangle(f, tuple(r[:2]), tuple(r[2:]), (255, 255, 0), 1)
            if box is not None:
                b = box[t].astype(int)
                cv2.rectangle(f, tuple(b[:2]), tuple(b[2:]), (0, 0, 255) if have[t] else (0, 165, 255), 2)
            cv2.putText(f, f"f{t}" + ("" if box is None or have[t] else " filled"), (6, 20), 0, 0.6, (0, 255, 255), 2)
            w.stdin.write(f.tobytes())
        w.stdin.close()
        w.wait()


if __name__ == "__main__":
    main(*sys.argv[1:6])
