"""Find candidate episodes in GMU bags: people the tracker follows for a few seconds.

python scan_candidates.py <raw_dir> <out_dir> <yolo_weights> <run>...
For each <raw_dir>/<run>_filtered.zip: runs YOLOv8x + ByteTrack (GVHMR's detector settings: person class, conf 0.5;
note GVHMR's own Tracker associates with ultralytics' default BoT-SORT instead) over the whole ZED2 RGB video and keeps every track seen for >= 3 s. Each candidate's
window is the track's span, capped at 10 s around the frame where the person looks largest. Writes
<out_dir>/<run>.json with per-candidate descriptors (box height median / max, people in view, how much the box grows or
shrinks, horizontal travel, track coverage) and the target's box on the window's first frame, plus a small preview
video <out_dir>/previews/<cand>.mp4 (target red, other people grey; skipped with NO_PREVIEWS=1) and the track itself
<out_dir>/tracks/<cand>.npz (frame index within the window, box xyxy).
Descriptors only help sort candidates; actions are labelled by eye.
"""
import json
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from ultralytics import YOLO

MIN_FRAMES, MAX_FRAMES = 90, 300


def zed2_avi(z):
    avis = [n for n in z.namelist() if n.endswith(".avi") and "zed2" in n and "rgb" in n and not n.endswith("_processed.avi")]
    assert len(avis) == 1, avis
    return avis[0]


def scan(raw, out, weights, run):
    work = raw / run
    work.mkdir(exist_ok=True)
    with ZipFile(raw / f"{run}_filtered.zip") as z:
        name = zed2_avi(z)
        avi = work / Path(name).name
        if not avi.exists() or avi.stat().st_size != z.getinfo(name).file_size:
            with z.open(name) as a, avi.open("wb") as b:
                while chunk := a.read(1 << 22):
                    b.write(chunk)
    cap = cv2.VideoCapture(str(avi))
    hist, frames = [], 0
    yolo = YOLO(weights)  # a fresh model per video: ByteTrack state otherwise carries over between videos
    while True:
        ok, f = cap.read()
        if not ok:
            break
        r = yolo.track(f, persist=True, classes=[0], conf=0.5, verbose=False, tracker="bytetrack.yaml")[0]
        hist.append({} if r.boxes.id is None else dict(zip(r.boxes.id.int().tolist(), r.boxes.xyxy.cpu().numpy().round(1))))
        frames += 1
    cap.release()
    T = len(hist)
    ids = {}
    for t, h in enumerate(hist):
        for i in h:
            ids.setdefault(i, []).append(t)
    cands = []
    for i, ts in ids.items():
        ts = np.array(ts)
        if ts[-1] - ts[0] + 1 < MIN_FRAMES or len(ts) < 0.7 * MIN_FRAMES:
            continue
        hgt = np.array([hist[t][i][3] - hist[t][i][1] for t in ts])
        a, b = int(ts[0]), int(ts[-1])
        if b - a + 1 > MAX_FRAMES:
            peak = int(ts[np.argmax(hgt)])
            a = int(np.clip(peak - MAX_FRAMES // 2, ts[0], ts[-1] - MAX_FRAMES + 1)); b = a + MAX_FRAMES - 1
        sel = [t for t in range(a, b + 1) if i in hist[t]]
        if len(sel) < 0.7 * (b - a + 1) or i not in hist[a]:
            if not sel:
                continue
            a = sel[0]
            if b - a + 1 < MIN_FRAMES:
                continue
        bx = np.array([hist[t][i] for t in sel])
        h = bx[:, 3] - bx[:, 1]; cx = (bx[:, 0] + bx[:, 2]) / 2
        others = [len(hist[t]) - 1 for t in range(a, b + 1)]
        cands.append(dict(id=f"{run}_{a}_t{int(i)}", run=run, track_id=int(i), first=a, last=b, seconds=round((b - a + 1) / 30, 1),
                          coverage=round(len(sel) / (b - a + 1), 2), box_h_median=int(np.median(h)), box_h_max=int(h.max()),
                          box_h_first=int(h[0]), box_h_last=int(h[-1]), growth=round(float(h[-1] / max(h[0], 1)), 2),
                          x_travel_px=int(cx[-1] - cx[0]), people_median=int(np.median(others)) + 1, people_max=int(max(others)) + 1,
                          touches_border=bool(((bx[:, 1] < 2) | (bx[:, 3] > 358) | (bx[:, 0] < 2) | (bx[:, 2] > 638)).mean() > 0.2),
                          first_box=[float(v) for v in hist[a][i]]))
    (out / f"{run}.json").write_text(json.dumps(dict(run=run, frames=T, candidates=cands)) + "\n")
    tracks = out / "tracks"  # each candidate's own track over its window: frame index (relative to first), box xyxy
    tracks.mkdir(exist_ok=True)
    for c in cands:
        fr = [t for t in range(c["first"], c["last"] + 1) if c["track_id"] in hist[t]]
        np.savez(tracks / f"{c['id']}.npz", frame=np.array(fr) - c["first"], box=np.array([hist[t][c["track_id"]] for t in fr], np.float32),
                 first=c["first"], last=c["last"])
    if os.environ.get("NO_PREVIEWS"):
        print(run, T, "frames,", len(cands), "candidates", flush=True)
        return
    prev = out / "previews"
    prev.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(avi))
    for c in cands:
        cap.set(cv2.CAP_PROP_POS_FRAMES, c["first"])
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "480x270", "-r", "30", "-i", "pipe:0",
               "-an", "-c:v", "libx264", "-crf", "30", "-preset", "fast", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
               str(prev / f"{c['id']}.mp4")]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as w:
            for t in range(c["first"], c["last"] + 1):
                ok, f = cap.read()
                if not ok:
                    break
                for j, b in hist[t].items():
                    b = b.astype(int)
                    if j == c["track_id"]:
                        cv2.rectangle(f, tuple(b[:2]), tuple(b[2:]), (0, 0, 255), 3)
                    else:
                        cv2.rectangle(f, tuple(b[:2]), tuple(b[2:]), (180, 180, 180), 1)
                cv2.putText(f, f"{t - c['first']}", (6, 22), 0, 0.7, (0, 255, 255), 2)
                w.stdin.write(cv2.resize(f, (480, 270)).tobytes())
            w.stdin.close()
            w.wait()
        f0 = _frame(avi, c["first"])
        b = np.array(c["first_box"]).astype(int)
        cv2.rectangle(f0, tuple(b[:2]), tuple(b[2:]), (0, 0, 255), 2)
        cv2.imwrite(str(prev / f"{c['id']}.jpg"), f0, [cv2.IMWRITE_JPEG_QUALITY, 85])
    cap.release()
    print(run, T, "frames,", len(cands), "candidates", flush=True)


def _frame(avi, t):
    cap = cv2.VideoCapture(str(avi)); cap.set(cv2.CAP_PROP_POS_FRAMES, t); ok, f = cap.read(); cap.release()
    return f


if __name__ == "__main__":
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for run in sys.argv[4:]:
        if (out / f"{run}.json").exists():
            continue
        try:
            scan(raw, out, sys.argv[3], run)
        except Exception as e:  # keep scanning the other bags
            print(run, "FAILED", repr(e), flush=True)
