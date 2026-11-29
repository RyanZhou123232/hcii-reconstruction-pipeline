"""Cut one episode from an ACME GMU bag: the raw ZED2 RGB frames, their timestamps and the wheel odometry at each frame.

python extract_clip.py <episodes.json> <raw_dir> <processed_dir> <ffmpeg> [ep ...]
episodes.json: list of {"ep": name, "run": ACME run id, "first": frame, "last": frame} (frames of the bag's ZED2 RGB
avi, inclusive) or {"ep", "run", "start_s", "end_s"} (seconds from the start of that avi). The bag is
<raw_dir>/<run>_filtered.zip (ROS2_Bags/gmu on Hugging Face). Writes <processed_dir>/<ep>/:
  clip.mp4            the avi frames first..last, re-encoded at high quality, nothing else changed (no resampling,
                      no stray-frame repair)
  first_frame.jpg     frame 0 of the clip, for drawing the target box
  metadata.json       run, frame range, size, fps, per-frame source timestamps (ns), dropped-frame summary
  robot-odometry.json /odom interpolated to each frame's timestamp: map_from_base, map_from_camera (ZED2 left optical
                      frame through calib/gmu/gmu_tf_static.txt), base_to_footprint
The map frame is the robot footprint at the clip's first frame (x forward, z up).
"""
import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

import odometry_lib as od

CALIB = Path(__file__).resolve().parents[1] / "calib/gmu"
NS = 10**9


def zed2_stream(archive, run):
    names = archive.namelist()
    avis = [n for n in names if n.endswith(".avi") and "zed2" in n and "rgb" in n and not n.endswith("_processed.avi")]
    assert len(avis) == 1, (run, avis)
    rows = [line.split() for line in archive.read(avis[0][:-4] + ".txt").decode().splitlines() if line]
    assert all(int(r[0]) == i for i, r in enumerate(rows)), run
    ts = [int(r[1]) for r in rows]
    assert all(a < b for a, b in zip(ts, ts[1:])), run
    return avis[0], ts


def unpack(z, name, dst):
    if not dst.exists() or dst.stat().st_size != z.getinfo(name).file_size:
        with z.open(name) as a, dst.open("wb") as b:
            shutil.copyfileobj(a, b)


def extract(e, raw, processed, ffmpeg, static):
    ep, run = e["ep"], e["run"]
    optical = od.transform_between(static, "base_link", od.OPTICAL_FRAME)
    footprint = od.transform_between(static, "base_link", "base_footprint")
    work = raw / run
    work.mkdir(parents=True, exist_ok=True)
    with ZipFile(raw / f"{run}_filtered.zip") as z:
        avi, ts = zed2_stream(z, run)
        src = work / Path(avi).name
        unpack(z, avi, src)
        dbn = [n for n in z.namelist() if n.endswith(".db3")]
        assert len(dbn) == 1, dbn
        db = work / Path(dbn[0]).name
        unpack(z, dbn[0], db)
    cap = cv2.VideoCapture(str(src))
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    assert n == len(ts), (ep, n, len(ts))
    if "first" in e:
        first, last = int(e["first"]), int(e["last"])
    else:
        t = (np.asarray(ts) - ts[0]) / NS
        first, last = int(np.searchsorted(t, e["start_s"])), int(np.searchsorted(t, e["end_s"], side="right") - 1)
    assert 0 <= first < last < n, (ep, first, last, n)
    out = processed / ep
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(ffmpeg), "-y", "-v", "error", "-i", str(src), "-an",
                    "-vf", f"trim=start_frame={first}:end_frame={last + 1},setpts=N/({fps}*TB)", "-r", str(fps),
                    "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(out / "clip.mp4")], check=True)
    cap = cv2.VideoCapture(str(out / "clip.mp4"))
    ok, f0 = cap.read()
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert ok and count == last - first + 1, (ep, count, last - first + 1)
    cv2.imwrite(str(out / "first_frame.jpg"), f0, [cv2.IMWRITE_JPEG_QUALITY, 92])

    stamps = np.array(ts[first:last + 1], dtype=np.int64)
    gaps = np.diff(stamps) / 1e6
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
        samples, poses, clock = od.odometry_rows(con)
        _, cam_record = od.image_stamps(con)
    rec_err = od.nearest_deltas(stamps, cam_record)
    assert np.median(rec_err) < .01 * NS, (ep, np.median(rec_err))
    odom_base, intervals, extrap = od.aligned_odometry(stamps, samples, poses)
    assert max(extrap) < .12 * NS and max(intervals) < .2 * NS, (ep, max(extrap), max(intervals))
    center = (odom_base[0] @ footprint)[:3, 3]
    hd = np.arctan2(odom_base[0, 1, 0], odom_base[0, 0, 0])
    c, s = np.cos(hd), np.sin(hd)
    map_base = np.linalg.inv(od.rigid(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), center)) @ odom_base
    meta = dict(ep=ep, run=run, site="gmu", source_archive=f"{run}_filtered.zip", source_video=src.name, fps=fps,
                width=W, height=H, frame_count=int(len(stamps)), source_first_frame=first, source_last_frame_inclusive=last,
                frame_gap_ms_median=round(float(np.median(gaps)), 2), frame_gap_ms_max=round(float(gaps.max()), 2),
                frames_after_a_drop=int((gaps > 1.5 * 1000 / fps).sum()), source_timestamps_ns=stamps.tolist())
    (out / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    (out / "robot-odometry.json").write_text(json.dumps(dict(
        source="/odom nav_msgs/msg/Odometry interpolated to each ZED2 frame timestamp", odometry_receive_minus_header_median_ns=clock,
        source_timestamps_ns=stamps.tolist(), base_to_camera_static=optical.tolist(), base_to_footprint_static=footprint.tolist(),
        map_from_base=map_base.round(9).tolist(), map_from_camera=(map_base @ optical).round(9).tolist(),
        odometry_bracket_max_ms=float(max(intervals) / 1e6), odometry_clamped_frames=int(np.count_nonzero(extrap)),
        camera_record_nearest_median_ms=float(np.median(rec_err) / 1e6)), separators=(",", ":")) + "\n")
    print(ep, run, f"frames {first}-{last} ({len(stamps)})", f"drops {meta['frames_after_a_drop']} (max gap {gaps.max():.0f} ms)",
          f"odom interval max {max(intervals) / 1e6:.1f} ms", flush=True)


def main(spec, raw, processed, ffmpeg, only):
    static = od.static_tree(CALIB / "gmu_tf_static.txt")
    for e in json.loads(spec.read_text()):
        if not only or e["ep"] in only:
            extract(e, raw, processed, ffmpeg, static)


if __name__ == "__main__":
    a = sys.argv
    main(Path(a[1]), Path(a[2]), Path(a[3]), Path(a[4]), set(a[5:]))
