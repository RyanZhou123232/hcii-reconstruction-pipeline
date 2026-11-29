"""Model inputs for one run: the raw clip plus GVHMR's camera inputs from GMU calibration and wheel odometry.

python camera_input.py <processed_ep_dir> <run_dir>
Writes <run_dir>/input/:
  clip.mp4          copy of the processed clip (raw frames, no resampling)
  slam_results.npy  (T, 4, 4) world-to-camera rotations of the ZED2 left optical frame from wheel odometry, one per frame
                    at that frame's own timestamp. GVHMR reads it in place of SimpleVO and turns it into cam_angvel.
  odometry.npz      map_from_camera, map_from_base, base_to_footprint per frame (robot placement downstream)
  metadata.json     source_id, fps, size, frame_count, plus the clip's timing summary
The focal length is passed to GVHMR separately (run_v1.sh, --f_mm from calib/gmu/gmu_zed2_rgb_camera_info.txt).
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np


def main(src, run):
    meta = json.loads((src / "metadata.json").read_text())
    odom = json.loads((src / "robot-odometry.json").read_text())
    assert odom["source_timestamps_ns"] == meta["source_timestamps_ns"]
    out = run / "input"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src / "clip.mp4", out / "clip.mp4")
    map_cam = np.asarray(odom["map_from_camera"], float)
    slam = np.repeat(np.eye(4)[None], len(map_cam), 0)
    slam[:, :3, :3] = np.transpose(map_cam[:, :3, :3], (0, 2, 1))
    np.save(out / "slam_results.npy", slam)
    np.savez_compressed(out / "odometry.npz", map_from_camera=map_cam, map_from_base=np.asarray(odom["map_from_base"], float),
                        base_to_footprint=np.asarray(odom["base_to_footprint_static"], float))
    info = dict(source_id=meta["run"], ep=meta["ep"], variant="V1", fps=30, width=meta["width"], height=meta["height"],
                frame_count=meta["frame_count"], original_width=meta["width"], original_height=meta["height"],
                color_image_bounds=[0, 0, meta["width"], meta["height"]], source_first_frame=meta["source_first_frame"],
                frames_after_a_drop=meta["frames_after_a_drop"], frame_gap_ms_max=meta["frame_gap_ms_max"])
    (out / "metadata.json").write_text(json.dumps(info) + "\n")
    print(run.name, meta["frame_count"], "frames", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
