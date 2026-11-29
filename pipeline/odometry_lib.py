"""Synchronize GMU wheel odometry to the preserved ZED2 image timestamps."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shutil
import sqlite3
import struct
from zipfile import ZipFile

import numpy as np


ROOT = Path(__file__).resolve().parent
OPTICAL_FRAME = "zed2_left_camera_optical_frame"
NS = 10**9


class Cdr:
    def __init__(self, data):
        if data[:2] != b"\x00\x01":
            raise ValueError("Expected little-endian CDR in the ROS2 bag")
        self.data, self.cursor = data[4:], 0

    def read(self, fmt, align):
        self.cursor += -self.cursor % align
        values = struct.unpack_from("<" + fmt, self.data, self.cursor)
        self.cursor += struct.calcsize("<" + fmt)
        return values

    def string(self):
        length, = self.read("I", 4)
        value = self.data[self.cursor:self.cursor + length]
        self.cursor += length
        if not value.endswith(b"\0"):
            raise ValueError("Invalid ROS2 CDR string")
        return value[:-1].decode()

    def header(self):
        seconds, nanos = self.read("iI", 4)
        return seconds * NS + nanos, self.string()


def rigid(rotation, translation):
    matrix = np.broadcast_to(np.eye(4), (*rotation.shape[:-2], 4, 4)).copy()
    matrix[..., :3, :3] = rotation
    matrix[..., :3, 3] = translation
    return matrix


def quaternion_matrix(quaternion):
    quat = np.asarray(quaternion, dtype=float)
    x, y, z, w = np.moveaxis(quat / np.linalg.norm(quat, axis=-1, keepdims=True), -1, 0)
    values = np.stack((1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w),
                       2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w),
                       2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)), axis=-1)
    return values.reshape((*quat.shape[:-1], 3, 3))


def static_tree(path):
    text = path.read_text()
    edges = {}
    pattern = r"•\s+(\S+)\s+->\s+(\S+)\s+Translation:\s+\[([^\]]+)\]\s+Rotation \(Quat\):\s+\[([^\]]+)\]"
    for parent, child, translation, quaternion in re.findall(pattern, text):
        transform = rigid(quaternion_matrix([float(v) for v in quaternion.split(",")]),
                          [float(v) for v in translation.split(",")])
        if child in edges:
            assert edges[child][0] == parent
            np.testing.assert_allclose(edges[child][1], transform)
        edges[child] = (parent, transform)
    return edges


def transform_between(tree, base, child):
    result = np.eye(4)
    while child != base:
        child, edge = tree[child]
        result = edge @ result
    return result


def topic(db, name, msg_type):
    identifier, found, fmt = db.execute("SELECT id, type, serialization_format FROM topics WHERE name=?", (name,)).fetchone()
    assert (found, fmt) == (msg_type, "cdr")
    return db.execute("SELECT timestamp, data FROM messages WHERE topic_id=? ORDER BY timestamp", (identifier,))


def odometry_rows(db):
    rows = {}
    clock_offsets = []
    for recorded_ns, data in topic(db, "/odom", "nav_msgs/msg/Odometry"):
        message = Cdr(data)
        stamp, frame_name = message.header()
        child = message.string()
        assert (frame_name, child) == ("odom", "base_link")
        clock_offsets.append(recorded_ns - stamp)
        values = message.read("7d", 8)
        if recorded_ns in rows:
            np.testing.assert_allclose(rows[recorded_ns], values)
        rows[recorded_ns] = values
    stamps = np.array(sorted(rows), dtype=np.int64)
    return stamps, np.array([rows[stamp] for stamp in stamps]), int(np.median(clock_offsets))


def image_stamps(db):
    headers, received = [], []
    for record, data in topic(db, "/zed2/zed_node/rgb/camera_info", "sensor_msgs/msg/CameraInfo"):
        stamp, frame_name = Cdr(data).header()
        assert frame_name == OPTICAL_FRAME
        headers.append(stamp)
        received.append(record)
    return np.sort(headers), np.sort(received)


def nearest_deltas(times, samples):
    high = np.searchsorted(samples, times).clip(1, len(samples) - 1)
    return np.minimum(np.abs(times - samples[high - 1]), np.abs(times - samples[high]))


def aligned_odometry(timestamps, samples, poses):
    high = np.searchsorted(samples, timestamps).clip(1, len(samples) - 1)
    low = high - 1
    intervals = samples[high] - samples[low]
    weights = ((timestamps - samples[low]) / intervals).clip(0., 1.)
    positions = poses[low, :3] * (1 - weights[:, None]) + poses[high, :3] * weights[:, None]
    q0, q1 = poses[low, 3:].copy(), poses[high, 3:].copy()
    q0 /= np.linalg.norm(q0, axis=1, keepdims=True)
    q1 /= np.linalg.norm(q1, axis=1, keepdims=True)
    signs = np.einsum("ij,ij->i", q0, q1) < 0
    q1[signs] *= -1
    # Wheel-odometry samples are closely spaced. Normalized interpolation avoids quaternion sign jumps.
    angles = np.arccos(np.einsum("ij,ij->i", q0, q1).clip(-1, 1))
    assert np.max(angles) < .12, "Unexpected odometry angular step"
    rotations = quaternion_matrix(q0 * (1 - weights[:, None]) + q1 * weights[:, None])
    return rigid(rotations, positions), intervals, np.maximum(samples[0] - timestamps, timestamps - samples[-1]).clip(0)


def prepare(archives, temporary, ep, base_optical, base_footprint):
    run = ep["run"]
    target = ROOT / "input/original" / run
    meta = json.loads((target / "metadata.json").read_text())
    stamps = np.array(meta["source_timestamps_ns"], dtype=np.int64)
    bag_name = run + "_filtered"
    bag_path = temporary / (bag_name + ".db3")
    with ZipFile(archives / (bag_name + ".zip")) as archive:
        name = bag_name + "/" + bag_name + ".db3"
        if not bag_path.exists() or bag_path.stat().st_size != archive.getinfo(name).file_size:
            with archive.open(name) as source, bag_path.open("wb") as dest:
                shutil.copyfileobj(source, dest)
    with sqlite3.connect(f"file:{bag_path}?mode=ro", uri=True) as db:
        samples, poses, clock_offset = odometry_rows(db)
        camera_header, camera_record = image_stamps(db)
    db.close()
    header_error = nearest_deltas(stamps, camera_header)
    record_error = nearest_deltas(stamps, camera_record)
    assert np.median(record_error) < .01 * NS, (run, np.median(record_error))
    odom_base, intervals, extrapolation = aligned_odometry(stamps, samples, poses)
    assert max(extrapolation) < .12 * NS, (run, max(extrapolation))
    assert max(intervals) < .2 * NS, (run, max(intervals))
    center = (odom_base[0] @ base_footprint)[:3, 3]
    heading = np.arctan2(odom_base[0, 1, 0], odom_base[0, 0, 0])
    c, s = np.cos(heading), np.sin(heading)
    initial_ground = rigid(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), center)
    map_base = np.linalg.inv(initial_ground) @ odom_base
    values = dict(
        source="/odom nav_msgs/msg/Odometry, ROS2 bag receive time",
        odometry_receive_minus_header_median_ns=clock_offset,
        source_timestamps_ns=stamps.tolist(),
        base_to_camera_static=base_optical.tolist(),
        base_to_footprint_static=base_footprint.tolist(),
        map_from_base=map_base.round(9).tolist(),
        map_from_camera=(map_base @ base_optical).round(9).tolist(),
        odometry_bracket_max_ms=float(max(intervals) / 1e6),
        odometry_clamped_frames=int(np.count_nonzero(extrapolation)),
        camera_header_nearest_median_ms=float(np.median(header_error) / 1e6),
        camera_header_nearest_max_ms=float(max(header_error) / 1e6),
        camera_record_nearest_median_ms=float(np.median(record_error) / 1e6),
        camera_record_nearest_max_ms=float(max(record_error) / 1e6),
    )
    (target / "robot-odometry.json").write_text(json.dumps(values, separators=(",", ":")) + "\n")
    print(run, len(stamps), f"camera record median {values['camera_record_nearest_median_ms']:.2f} ms",
          f"odom interval max {values['odometry_bracket_max_ms']:.1f} ms",
          f"edge clamps {values['odometry_clamped_frames']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("temporary", type=Path)
    args = parser.parse_args()
    args.temporary.mkdir(parents=True, exist_ok=True)
    static = static_tree(ROOT / "input/calibration/gmu_tf_static.txt")
    optical = transform_between(static, "base_link", OPTICAL_FRAME)
    footprint = transform_between(static, "base_link", "base_footprint")
    assert optical[0, 2] > .99 and optical[1, 0] < -.99 and optical[2, 1] < -.99
    episodes = json.loads((ROOT / "input/episodes.json").read_text())
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(lambda episode: prepare(args.archives, args.temporary, episode, optical, footprint), episodes))
