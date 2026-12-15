"""Local coordinate exports for the fixed teacher crop."""

import csv
import json
import math

import numpy as np

from .facial_expressions import iter_openface
from .native_tracking import ANALYSIS_FPS


POSE_AXES = ("x", "y", "z", "visibility", "presence")
SIDES = ("left", "right")
ANCHORS = {"left_ear": 7, "right_ear": 8, "left_shoulder": 11, "right_shoulder": 12,
           "left_elbow": 13, "right_elbow": 14, "left_wrist": 15, "right_wrist": 16,
           "left_hip": 23, "right_hip": 24}


def fields(prefix, indices, axes):
    return [f"{prefix}{index}_{axis}" for index in indices for axis in axes]


POSE_FIELDS = ["frame_index", "timestamp_s", "cut", "roi_x", "roi_y", "roi_width", "roi_height",
               "pose_detected", "hands_enabled", "left_hand_valid", "right_hand_valid",
               *fields("pose_", range(33), POSE_AXES), *fields("pose_world_", range(33), POSE_AXES)]
for slot in range(2):
    prefix = f"hand_slot{slot}_"
    POSE_FIELDS += [prefix + name for name in ("detected", "anatomical_side", "handedness", "score")]
    POSE_FIELDS += fields(prefix, range(21), "xyz") + fields(prefix + "world_", range(21), "xyz")

AGENT_FIELDS = ["segment_id", "frame_index", "timestamp_s", "core", "pose_detected",
                "left_hand_valid", "right_hand_valid",
                *fields("", ANCHORS, POSE_AXES),
                *fields("left_hand_", range(21), "xyz"), *fields("right_hand_", range(21), "xyz")]
SCHEMA = {
    "version": "1.0",
    "time": "Zero-based source index. Source timestamp is frame index divided by source fps. "
            "Native index is zero-based at 25 fps. All times are elapsed source video seconds. "
            "Intervals include their starts and exclude their ends.",
    "xy": "Unmirrored crop-relative normalized x rightward and y downward. Multiply by crop "
          "width and height respectively for pixel distances. OpenFace local x/y are normalized identically.",
    "depth": "MediaPipe pose image z relative to hips, hand image z relative to the wrist, smaller "
             "values nearer camera. Do not compare depth between models or hands. Local world arrays are "
             "in metres, with model-specific origins (hip midpoint for pose, hand centre for each hand).",
    "native": "OpenFace poses are rotations in radians. AU fields preserve the native OpenFace scale. "
              "HMAD columns preserve the native category. Quality flags gate derived states.",
    "missing": "Blank means missing or unassigned. Zero is a valid coordinate. Core=1 means a "
               "sample is within the candidate. Side is anatomical, never the image left or right.",
    "pose_indices": ANCHORS,
    "hand_indices": "0 wrist; thumb 1–4, index 5–8, middle 9–12, ring 13–16, little 17–20; "
                    "each ordered from base to tip.",
    "quality": "Only trust reliable pose anchors. Visibility and presence are each compared with the "
               "run threshold. Hand-valid means a unique match to a teacher wrist with usable coordinates.",
}


def usable(point, threshold):
    return bool(np.isfinite(point).all() and (point[3:] >= threshold).all()
                and ((point[:2] >= 0) & (point[:2] <= 1)).all())


class HandAssociation:
    """Require teacher wrist evidence each frame; use cues to resolve close matches."""

    def __init__(self, width, height, rules):
        self.scale = np.array([width, height])
        self.rules = rules
        self.previous = {}

    def match(self, pose, observations, t, cut=False):
        if cut:
            self.previous.clear()
            return {}
        if not all(usable(pose[index], self.rules.visibility) for index in (11, 12)):
            self.previous.clear()
            return {}
        shoulder = np.linalg.norm((pose[11, :2] - pose[12, :2]) * self.scale)
        if shoulder < 5:
            self.previous.clear()
            return {}
        matches = {side: [] for side in SIDES}
        for slot, hand in enumerate(observations.get("hands", ())):
            if not observations["hand_detected"][slot] or not np.isfinite(hand).all():
                continue
            if not ((hand[:, :2] >= 0) & (hand[:, :2] <= 1)).all():
                continue
            wrist = hand[0, :2] * self.scale
            label = observations["handedness"][slot].lower()
            confidence = observations["handedness_scores"][slot]
            options = []
            for side in SIDES:
                point = pose[ANCHORS[f"{side}_wrist"]]
                if not usable(point, self.rules.visibility):
                    continue
                distance = np.linalg.norm(wrist - point[:2] * self.scale) / shoulder
                if distance > .45:
                    continue
                cost = distance
                if label == side and confidence >= self.rules.handedness_confidence:
                    cost -= .05
                previous = self.previous.get(side)
                if previous and t - previous[0] <= self.rules.max_gap_s:
                    continuity = np.linalg.norm(wrist - previous[1]) / shoulder
                    cost += min(.15, continuity * .15)
                options.append((cost, side))
            options.sort()
            if options and (len(options) == 1 or options[1][0] - options[0][0] >= .10):
                matches[options[0][1]].append((slot, wrist))
        result = {side: options[0][0] for side, options in matches.items() if len(options) == 1}
        for side in result:
            self.previous[side] = (t, matches[side][0][1])
        return result


def numbers(array):
    return [f"{value:.7g}" if math.isfinite(value) else "" for value in array.flat]


def write_pose(writer, index, t, cut, roi, pose_detected, pose, world, body, side_slots):
    x0, y0, x1, y1 = roi
    hands = body.hand_observations
    row = [index, f"{t:.9f}", int(cut), x0, y0, x1 - x0, y1 - y0, int(pose_detected),
           int(bool(hands)), *(int(side in side_slots) for side in SIDES),
           *numbers(pose), *numbers(world)]
    slot_sides = {slot: side for side, slot in side_slots.items()}
    for slot in range(2):
        if hands and hands["hand_detected"][slot]:
            row.extend((1, slot_sides.get(slot, "unknown"), hands["handedness"][slot],
                        *numbers(hands["handedness_scores"][slot:slot + 1]),
                        *numbers(hands["hands"][slot]),
                        *numbers(body.hands.world[slot])))
        else:
            row.extend([0, "", "", "", *([""] * 126)])
    writer.writerow(row)


def agent_row(row, segment_id, core, threshold):
    values = {name: row[name] for name in AGENT_FIELDS[:7] if name not in ("segment_id", "core")}
    values.update(segment_id=segment_id, core=int(core))
    for name, index in ANCHORS.items():
        prefix = f"pose_{index}_"
        quality = [row[prefix + axis] for axis in ("visibility", "presence")]
        valid = all(value and float(value) >= threshold for value in quality)
        for axis in POSE_AXES:
            values[f"{name}_{axis}"] = row[prefix + axis] if valid or axis in POSE_AXES[3:] else ""
    for slot in range(2):
        prefix = f"hand_slot{slot}_"
        side = row[prefix + "anatomical_side"]
        if side in SIDES and row[f"{side}_hand_valid"] == "1":
            for index in range(21):
                for axis in "xyz":
                    values[f"{side}_hand_{index}_{axis}"] = row[f"{prefix}{index}_{axis}"]
    return values


NATIVE_STATES = ("head_valid", "face_valid", "expression_valid", "smiling",
                 "brow_raising", "brow_lowering")
FACE_FIELDS = ["native_index", "native_timestamp_s", "source_index_at_native_time", "source_timestamp_s",
               "roi_x", "roi_y", "roi_width", "roi_height", "cut", "openface_success",
               "openface_confidence", *NATIVE_STATES, "pitch_up_deg", "yaw_image_deg", "roll_deg",
               "smile_level", "hmad_smile", "hmad_brow_raising", "hmad_brow_lowering", "hmad_blinking",
               "hmad_gaze", *fields("face_", range(68), "xy")]


def write_face(path, raw_path, timeline, manifest):
    """Keep one row per 25fps slot, with raw points and quality side by side."""
    if raw_path is None:
        with path.open("w", newline="") as handle:
            csv.writer(handle).writerow(FACE_FIELDS)
        return
    x0, y0, x1, y1 = manifest["roi_px"]
    width, height = x1 - x0, y1 - y0
    fps, duration = manifest["source_fps"], manifest["duration_s"]
    with path.open("w", newline="") as output, timeline.open() as observations:
        writer = csv.DictWriter(output, fieldnames=FACE_FIELDS)
        writer.writeheader()
        raw_rows = iter_openface(raw_path)
        for index in range(math.ceil(duration * ANALYSIS_FPS - 1e-8)):
            t = index / ANALYSIS_FPS
            raw = next(raw_rows, {})
            line = observations.readline()
            record = json.loads(line) if line else {"info": {}, "states": {}, "scores": {}}
            info = record["info"]
            source_index = math.floor(t * fps + 1e-8)
            row = dict(native_index=index, native_timestamp_s=f"{t:.9f}",
                       source_index_at_native_time=source_index, source_timestamp_s=f"{source_index / fps:.9f}",
                       roi_x=x0, roi_y=y0, roi_width=width, roi_height=height,
                       cut=int(info.get("face_reason") == "camera_cut"))
            for key in ("openface_success", "openface_confidence", *NATIVE_STATES,
                        "pitch_up_deg", "yaw_image_deg", "roll_deg", "smile_level"):
                row[key] = info.get(key, record["states"].get(key))
            for key, value in info.get("native_hmad", {}).items():
                row["hmad_" + key] = value
            for landmark in range(68):
                for axis, size in (("x", width), ("y", height)):
                    value = raw.get(f"{axis}_{landmark}")
                    row[f"face_{landmark}_{axis}"] = None if value is None else value / size
            row.update({key: value for key, value in record["scores"].items()
                        if key.startswith(("AU", "pose_"))})
            fields_now = set(row) - set(writer.fieldnames)
            if index == 0 and fields_now:
                # Rewrite the header once with this native export's AU and pose schema.
                output.seek(0)
                writer.fieldnames = FACE_FIELDS + sorted(fields_now)
                writer.writeheader()
            writer.writerow({key: int(value) if isinstance(value, bool) else value for key, value in row.items()})
