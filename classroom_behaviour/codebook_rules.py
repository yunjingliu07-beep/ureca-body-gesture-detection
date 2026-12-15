"""Versioned local head and face decisions for the research codebook."""

from collections import deque
import csv
from dataclasses import dataclass
from itertools import groupby
import math
from statistics import median

from .config import HeadRules, positive_settings
from .facial_expressions import CycleDetector, number


BODY_CODES = tuple(f"B{i:02}" for i in range(1, 12))
HEAD_CODES = ("H01", "H02", "H03", "H04")
FACE_CODES = ("F01", "F02", "F03")
CODES = (*BODY_CODES, *HEAD_CODES, *FACE_CODES)
NAMES = dict(zip(CODES, (
    "Pointing", "Tracing", "Beat gesture", "Representational gesture", "Sweeping gesture",
    "Finger raising", "Open palm or raised hand", "Beckoning", "Thumbs-up", "Ear cupping",
    "Clapping", "Nodding", "Head shaking", "Head tilting", "Classroom scanning",
    "Smiling", "Eyebrow raising", "Frowning",
)))
CODEBOOK_VERSION = "1.0"
LOCAL_RULES_VERSION = "1.0"
HEAD_EVIDENCE = (
    "Downward pitch excursion and return, with pitch greater than yaw and roll",
    "Repeated rapid alternating yaw extrema",
    "Sustained roll relative to the calibrated neutral",
    "Slow yaw sweep with successive orientation dwells; targets unspecified",
)
FACE_EVIDENCE = ("Quality-masked HMAD smile", "Quality-masked HMAD brow raising",
                 "Quality-masked HMAD brow lowering, a proxy for frowning")


@dataclass(frozen=True)
class Settings:
    include_move: bool = False
    detector_negative: bool = True
    context_s: float = .25
    chunk_s: float = 6
    sample_hz: float = 10
    max_csv_bytes: int = 90000
    model_context_tokens: int = 120000
    max_output_tokens: int = 2600
    gesture_threshold: float = .6
    motion_threshold: float = .6
    detector_min_gap_s: float = .3
    detector_min_length_s: float = .5
    detector_pythonpath: str = ""
    agent_endpoint: str = ""
    agent_model: str = ""
    agent_key_env: str = "URECA_AGENT_API_KEY"
    agent_workers: int = 3
    request_timeout_s: float = 60
    request_attempts: int = 3
    smoothing_frames: int = 3
    max_gap_s: float = .12
    calibration_s: float = 2
    neutral_roll_deg: float | None = None
    tilt_on_deg: float = 12
    tilt_off_deg: float = 8
    tilt_min_s: float = .4
    compensate_torso_roll: bool = True
    shake_excursion_deg: float = 10
    shake_half_cycle_s: float = .55
    scan_range_deg: float = 28
    scan_dwell_s: float = .28
    scan_min_s: float = 1.1
    scan_max_s: float = 5
    face_min_s: float = .12
    merge_gap_s: float = .20

    def __post_init__(self):
        flags = ("include_move", "detector_negative", "compensate_torso_roll")
        strings = ("detector_pythonpath", "agent_endpoint", "agent_model", "agent_key_env")
        counts = ("max_csv_bytes", "model_context_tokens", "max_output_tokens", "request_attempts", "agent_workers",
                  "smoothing_frames")
        positive_settings(self, (*flags, *strings, "neutral_roll_deg", "context_s", "merge_gap_s"))
        if not all(isinstance(getattr(self, name), bool) for name in flags):
            raise ValueError("Codebook policy flags must be true or false")
        if not all(isinstance(getattr(self, name), str) for name in strings):
            raise ValueError("Codebook endpoint, model, environment key and Python path must be strings")
        if not all(type(getattr(self, name)) is int for name in counts):
            raise ValueError("Codebook sizes, smoothing frames and attempts must be integers")
        if self.agent_workers > 4:
            raise ValueError("Use at most four concurrent ChatGPT requests")
        if not all(type(value) in (float, int) and math.isfinite(value) and value >= 0
                   for value in (self.context_s, self.merge_gap_s)):
            raise ValueError("Codebook context and merge gap must be finite and nonnegative")
        if self.neutral_roll_deg is not None and not math.isfinite(self.neutral_roll_deg):
            raise ValueError("Codebook neutral roll must be finite")
        if (self.tilt_off_deg >= self.tilt_on_deg or self.scan_min_s >= self.scan_max_s
                or max(self.gesture_threshold, self.motion_threshold) > 1 or not self.agent_key_env.strip()):
            raise ValueError("Invalid codebook thresholds or agent environment key")


def event(label, start, end, evidence, *, cycles=0, side="unknown", source="local", segment_ids=()):
    return dict(label=label, start_s=start, end_s_exclusive=end, side=side, evidence=evidence,
                cycle_count=cycles, source=source, segment_ids=" ".join(segment_ids))


def distance(a, b):
    return (a - b + 180) % 360 - 180


def unwrap(values):
    output = [values[0]]
    for value in values[1:]:
        output.append(output[-1] + distance(value, output[-1]))
    return output


def smooth(values, width):
    history = deque(maxlen=width)
    for value in unwrap(values):
        history.append(value)
        yield median(history)


def positive_spans(values, times, duration, minimum, gap):
    spans = []
    for value, run in groupby(zip(times, values), key=lambda item: item[1]):
        times_in_run = [t for t, _ in run]
        if value:
            spans.append((times_in_run[0], min(duration, times_in_run[-1] + .04)))
        elif value is None:
            spans.append(None)
    merged = []
    for span in spans:
        if span is None:
            if merged and merged[-1] is not None:
                merged.append(None)
        elif merged and merged[-1] and span[0] - merged[-1][1] <= gap + 1e-8:
            merged[-1] = (merged[-1][0], span[1])
        else:
            merged.append(span)
    return [span for span in merged if span and span[1] - span[0] >= minimum - 1e-8]


def yaw_reversals(times, yaw, amplitude):
    """Return confirmed extrema with enough movement to establish a reversal."""
    first = extreme = 0
    direction = 0
    result = []
    for index in range(1, len(yaw)):
        delta = yaw[index] - yaw[extreme]
        if not direction and abs(yaw[index] - yaw[first]) >= amplitude:
            direction, extreme = (1 if yaw[index] > yaw[first] else -1), index
            result.append((times[first], yaw[first]))
        elif direction and direction * delta > 0:
            extreme = index
        elif direction and direction * delta <= -amplitude:
            result.append((times[extreme], yaw[extreme]))
            direction, extreme = -direction, index
    if direction:
        result.append((times[extreme], yaw[extreme]))
    return result


def head_block(rows, duration, settings, head_rules):
    times = [row["t"] for row in rows]
    pitch, yaw, roll = [list(smooth([row[key] for row in rows], settings.smoothing_frames))
                        for key in ("pitch", "yaw", "roll")]
    detector = CycleDetector("H01", head_rules)
    angles = {}
    nods = []
    for t, p, y, r in zip(times, pitch, yaw, roll):
        while angles and t - next(iter(angles)) > head_rules.cycle_max_s + .08:
            del angles[next(iter(angles))]
        angles[t] = (p, y, r)
        cycle = detector.update(t, p)
        if cycle:
            start, peak = angles[cycle["start_s"]], angles[cycle["peak_s"]]
            pitch_motion = peak[0] - start[0]  # Input sign: upward is positive.
            lateral = max(abs(peak[1] - start[1]), abs(peak[2] - start[2]))
            if pitch_motion < 0 and -pitch_motion > lateral:
                a, b = cycle["start_s"], min(duration, t + .04)
                if nods and a - nods[-1]["end_s_exclusive"] <= settings.merge_gap_s:
                    nods[-1]["end_s_exclusive"] = b
                    nods[-1]["cycle_count"] += 1
                    nods[-1]["cycle_onsets_s"].append(a)
                elif b > a:
                    nods.append({**event("H01", a, b, HEAD_EVIDENCE[0], cycles=1), "cycle_onsets_s": [a]})
    extrema = yaw_reversals(times, yaw, settings.shake_excursion_deg)
    fast_groups = []
    for a, b in zip(extrema, extrema[1:]):
        if .08 <= b[0] - a[0] <= settings.shake_half_cycle_s:
            if fast_groups and fast_groups[-1][-1] == a:
                fast_groups[-1].append(b)
            else:
                fast_groups.append([a, b])
    # Three fast legs require at least two reversals, beyond a turn and return.
    shakes = []
    for points in fast_groups:
        if len(points) >= 4:
            cycles = [points[index][0] for index in range(0, len(points) - 2, 2)]
            shakes.append({**event("H02", points[0][0], min(duration, points[-1][0] + .04),
                                   HEAD_EVIDENCE[1], cycles=len(cycles)), "cycle_onsets_s": cycles})
    scans = []
    ambiguous = []
    dwell_frames = math.ceil(settings.scan_dwell_s * 25)
    dwells = []
    index = 0
    while index + dwell_frames <= len(times):
        samples = yaw[index:index + dwell_frames]
        if max(samples) - min(samples) <= 5:
            start = index
            anchor = median(samples)
            index += dwell_frames
            while index < len(times) and abs(yaw[index] - anchor) <= 5:
                index += 1
            dwells.append((times[start], times[index - 1], anchor))
        else:
            index += 1
    frontal = median(yaw[:max(1, math.ceil(settings.calibration_s * 25))])
    for first, second in zip(dwells, dwells[1:]):
        a, b = first[1], min(duration, second[0] + settings.scan_dwell_s)
        span = abs(first[2] - second[2])
        opposite = (first[2] - frontal) * (second[2] - frontal) < 0
        movement_time = second[0] - first[1]
        if span < settings.scan_range_deg or b - a > settings.scan_max_s:
            continue
        if any(a < e["end_s_exclusive"] and e["start_s"] < b for e in shakes):
            continue
        if opposite and b - a >= settings.scan_min_s and movement_time > settings.shake_half_cycle_s:
            scans.append(event("H04", a, b, HEAD_EVIDENCE[3]))
        else:
            ambiguous.append((a, b))
    for a, b in zip(extrema, extrema[1:]):
        if (abs(a[1] - b[1]) >= settings.scan_range_deg
                and settings.shake_half_cycle_s < b[0] - a[0] <= settings.scan_max_s
                and not any(a[0] < e["end_s_exclusive"] and e["start_s"] < b[0] for e in scans + shakes)):
            ambiguous.append((a[0], min(duration, b[0] + .04)))
    baseline_count = max(5, math.ceil(settings.calibration_s * 25))
    torso = [row["torso"] for row in rows]
    neutral_torso = [v for v in torso[:baseline_count] if v is not None]
    use_torso = settings.compensate_torso_roll and len(neutral_torso) >= 5
    torso_reference = median(neutral_torso) if use_torso else 0
    corrected = [r - distance(v, torso_reference) if use_torso and v is not None else r
                 for r, v in zip(roll, torso)]
    neutral = settings.neutral_roll_deg
    if neutral is None and len(roll) >= baseline_count:
        neutral = median([r for r, v in zip(corrected[:baseline_count], torso)
                          if v is not None or not use_torso])
    tilt_states = []
    tilted = False
    for index, r in enumerate(corrected):
        if (neutral is None or (settings.neutral_roll_deg is None and index < baseline_count)
                or (use_torso and torso[index] is None)):
            tilt_states.append(None)
            tilted = False
        else:
            tilted = abs(distance(r, neutral)) >= (settings.tilt_off_deg if tilted else settings.tilt_on_deg)
            tilt_states.append(tilted)
    evidence = HEAD_EVIDENCE[2] + (" corrected by shoulder slope" if use_torso else "")
    tilts = [event("H03", a, b, evidence)
             for a, b in positive_spans(tilt_states, times, duration, settings.tilt_min_s, settings.merge_gap_s)]
    return nods + shakes + tilts + scans, tilt_states, ambiguous


def shoulder_tilt(row, threshold):
    values = [[number(row[f"pose_{index}_{field}"]) for field in ("x", "y", "presence", "visibility")]
              for index in (11, 12)]
    if any(None in point or min(point[2:]) < threshold for point in values) or row["cut"] == "1":
        return None
    dx = (values[1][0] - values[0][0]) * int(row["roi_width"])
    dy = (values[1][1] - values[0][1]) * int(row["roi_height"])
    return math.degrees(math.atan(dy / dx)) if abs(dx) >= 8 else None


def local_results(run, manifest, settings):
    duration, fps = manifest["duration_s"], manifest["source_fps"]
    threshold = manifest["pose_quality_threshold"]
    head_rules = HeadRules(**manifest["tracking"]["head"])
    cuts = manifest["cut_times_s"]
    events = []
    observed = {code: [] for code in (*HEAD_CODES, *FACE_CODES)}
    t = []
    face = {code: [] for code in FACE_CODES}
    brow_au = []
    ambiguous = []
    with (run / "pose_hands.csv").open(newline="") as pose_handle, (run / "face_local.csv").open(newline="") as face_handle:
        pose_rows = iter(csv.DictReader(pose_handle))
        incoming = next(pose_rows, None)
        latest = None
        block = []

        def complete_block():
            if not block:
                return
            block_events, tilt_states, block_ambiguous = head_block(block, duration, settings, head_rules)
            events.extend(block_events)
            ambiguous.extend(block_ambiguous)
            for item, state in zip(block, tilt_states):
                if state is not None:
                    observed["H03"].append((item["t"], min(duration, item["t"] + .04)))
            block.clear()

        cut_iter = iter(cuts)
        next_cut = next(cut_iter, math.inf)
        for row in csv.DictReader(face_handle):
            now = int(row["native_index"]) / 25
            end = min(duration, now + .04)
            while incoming and int(incoming["frame_index"]) / fps <= now + 1e-8:
                latest, incoming = incoming, next(pose_rows, None)
            cut = row["cut"] == "1" or next_cut < end - 1e-8
            while next_cut < end - 1e-8:
                next_cut = next(cut_iter, math.inf)
            t.append(now)
            if not cut and row["brow_lowering"] == "1" and number(row.get("AU04_c")) == 1:
                brow_au.append((now, number(row.get("AU04_r"))))
            for code, key in zip(FACE_CODES, ("smiling", "brow_raising", "brow_lowering")):
                value = None if cut or row[key] == "" else row[key] == "1"
                face[code].append(value)
                if value is not None:
                    observed[code].append((now, end))
            angles = [number(row[key]) for key in ("pitch_up_deg", "yaw_image_deg", "roll_deg")]
            valid = not cut and row["head_valid"] == "1" and None not in angles
            if not valid or (block and now - block[-1]["t"] > settings.max_gap_s):
                complete_block()
            if valid:
                block.append(dict(t=now, pitch=angles[0], yaw=angles[1], roll=angles[2],
                                  torso=shoulder_tilt(latest, threshold) if latest else None))
                for code in ("H01", "H02", "H04"):
                    observed[code].append((now, end))
        complete_block()
    for code, evidence in zip(FACE_CODES, FACE_EVIDENCE):
        for a, b in positive_spans(face[code], t, duration, settings.face_min_s, settings.merge_gap_s):
            detail = evidence
            if code == "F03":
                support = [intensity for when, intensity in brow_au if a <= when < b and intensity is not None]
                if support:
                    detail += f". OpenFace AU04 also active; peak intensity {max(support):.2f}"
            events.append(event(code, a, b, detail))
    return events, observed, ambiguous
