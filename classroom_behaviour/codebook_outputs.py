"""Coverage accounting and review rendering for the codebook."""

from bisect import bisect_right
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import subprocess

import cv2

from .codebook_rules import BODY_CODES, CODES, NAMES, event
from .native_tracking import resolve_executable


EPS = 1e-8
HAND_REQUIRED = set(BODY_CODES) - {"B03", "B05"}
EVENT_COLUMNS = ("event_id", "label", "name", "start_s", "end_s_exclusive", "duration_s",
                 "active_s", "side", "source", "cycle_count", "cycle_onsets_s", "segment_ids", "evidence", "review")
WINDOW_COLUMNS = ("window_index", "start_s", "end_s_exclusive", "code", "name", "active_s",
                  "observed_s", "unknown_s", "event_count", "events_per_10_observed_minutes",
                  "raw_cycle_count", "detector_observed_s", "detector_negative_s", "candidate_s",
                  "agent_reviewed_s", "estimate")


def union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if end <= start + EPS:
            continue
        if merged and start <= merged[-1][1] + EPS:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def intersection(first, second):
    i = j = 0
    while i < len(first) and j < len(second):
        a, b = first[i]
        c, d = second[j]
        if min(b, d) > max(a, c) + EPS:
            yield max(a, c), min(b, d)
        if b < d:
            i += 1
        else:
            j += 1


def difference(first, second):
    j = 0
    for a, b in first:
        while j < len(second) and second[j][1] <= a + EPS:
            j += 1
        while j < len(second) and second[j][0] < b - EPS:
            c, d = second[j]
            if a + EPS < c:
                yield a, min(b, c)
            a = max(a, d)
            if a >= b - EPS:
                break
            j += 1
        if a < b - EPS:
            yield a, b


def pose_coverage(run, manifest):
    fps, duration = manifest["source_fps"], manifest["duration_s"]
    threshold = manifest["pose_quality_threshold"]
    quality = defaultdict(list)
    with (run / "pose_hands.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            index = int(row["frame_index"])
            a, b = index / fps, min((index + 1) / fps, duration)
            if row["cut"] == "1" or row["pose_detected"] != "1" or b <= a:
                continue
            pose_sides = []
            for side, shoulder, wrist in (("left", 11, 15), ("right", 12, 16)):
                points = [row[f"pose_{index}_{axis}"] for index in (shoulder, wrist)
                          for axis in ("visibility", "presence")]
                if all(point and float(point) >= threshold for point in points):
                    pose_sides.append(side)
            if not pose_sides:
                continue
            span = (a, b)
            quality["pose"].append(span)
            valid_hands = [side for side in pose_sides if row[f"{side}_hand_valid"] == "1"]
            if valid_hands:
                quality["hand"].append(span)
            for side in valid_hands:
                quality[side].append(span)
            if len(valid_hands) == 2:
                quality["both"].append(span)
    return {key: union(quality[key]) for key in ("pose", "hand", "left", "right", "both")}


def event_span(item):
    return item["start_s"], item["end_s_exclusive"]


def collect_body(chunks, results):
    """Keep source replies for audit; merge only overlapping or adjacent chunk continuations."""
    grouped = defaultdict(list)
    candidates, reviewed, uncertain = [], [], []
    audit = []
    for chunk in chunks:
        segment = chunk["segment_id"]
        candidates.append(event_span(chunk))
        response = results[segment]["response"]
        if response is None:
            continue
        reviewed.append(event_span(chunk))
        reply_events = response["events"]
        for item in reply_events:
            entry = {**item, "segment_id": segment, "review": ""}
            audit.append(entry)
            if item["label"] == "UNCERTAIN":
                uncertain.append(event_span(item))
            if item["label"] not in BODY_CODES:
                continue
            if any(other is not item and other["label"] in BODY_CODES and item["label"] != other["label"]
                   and item["side"] == other["side"] and item["side"] != "unknown"
                   and item["start_s"] < other["end_s_exclusive"] and other["start_s"] < item["end_s_exclusive"]
                   for other in reply_events):
                entry["review"] = "overlapping_labels_same_side"
            grouped[(item["label"], item["side"], chunk["group_id"])].append((entry, chunk))
    events = []
    for (label, side, _), entries in grouped.items():
        entries.sort(key=lambda pair: event_span(pair[0]))
        merged = []
        for item, chunk in entries:
            start, end = event_span(item)
            previous, previous_chunk = merged[-1] if merged else (None, None)
            adjacent = (previous is not None and previous_chunk["segment_id"] != chunk["segment_id"]
                        and abs(previous_chunk["end_s_exclusive"] - chunk["start_s"]) <= EPS
                        and abs(previous["end_s_exclusive"] - start) <= EPS)
            if previous and (start < previous["end_s_exclusive"] - EPS or adjacent):
                previous["end_s_exclusive"] = max(previous["end_s_exclusive"], end)
                if chunk["segment_id"] not in previous["segment_ids"].split():
                    previous["segment_ids"] += " " + chunk["segment_id"]
                if item["evidence"] not in previous["evidence"]:
                    previous["evidence"] += " | " + item["evidence"]
                previous["review"] = previous["review"] or item["review"] or ("chunk_continuation" if adjacent else "")
                merged[-1] = previous, chunk
            else:
                record = event(label, start, end, item["evidence"], side=side,
                               source="agent", segment_ids=(chunk["segment_id"],))
                record["review"] = item["review"]
                merged.append((record, chunk))
        events.extend(item for item, _ in merged)
    return events, union(candidates), union(reviewed), union(uncertain), audit


class Timeline:
    def __init__(self, intervals):
        self.intervals = intervals
        self.starts = [a for a, _ in intervals]
        self.ends = [b for _, b in intervals]

    def contains(self, t):
        index = bisect_right(self.starts, t + EPS) - 1
        return index >= 0 and t < self.ends[index] - EPS

    def seconds(self, a, b):
        left, right = bisect_right(self.ends, a + EPS), bisect_right(self.starts, b - EPS)
        return sum(max(0, min(b, y) - max(a, x)) for x, y in self.intervals[left:right])


def window_rows(duration, window_s, observed, active, events, detector, negative, candidates, reviewed):
    labels = defaultdict(list)
    for item in events:
        labels[item["label"]].append(item)
    for window in range(math.ceil(duration / window_s - EPS)):
        a, b = window * window_s, min((window + 1) * window_s, duration)
        for code in CODES:
            seen = min(b - a, observed[code].seconds(a, b))
            on = active[code].seconds(a, b)
            starts = [item for item in labels[code] if a <= item["start_s"] < b]
            body = code in BODY_CODES
            yield dict(window_index=window, start_s=a, end_s_exclusive=b, code=code, name=NAMES[code],
                       active_s=round(on, 8), observed_s=round(seen, 8), unknown_s=round(b - a - seen, 8),
                       event_count=len(starts) if seen > EPS else "",
                       events_per_10_observed_minutes=round(len(starts) * 600 / seen, 8) if seen > EPS else "",
                       raw_cycle_count=sum(a <= onset < b for item in labels[code] for onset in
                                           item.get("cycle_onsets_s", [item["start_s"]] * item["cycle_count"]))
                       if code in ("H01", "H02") and seen > EPS else "",
                       detector_observed_s=round(detector.seconds(a, b), 8) if body else "",
                       detector_negative_s=round(negative.seconds(a, b), 8) if body else "",
                       candidate_s=round(candidates.seconds(a, b), 8) if body else "",
                       agent_reviewed_s=round(reviewed.seconds(a, b), 8) if body else "",
                       estimate="detector_gated" if body else "local_rule")


def write_rows(path, columns, rows):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_outputs(run, manifest, settings, chunks, results, local, detector_intervals):
    local_events, local_observed, ambiguous_scans = local
    body_events, candidate, reviewed, uncertain, audit = collect_body(chunks, results)
    quality = pose_coverage(run, manifest)
    detector = union(detector_intervals)
    detector_valid = list(intersection(detector, quality["pose"]))
    negative = list(difference(detector_valid, candidate))
    observed = {code: union(spans) for code, spans in local_observed.items()}
    observed["H04"] = list(difference(observed["H04"], union(ambiguous_scans)))
    for code in BODY_CODES:
        branch_quality = quality["both"] if code == "B11" else quality["hand"] if code in HAND_REQUIRED else quality["pose"]
        reviewed_valid = intersection(list(difference(reviewed, uncertain)), branch_quality)
        negatives = intersection(negative, branch_quality) if settings.detector_negative else ()
        observed[code] = union([*reviewed_valid, *negatives])

    active = defaultdict(list)
    events = []
    for item in [*local_events, *body_events]:
        label = item["label"]
        if label in BODY_CODES:
            hand_quality = quality.get(item["side"], quality["hand"])
            if label == "B11":
                hand_quality = quality["both"]
            elif label not in HAND_REQUIRED:
                hand_quality = quality["pose"]
            elif item["side"] in ("left", "right") and not hand_quality:
                hand_quality = []
            spans = list(intersection([event_span(item)], hand_quality))
        else:
            spans = list(intersection([event_span(item)], observed[label]))
        if not spans:
            if item["source"] == "agent":
                for entry in audit:
                    if (entry["segment_id"] in item["segment_ids"].split() and
                            entry["label"] == label and entry["side"] == item["side"]):
                        entry["review"] = entry["review"] or "insufficient_coordinate_coverage"
            continue
        if label in BODY_CODES and (spans[0][0], spans[-1][1]) != event_span(item):
            item = {**item, "start_s": spans[0][0], "end_s_exclusive": spans[-1][1],
                    "review": item.get("review") or "event_clipped_to_coordinate_coverage"}
        active[label].extend(spans)
        events.append({**item, "active_s": round(sum(b - a for a, b in spans), 8)})
    events.sort(key=lambda item: (item["start_s"], item["label"], item["end_s_exclusive"]))
    for code in CODES:
        active[code] = Timeline(union(active[code]))
        observed[code] = Timeline(union([*observed[code], *active[code].intervals]))
    detector, negative, candidate, reviewed = map(Timeline, (detector, negative, candidate, reviewed))

    with (run / "agent_event_audit.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["segment_id", "label", "start_s",
                                                   "end_s_exclusive", "side", "evidence", "review"])
        writer.writeheader()
        writer.writerows(audit)
    write_rows(run / "codebook_events.csv", EVENT_COLUMNS,
               (dict(event_id=f"e{i:06}", name=NAMES[item["label"]], review=item.get("review", ""),
                     duration_s=round(item["end_s_exclusive"] - item["start_s"], 8),
                     cycle_onsets_s=json.dumps(item["cycle_onsets_s"]) if "cycle_onsets_s" in item else "",
                     **{k: v for k, v in item.items() if k not in ("review", "cycle_onsets_s")})
                for i, item in enumerate(events, 1)))
    duration, fps = manifest["duration_s"], manifest["source_fps"]
    write_rows(run / "codebook_windows.csv", WINDOW_COLUMNS,
               window_rows(duration, manifest["window_seconds"], observed, active, events,
                           detector, negative, candidate, reviewed))

    def frame_rows():
        pose = Timeline(quality["pose"])
        for index in range(manifest["frames"]):
            t = index / fps
            yield dict(frame_index=index, timestamp_s=f"{t:.9f}", pose_observed=int(pose.contains(t)),
                       detector_observed=int(detector.contains(t)), candidate=int(candidate.contains(t)),
                       agent_reviewed=int(reviewed.contains(t)),
                       **{code: int(active[code].contains(t)) if observed[code].contains(t) else ""
                          for code in CODES})

    write_rows(run / "codebook_frames.csv", ("frame_index", "timestamp_s", "pose_observed",
                                            "detector_observed", "candidate", "agent_reviewed", *CODES),
               frame_rows())
    return dict(events=len(events), detector_observed_s=detector.seconds(0, duration),
                detector_negative_s=negative.seconds(0, duration), candidate_s=candidate.seconds(0, duration),
                agent_reviewed_s=reviewed.seconds(0, duration))


def render_review(run, manifest, draw_panel, ffmpeg):
    """Add research labels to the saved review render without rerunning tracking."""
    video = cv2.VideoCapture(str(run / "review_base.mp4"))
    width, height = manifest["source_size"]
    output = run / (Path(manifest["source"]).stem + "_codebook_" + manifest["view"] + ".mp4")
    temporary = output.with_suffix(".tmp.mp4")
    executable = resolve_executable(ffmpeg, "ffmpeg")
    detector_status = manifest["stage"]["detector"]
    stage = detector_status["status"]
    detector_name = "EnvisionHGDetector"
    if detector_status.get("source") == "offline_import":
        detector_name += " (imported)"
    with (run / "segments.csv").open(newline="") as handle:
        spans = sorted((float(row["start_s"]), float(row["end_s_exclusive"]), row["detector_label"], row["segment_id"])
                       for row in csv.DictReader(handle) if row["status"] == "included")
    upcoming = iter(spans)
    next_segment = next(upcoming, None)
    active_segments = []
    try:
        with (run / "codebook_frames.csv").open(newline="") as frames, (run / "review_encode.log").open("w") as log:
            command = [str(executable), "-nostdin", "-v", "error", "-y", "-f", "rawvideo",
                       "-pixel_format", "bgr24", "-video_size", f"{width}x{height}",
                       "-framerate", str(manifest["source_fps"]), "-i", "pipe:0", "-an",
                       "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset",
                       "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)]
            with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=log, stderr=log) as encoder:
                try:
                    for row in csv.DictReader(frames):
                        ok, frame = video.read()
                        if not ok:
                            raise RuntimeError(f'Review base ended before frame {row["frame_index"]}')
                        states = {f"{code} {NAMES[code]}": None if not row[code] else row[code] == "1"
                                  for code in CODES}
                        t = float(row["timestamp_s"])
                        while next_segment is not None and next_segment[0] <= t + EPS:
                            active_segments.append(next_segment)
                            next_segment = next(upcoming, None)
                        active_segments = [segment for segment in active_segments if segment[1] > t + EPS]
                        candidate = row["candidate"] == "1"
                        if candidate:
                            labels = "/".join(sorted({label for _, _, label, _ in active_segments})) or "Movement"
                            lines = [f"{detector_name} | {labels} candidate"]
                            lines.extend(f"{segment_id} | {a:.2f}-{b:.2f}s" for a, b, _, segment_id in active_segments[:2])
                            lines.append("Body classification | Reviewed" if row["agent_reviewed"] == "1"
                                         else "Body classification | No validated result")
                        elif stage != "complete":
                            lines = [f"{detector_name} | {stage.title()}"]
                        elif row["detector_observed"] == "1":
                            lines = [f"{detector_name} | No candidate"]
                        else:
                            lines = [f"{detector_name} | No detector coverage"]
                        draw_panel(frame, states, {"pose_detected": row["pose_observed"] == "1",
                                                  "status_lines": lines, "detector_candidate": candidate}, t)
                        encoder.stdin.write(frame.tobytes())
                finally:
                    encoder.stdin.close()
                if encoder.wait() != 0:
                    raise RuntimeError("Review encoding failed; see review_encode.log")
        temporary.replace(output)
    finally:
        video.release()
    return output
