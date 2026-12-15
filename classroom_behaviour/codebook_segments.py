"""Envision video adapter, reproducible segment imports and candidate slicing."""

from collections import deque
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback

if __name__ == "__main__":
    # Avoid importing the main pipeline or its native dependencies here.
    import hashlib

    def sha256(path):
        with path.open("rb") as handle:
            digest = hashlib.sha256()
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
            return digest.hexdigest()
else:
    from .codebook_measurements import AGENT_FIELDS, agent_row
    from .native_tracking import resolve_executable, sha256


DETECTOR_VERSION = "3.0.8"
SEGMENT_FIELDS = ["segment_id", "start_s", "end_s_exclusive", "detector_label", "score", "status"]
PROVENANCE_FIELDS = ("source_sha256", "roi_px", "source_start_s", "duration_s")


def read_segments(path, provenance, *, require_sidecar=True):
    if require_sidecar:
        supplied = json.loads(path.with_suffix(".manifest.json").read_text())
        mismatched = [name for name in PROVENANCE_FIELDS if supplied.get(name) != provenance[name]]
        if mismatched:
            raise ValueError(f"Detector segment provenance mismatch for {', '.join(mismatched)}")
        if supplied.get("status") != "complete":
            raise ValueError("Detector import requires status=complete in the sidecar")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle, skipinitialspace=True)
        names = set(reader.fieldnames or ())
        start_key = "start_s" if "start_s" in names else "start_time"
        end_key = "end_s_exclusive" if "end_s_exclusive" in names else "end_time"
        label_key = "detector_label" if "detector_label" in names else "label"
        if not {start_key, end_key, label_key} <= names:
            raise ValueError("Missing detector segment time or label columns")
        duration = provenance["duration_s"]
        # Envision's video interface includes the final whole source frame.
        # Its last boundary may be slightly beyond an exact --seconds selection.
        encoded_end = (provenance["frames"] / provenance["source_fps"]
                       if end_key == "end_time" and "frames" in provenance else duration)
        for index, row in enumerate(reader, 1):
            start, end = float(row[start_key]), float(row[end_key])
            label = row[label_key]
            score = row.get("score") or row.get("confidence") or ""
            if (not (0 <= start < min(end, duration) and end <= max(duration, encoded_end) + 1e-7)
                    or label not in {"Gesture", "Move", "NoGesture", "No gesture", "NoGesture/Move"}
                    or (score != "" and not math.isfinite(float(score)))):
                raise ValueError(f"Invalid detector segment at data row {index}")
            yield dict(segment_id=f"d{index:06}", start_s=start, end_s_exclusive=min(end, duration),
                       detector_label=label, score=score, status="detected")


def split_cores(rows, cuts, duration, settings, source_fps):
    """Sort and union overlapping rows, then split the union at cuts and chunk edges."""
    eligible = {"Gesture", "Move"} if settings.include_move else {"Gesture"}
    merged = []
    for row in sorted(rows, key=lambda item: (item["start_s"], item["end_s_exclusive"])):
        row["status"] = "included" if row["detector_label"] in eligible else "excluded_label"
        if row["status"] != "included":
            continue
        start, end = row["start_s"], row["end_s_exclusive"]
        if merged and start < merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
            merged[-1][2].append(row["segment_id"])
        else:
            merged.append([start, end, [row["segment_id"]]])
    sample_interval = max(1, round(source_fps / settings.sample_hz)) / source_fps
    # Reserve space conservatively for all 186 numeric coordinates per row and context.
    max_rows = max(1, (settings.max_csv_bytes - 5000) // 3200)
    context_rows = 2 * math.ceil(settings.context_s / sample_interval)
    max_seconds = (max_rows - context_rows - 2) * sample_interval
    if max_seconds <= 0:
        raise ValueError("Codebook CSV budget is too small for configured context and sampling")
    step = min(settings.chunk_s, max_seconds)
    chunks = []
    bounds = [0.0, *sorted({t for t in cuts if 0 < t < duration}), duration]
    for start, end, detector_ids in merged:
        for cut_start, cut_end in zip(bounds, bounds[1:]):
            lo, hi = max(start, cut_start), min(end, cut_end)
            if lo >= hi:
                continue
            group = f"g{len(chunks) + 1:06}"
            while lo < hi - 1e-9:
                stop = min(hi, lo + step)
                chunks.append(dict(segment_id=f"s{len(chunks) + 1:06}", group_id=group,
                                   start_s=lo, end_s_exclusive=stop, detector_ids=detector_ids,
                                   context_start_s=max(cut_start, lo - settings.context_s),
                                   context_end_s=min(cut_end, stop + settings.context_s)))
                lo = stop
    return chunks


def export_inputs(run, chunks, manifest, settings):
    """Use a streaming source scan and buffer only rows in the active context."""
    target = run / "agent_inputs"
    target.mkdir(exist_ok=True)
    fps = manifest["source_fps"]
    stride = max(1, round(fps / settings.sample_hz))
    window = deque()
    with (run / "pose_hands.csv").open(newline="") as handle:
        rows = iter(csv.DictReader(handle))
        incoming = next(rows, None)
        for chunk in chunks:
            lo, hi = chunk["context_start_s"], chunk["context_end_s"]
            start, end = chunk["start_s"], chunk["end_s_exclusive"]
            while window and window[0][0] < lo - 1e-8:
                window.popleft()
            while incoming is not None:
                t = int(incoming["frame_index"]) / fps
                if t >= hi - 1e-8:
                    break
                if t >= lo - 1e-8:
                    window.append((t, incoming))
                incoming = next(rows, None)
            selected = [(t, row) for t, row in window if t < hi - 1e-8 and
                        int(row["frame_index"]) % stride == 0]
            if not any(start - 1e-8 <= t < end - 1e-8 for t, _ in selected):
                candidate = next(((t, row) for t, row in window if start - 1e-8 <= t < end - 1e-8), None)
                if candidate is not None:
                    selected = sorted([*selected, candidate], key=lambda item: item[0])
            path = target / f'{chunk["segment_id"]}.csv'
            observed = 0
            with path.open("w", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=AGENT_FIELDS)
                writer.writeheader()
                for t, row in selected:
                    core = start - 1e-8 <= t < end - 1e-8
                    values = agent_row(row, chunk["segment_id"], core, manifest["pose_quality_threshold"])
                    observed += int(core and row["cut"] == "0" and any(
                        values.get(f"{side}_shoulder_x", "") != "" and values.get(f"{side}_wrist_x", "") != ""
                        for side in ("left", "right")))
                    writer.writerow(values)
            size = path.stat().st_size
            chunk.update(csv_sha256=sha256(path), bytes=size, rows=len(selected),
                         status="oversize" if size > settings.max_csv_bytes else
                         "ready" if observed else "insufficient_evidence")


def run_envision(run, manifest, args, settings):
    """Run Envision's documented video interface in an optional separate interpreter."""
    work = run / "detector"
    work.mkdir(exist_ok=True)
    status_path = work / "adapter.json"
    if status_path.exists():
        status_path.unlink()
    installed_python = Path(__file__).resolve().parents[1] / ".runtime/envision/bin/python"
    python = Path(args.envision_python or (installed_python if installed_python.is_file() else sys.executable)).absolute()
    adapter = Path(__file__).resolve()
    log = work / "detector.log"
    if args.detector_segments:
        raise ValueError("Use offline import or the local detector, one at a time")
    try:
        with log.open("w") as handle:
            environment = os.environ.copy()
            if settings.detector_pythonpath:
                environment["PYTHONPATH"] = settings.detector_pythonpath
            environment.setdefault("MPLCONFIGDIR", "/tmp/ureca-matplotlib")
            environment.setdefault("PYTHONUNBUFFERED", "1")
            openmp = python.parent.parent / "lib/ureca-openmp"
            if sys.platform == "darwin" and (openmp / "libomp.dylib").is_file():
                paths = [str(openmp), environment.get("DYLD_LIBRARY_PATH", "")]
                environment["DYLD_LIBRARY_PATH"] = os.pathsep.join(filter(None, paths))
            probe = subprocess.run([str(python), str(adapter), "__probe__", str(status_path)], env=environment,
                                   stdout=handle, stderr=subprocess.STDOUT, check=False, timeout=60)
            status = json.loads(status_path.read_text()) if status_path.exists() else {}
            if probe.returncode:
                return status or {"status": "failed", "detail": f"Detector probe failed. See {log.name}."}
            status_path.unlink()
            ffmpeg = resolve_executable(args.ffmpeg, "ffmpeg")
            cropped = work / "input"
            cropped.mkdir(exist_ok=True)
            source = cropped / "teacher.mp4"
            x0, y0, x1, y1 = manifest["roi_px"]
            subprocess.run([str(ffmpeg), "-y", "-nostdin", "-v", "error", "-i", manifest["source"],
                            "-frames:v", str(manifest["frames"]), "-vf",
                            f"crop={x1-x0}:{y1-y0}:{x0}:{y0}:exact=1",
                            "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv444p", str(source)],
                           stdout=handle, stderr=subprocess.STDOUT, check=True)
            output = work / "envision_output"
            output.mkdir(exist_ok=True)
            subprocess.run([str(python), str(adapter), str(status_path), str(cropped), str(output),
                            str(settings.gesture_threshold), str(settings.motion_threshold), str(settings.detector_min_gap_s),
                            str(settings.detector_min_length_s)], env=environment, stdout=handle,
                           stderr=subprocess.STDOUT, check=False)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        return {"status": "failed", "detail": str(error)}
    return json.loads(status_path.read_text()) if status_path.exists() else {
        "status": "failed", "detail": "Detector process exited without a result. See detector/detector.log."}


def create_detector(factory, **options):
    try:
        return factory(**options), None
    except RuntimeError as error:
        if sys.platform != "darwin" or not str(error).startswith("Failed to parse: node {"):
            raise

    # Some Apple Silicon wheels fail to parse escaped bytes in Holistic's
    # text graph. Pass the same already-configured graph as binary protobuf.
    from tempfile import NamedTemporaryFile
    from mediapipe.python._framework_bindings import calculator_graph

    open_graph = calculator_graph.CalculatorGraph

    def binary_graph(**kwargs):
        config = kwargs.get("graph_config")
        if not hasattr(config, "SerializeToString"):
            return open_graph(**kwargs)
        with NamedTemporaryFile(suffix=".binarypb") as graph:
            graph.write(config.SerializeToString())
            graph.flush()
            return open_graph(binary_graph_path=graph.name)

    calculator_graph.CalculatorGraph = binary_graph
    try:
        return factory(**options), "binary Holistic graph"
    finally:
        calculator_graph.CalculatorGraph = open_graph


def worker(arguments):
    """Standalone worker; it uses the detector interpreter's packages exclusively."""
    from importlib.metadata import distribution, version

    probing = arguments[0] == "__probe__"
    status_path = Path(arguments[1] if probing else arguments[0])
    status = {"status": "failed"}
    try:
        installed = version("envisionhgdetector")
        status["version"] = installed
        from envisionhgdetector import GestureDetector
        if probing:
            status["status"] = "available"
        else:
            _, source, output, threshold, motion, gap, length = arguments
            source, output = Path(source), Path(output)
            detector, compatibility = create_detector(
                GestureDetector, model_type="lightgbm", gesture_threshold=float(threshold),
                motion_threshold=float(motion), min_gap_s=float(gap), min_length_s=float(length))
            status["compatibility"] = compatibility
            # Preserve the specific weight file hashes with every successful run.
            package = distribution("envisionhgdetector")
            weight = package.locate_file("envisionhgdetector/model/lightgbm_default.pkl")
            if not weight.is_file():
                raise RuntimeError("Missing Envision LightGBM weights")
            status["weight_sha256"] = {weight.name: sha256(weight)}
            status["detector_module_sha256"] = sha256(package.locate_file("envisionhgdetector/detector.py"))
            if installed != DETECTOR_VERSION:
                raise RuntimeError(f"Expected Envision {DETECTOR_VERSION}, found {installed}")
            import cv2
            video = source / "teacher.mp4"
            cap = cv2.VideoCapture(str(video))
            fps = cap.get(cv2.CAP_PROP_FPS)
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            if not fps or not frames:
                raise RuntimeError("Cannot open the detector's teacher crop")
            result = detector.predict_video(str(video))
            predictions, stats, segments = result[:3]
            if predictions.empty:
                raise RuntimeError(f"Detector generated no frame predictions: {stats}")
            # The upstream terminal segment uses the last positive sample instead of
            # an exclusive boundary when the sequence ends still positive.
            terminal = predictions.iloc[-1]
            if not segments.empty and terminal["label"] in ("Gesture", "Move"):
                last = segments.index[-1]
                if abs(segments.at[last, "end_time"] - terminal["time"]) < 1e-7:
                    segments.at[last, "end_time"] = min(frames / fps, terminal["time"] + 1 / fps)
                    segments.at[last, "duration"] = segments.at[last, "end_time"] - segments.at[last, "start_time"]
            segment_path = output / "teacher_segments.csv"
            prediction_path = output / "teacher_predictions.csv"
            if segments.empty:
                segments = segments.reindex(columns=["start_time", "end_time", "labelid", "label", "duration"])
            segments.to_csv(segment_path, index=False)
            predictions.to_csv(prediction_path, index=False)
            status.update(status="complete", segments=str(segment_path),
                          predictions=str(prediction_path), fps=fps, frames=frames,
                          labels=list(detector.model.gesture_labels),
                          backends={name: version(name) for name in
                                    ("mediapipe", "numpy", "lightgbm", "scikit-learn", "protobuf")})
    except (ImportError, ModuleNotFoundError) as error:
        status.update(status="unavailable", detail=str(error))
    except Exception as error:
        traceback.print_exc()
        first_line = str(error).partition("\n")[0][:240]
        status["detail"] = f"{type(error).__name__}: {first_line} (see detector/detector.log)"
    status_path.write_text(json.dumps(status) + "\n")
    return int(status["status"] not in {"available", "complete"})


if __name__ == "__main__":
    sys.exit(worker(sys.argv[1:]))
