"""Finish or resume a codebook run from its local measurements and manifests."""

from collections import Counter
import csv
from dataclasses import asdict, replace
import fcntl
import json
import math
from pathlib import Path

from .codebook_agent import PROMPT, agent_results, digest
from .codebook_outputs import render_review, union, write_outputs, write_rows
from .codebook_pipeline import write_json
from .codebook_rules import CODEBOOK_VERSION, LOCAL_RULES_VERSION, Settings, local_results
from .codebook_segments import PROVENANCE_FIELDS, SEGMENT_FIELDS, export_inputs, read_segments, run_envision, split_cores
from .native_tracking import sha256


def detector_data(run, manifest, args, settings):
    duration = manifest["duration_s"]
    if args.detector_segments:
        path = args.detector_segments.resolve()
        rows = list(read_segments(path, manifest))
        provenance = json.loads(path.with_suffix(".manifest.json").read_text())
        status = {"status": "complete", "input": str(path), "input_sha256": sha256(path),
                  "source": "offline_import", "version": provenance.get("version", "unreported"),
                  "detector_observed": "provided" if "observed_intervals_s" in provenance else "assumed"}
        spans = provenance.get("observed_intervals_s", [[0, duration]])
    else:
        status = run_envision(run, manifest, args, settings)
        spans, rows = [], []
        if status["status"] == "complete":
            try:
                if (not math.isclose(status["fps"], manifest["source_fps"], abs_tol=.002)
                        or status["frames"] != manifest["frames"]):
                    raise ValueError("Envision crop duration or frame rate differs from the source selection")
                rows = list(read_segments(Path(status["segments"]), manifest, require_sidecar=False))
                step = 1 / status["fps"]
                with Path(status["predictions"]).open(newline="") as handle:
                    for row in csv.DictReader(handle):
                        t = float(row["time"])
                        if 0 <= t < duration:
                            spans.append((t, min(duration, t + step)))
                status["source"] = "envision_video"
                status["detector_observed"] = "prediction_timestamps"
            except (KeyError, OSError, ValueError, ZeroDivisionError) as error:
                return {"status": "failed", "detail": str(error)}, [], []
    if any(not (isinstance(span, (list, tuple)) and len(span) == 2
                and all(type(v) in (int, float) for v in span)
                and 0 <= span[0] < span[1] <= duration) for span in spans):
        raise ValueError("Invalid detector observed_intervals_s")
    return status, rows, union(spans)


def finish_run(args, draw_panel):
    run = (args.resume_run or args.output_dir).resolve()
    manifest_path = run / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Codebook manifest not found in {run}")
    with (run / ".codebook.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another process is writing to {run}") from error
        return finish_locked(run, manifest_path, args, draw_panel)


def finish_locked(run, manifest_path, args, draw_panel):
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("version") != 1 or manifest["stage"].get("measurement") != "complete":
        raise ValueError("Run has no completed codebook measurements")
    schema = json.loads((run / "schema.json").read_text())
    settings = Settings(**manifest["codebook"])
    if args.window_seconds is not None:
        manifest["window_seconds"] = args.window_seconds

    configurable = {}
    if args.config and args.resume_run:
        configurable = json.loads(args.config.read_text()).get("codebook", {})
        # A resume can supply transport credentials/settings while preserving the extracted-run rules.
        settings = replace(settings, **{key: value for key, value in configurable.items()
                                       if key.startswith("agent_") or key.startswith("request_")
                                       or key in ("model_context_tokens", "max_output_tokens", "detector_pythonpath")})
    candidate_manifest = run / "agent_inputs" / "manifest.json"
    status = manifest["stage"].get("detector", {})
    fields = {name: manifest[name] for name in PROVENANCE_FIELDS}
    if args.detector_segments or not candidate_manifest.is_file() or (
            status.get("status") != "complete" and (args.agent_mode == "export" or args.envision_python)):
        status, rows, coverage = detector_data(run, manifest, args, settings)
        manifest["stage"]["detector"] = status
        manifest["detector_coverage"] = coverage
        chunks = split_cores(rows, manifest["cut_times_s"], manifest["duration_s"], settings, manifest["source_fps"])
        write_rows(run / "segments.csv", SEGMENT_FIELDS, rows)
        write_json(run / "segments.manifest.json", {**fields, "status": status["status"],
                                                   "version": status.get("version"),
                                                   "observed_intervals_s": coverage})
        export_inputs(run, chunks, manifest, settings)
        binding = digest({**fields, "chunks": chunks, "detector": status.get("version"),
                          "codebook_version": CODEBOOK_VERSION, "prompt_sha256": sha256(PROMPT),
                          "schema": schema})
        write_json(candidate_manifest, {"run_binding": binding, "chunks": chunks,
                                       "codebook_version": CODEBOOK_VERSION, "schema_version": schema["version"]})
        write_json(manifest_path, manifest)
    else:
        saved = json.loads(candidate_manifest.read_text())
        chunks, binding = saved["chunks"], saved["run_binding"]
        expected = digest({**fields, "chunks": chunks, "detector": status.get("version"),
                           "codebook_version": CODEBOOK_VERSION, "prompt_sha256": sha256(PROMPT),
                           "schema": schema})
        if expected != binding:
            raise ValueError("Candidate manifest differs from the source, schema, or body prompt")

    if status["status"] != "complete":
        print(f'Body detector {status["status"]}: {status.get("detail", "no segments available")}', flush=True)
    print(f"Gesture candidates exported: {len(chunks)}", flush=True)
    transport = args.agent_transport or "http"
    if args.agent_mode == "remote":
        manifest["stage"]["agent"] = dict(mode=args.agent_mode, transport=transport, status="running")
        write_json(manifest_path, manifest)
    results = agent_results(run, chunks, binding, schema, settings, args.agent_mode, args.responses_dir, transport)
    statuses = dict(Counter(item["status"] for item in results.values()))
    agent_state = ("detector_pending" if status["status"] != "complete" else
                   "no_candidates" if not results else
                   "complete" if statuses.get("classified") == len(results) else
                   "pending" if args.agent_mode == "export" else "partial")
    manifest["stage"]["agent"] = dict(mode=args.agent_mode, status=agent_state, segments=statuses)
    if args.agent_mode == "remote":
        manifest["stage"]["agent"]["transport"] = transport
    print(f"Body classification {agent_state}: {statuses}", flush=True)
    manifest["stage"]["output"] = "running"
    manifest["codebook_version"] = CODEBOOK_VERSION
    manifest["local_rules_version"] = LOCAL_RULES_VERSION
    manifest["prompt_sha256"] = sha256(PROMPT)
    manifest["response_run_binding"] = binding
    manifest["effective_codebook"] = asdict(settings)
    write_json(manifest_path, manifest)
    local = local_results(run, manifest, settings)
    manifest["coverage"] = write_outputs(run, manifest, settings, chunks, results, local,
                                         manifest["detector_coverage"])
    write_json(manifest_path, manifest)
    output = render_review(run, manifest, draw_panel, args.ffmpeg)
    manifest["outputs"] = dict(review_video=output.name, measurements=["pose_hands.csv", "face_local.csv"],
                               segments="segments.csv", frames="codebook_frames.csv",
                               events="codebook_events.csv", windows="codebook_windows.csv")
    manifest["stage"]["output"] = "complete"
    write_json(manifest_path, manifest)
    write_json(run / "metadata.json", manifest)
    print(f'Saved {manifest["frames"]} frames, {manifest["coverage"]["events"]} events: {output}', flush=True)
    return manifest
