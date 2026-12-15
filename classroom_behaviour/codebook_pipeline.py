"""Orchestrated stages for new and resumed codebook runs."""

import csv
from dataclasses import asdict
import json
import math

import cv2
import numpy as np

from .body_gestures import BodyGestureExtractor
from .codebook_measurements import HandAssociation, POSE_FIELDS, SCHEMA, write_face, write_pose
from .facial_expressions import FacialExpressionExtractor
from .native_tracking import sha256
from .teaching_aids import GroundingDinoDetector, TeachingAidTracker


def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def measure_run(args, stack, cap, fps, count, size, roi, cuts, models, body_rules, tracking, scene,
                native, face_assets, render_mask, draw_scene):
    import mediapipe as mp

    run = args.output_dir.resolve()
    width, height = size
    x0, y0, x1, y1 = roi
    roi_width, roi_height = x1 - x0, y1 - y0
    duration = min(count / fps, args.seconds) if args.seconds is not None else count / fps
    settings = json.loads(args.config.read_text()).get("codebook", {}) if args.config else {}
    manifest = dict(version=1, source=str(args.input.resolve()),
                    source_sha256=native["source_sha256"] if native else sha256(args.input),
                    source_start_s=0.0, duration_s=duration, source_fps=fps, frames=count, roi_px=list(roi),
                    source_size=[width, height], cut_times_s=cuts, native=native,
                    hands_enabled=not args.no_hands, face_enabled=not args.no_face,
                    view=args.view, model_sha256={name: sha256(path) for name, path in models.items()},
                    mediapipe_version=mp.__version__, pose_quality_threshold=body_rules.visibility,
                    body_rules=asdict(body_rules), tracking=asdict(tracking), codebook=settings,
                    stage={"measurement": "running"}, window_seconds=args.window_seconds or 600.0)
    write_json(run / "manifest.json", manifest)
    write_json(run / "schema.json", {**SCHEMA, "roi_px": roi, "aspect_ratio": roi_width / roi_height,
                                    "source_fps": fps, "pose_quality_threshold": body_rules.visibility})

    if native is None:
        write_face(run / "face_local.csv", None, None, manifest)
    else:
        native_dir = run / "native"
        raw = native_dir / ("openface.csv" if args.openface_csv else "processed/analysis.csv")
        write_face(run / "face_local.csv", raw, face_assets["timeline"], manifest)
    body = stack.enter_context(BodyGestureExtractor(args.pose_model, roi_width, roi_height, body_rules, scene,
                                                   None if args.no_hands else args.hand_model))
    face = None if face_assets is None else stack.enter_context(
        FacialExpressionExtractor(face_assets["timeline"], face_assets["cycles"]))
    association = HandAssociation(roi_width, roi_height, body_rules)
    tools = None
    if args.teaching_aids == "on":
        detector = stack.enter_context(GroundingDinoDetector(
            args.objects_model, args.objects_revision, args.objects_device, tracking.objects,
            str(args.pose_model.parent / "hf-cache")))
        tools = TeachingAidTracker(detector, tracking.objects, body_rules.visibility)
    manifest["teaching_aids"] = args.teaching_aids

    with (run / "pose_hands.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(POSE_FIELDS)
        video = cv2.VideoWriter(str(run / "review_base.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not video.isOpened():
            raise RuntimeError("Cannot create review base video")
        cut_indices = {round(t * fps) for t in cuts}
        last_ms = -1
        try:
            for index in range(count):
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f"Source decoding failed at frame {index}")
                t = index / fps
                crop = frame[y0:y1, x0:x1]
                ms = max(last_ms + 1, round(t * 1000))
                last_ms = ms
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                detected, mask, pose, world = body.measure(image, ms)
                cut = index in cut_indices
                matched = association.match(pose, body.hand_observations, t, cut)
                write_pose(writer, index, t, cut, roi, detected, pose, world, body, matched)
                output = frame.copy() if args.view == "overlay" else np.zeros_like(frame)
                rendered_crop = output[y0:y1, x0:x1]
                rendered_crop[:] = render_mask(crop, mask, args.view, args.mask_opacity, args.mask_threshold)
                if args.show_scene:
                    draw_scene(rendered_crop, scene)
                if tools is not None:
                    if cut:
                        tools.reset()
                    else:
                        tools.process(crop, t, pose, body.hand_observations)
                        tools.draw(rendered_crop)
                # Display only hands associated with the teacher and use the resolved anatomical side.
                body.draw(rendered_crop, matched)
                if face is not None:
                    _, info, _ = face.process(t, (index + 1) / fps)
                    if info.get("face_valid") and not cut:
                        face.draw(rendered_crop)
                video.write(output)
                if (index + 1) % max(1, round(fps * 10)) == 0:
                    print(f"Measured {index + 1}/{count} frames", flush=True)
        finally:
            video.release()
    manifest["stage"]["measurement"] = "complete"
    write_json(run / "manifest.json", manifest)


def finish_run(args, draw_panel):
    from .codebook_run import finish_run as finish
    return finish(args, draw_panel)
