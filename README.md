# URECA classroom behaviour recognition

This offline pipeline analyses one selected teacher in a recorded lecture. Use
`--pipeline codebook` for the research workflow. It reports **11 body gestures,
4 head movements, and 3 facial expressions** and produces a masked review video
with timestamped evidence. The separate legacy review remains the CLI default.

## How the research pipeline works

| Stage | What runs | What it produces |
| --- | --- | --- |
| Select the teacher | Use a fixed crop and the requested prefix or full recording. The pipeline checks for camera cuts. | Source duration, crop, frame rate, and cut times in the run manifest |
| Measure body and hands | MediaPipe Pose and Hands run at the source frame rate. The pose model supplies the teacher silhouette. Hand detections are matched to the teacher's pose wrists using distance, handedness, and recent observations. | `pose_hands.csv` and the base review video |
| Find and recognise body gestures | EnvisionHGDetector scans the cropped video locally and proposes gesture intervals. The pipeline slices the saved landmarks into candidate chunks. A configured ChatGPT or HTTP classifier can label those chunks. | `segments.csv`, `agent_inputs/`, validated replies, and B01–B11 events |
| Recognise head movements | OpenFace extracts head pitch, yaw, and roll on a 25 fps analysis copy. Local trajectory rules classify nodding, shaking, tilting, and scanning across the full selection. | H01–H04 events and head-cycle counts |
| Recognise facial expressions | HMAD uses native OpenFace measurements to infer smile and brow states. Local quality gates and duration rules turn usable states into episodes. | F01–F03 events for smiling, eyebrow raising, and frowning as a brow-lowering proxy |
| Merge and report | The pipeline aligns observations and events in source-video seconds. It overlays labels on the video and aggregates evidence by window. | `codebook_frames.csv`, `codebook_events.csv`, `codebook_windows.csv`, and the review MP4 |

All head and face processing runs locally, including during periods with no
body candidates. Body classification sends only allowlisted teacher pose and
hand coordinates, timings, quality flags, and the codebook when you select a
remote transport. Video, audio, and detailed facial measurements stay local.

See [recognition rules and outputs](docs/behaviour_rules.md) for the complete
code list, evidence requirements, coordinate conventions, and audit procedure.

## Run the codebook pipeline

From the repository root, activate the project environment. The commands use
`data/videos/calculus_lecture.webm`, the lecture *Lines, Angle of Inclination,
and the Distance Formula*. Use a new output directory for each extraction.

```sh
conda activate ureca
python -m classroom_behaviour --check-dependencies
python -m classroom_behaviour --pipeline codebook --seconds 120 \
  --view mask --agent-mode export --output-dir outputs/runs/calculus_codebook_demo
```

Use `--input "/path/to/lecture.mp4"` to change the source, `--full-video` to
analyse the full recording, or `--teacher-roi X0 Y0 X1 Y1` to isolate the
teacher. Crop bounds are normalized to the source image. The default crop is
the full frame. Keep a single teacher in the crop throughout the selection.
Teacher selection and identity across camera changes are handled manually.

`--view mask` draws the teacher's silhouette and landmarks on black.
`--view overlay` retains the original image with a translucent mask, and
`--view skeleton` draws landmarks on black. The review video is silent.
On the masked video, the amber EnvisionHGDetector line shows candidate
intervals and the separate classification line shows whether they were
reviewed.

### Classify the saved body coordinates

`export` runs local extraction, detection, and head and face recognition, then
writes the coordinate chunks for body review. To use a ChatGPT account already
signed in to the local Codex CLI, resume that run:

```sh
codex login status
python -m classroom_behaviour --pipeline codebook \
  --resume-run outputs/runs/calculus_codebook_demo \
  --agent-mode remote --agent-transport chatgpt
```

If needed, run `codex login` first. This transport uses credentials from your
signed-in account. Set `codebook.agent_model` in a local config to pin
a supported model for reproducibility. Repeat the same command to reuse
validated replies after an interruption. If requests are temporarily
rate-limited, set `codebook.agent_workers` to `1` for the resume. Use
`--config configs/classroom.local.json` with a local config.

For an OpenAI-compatible HTTP endpoint, set `codebook.agent_endpoint` to the
full chat-completions URL, set `codebook.agent_model`, and place the key in
`URECA_AGENT_API_KEY` or the variable named by `codebook.agent_key_env`. Run
`--agent-mode remote --agent-transport http --config configs/classroom.local.json`.

For offline classification, copy `agent_inputs/manifest.json` to
`responses/manifest.json` and save one JSON reply per candidate chunk, named
for its ID. Each event must use source-video seconds inside that chunk's
core interval. The event list can be empty.

```json
{"segment_id":"s000007","events":[{"label":"B09","start_s":12.4,"end_s_exclusive":13.1,"side":"right","evidence":"Right thumb held upwards with four fingers curled."}]}
```

```sh
python -m classroom_behaviour --pipeline codebook \
  --resume-run outputs/runs/calculus_codebook_demo \
  --agent-mode import --responses-dir outputs/runs/calculus_codebook_demo/responses
```

Remote and import runs regenerate the tables and review video from saved
measurements. The detector stays local in both cases. See
[the body input schema](docs/behaviour_rules.md#body-gestures-b01b11)
for the coordinate fields and how to interpret a pending candidate.

### Read the results

| File in the run directory | Use |
| --- | --- |
| `pose_hands.csv`, `face_local.csv`, `schema.json` | Inspect local body, hand, and native face measurements and quality flags |
| `segments.csv`, `detector/envision_output/teacher_predictions.csv` | Find the local detector's intervals and inspect frame-level predictions |
| `agent_inputs/`, `agent_status.json`, `validated_responses/` | Inspect submitted coordinates, review progress, and usable replies |
| `agent_event_audit.csv`, `codebook_events.csv` | Read coordinate evidence, audit flags, and positive episodes |
| `codebook_frames.csv`, `codebook_windows.csv` | See per-frame status and frequency, duration, and coverage by window |
| `*_codebook_mask.mp4`, `manifest.json`, `metadata.json` | Review the silhouette and labels and check how the run was produced |

The codebook uses **10-minute windows** by default. Use `--window-seconds` to
change the interval. An episode is counted in the window containing its onset.
Duration is split across windows. Missing tracking and candidates awaiting
classification contribute unknown time. A code with zero observed time has a
blank count.

In this workspace, `outputs/runs/calculus_codebook_120s/` contains the reviewed
two-minute calculus video and the evidence tables. Generated
videos, measurements, and model bundles are excluded from Git.

## Install or restore dependencies

The project was tested with Python 3.12 on macOS Apple Silicon. Install FFmpeg,
then install the Python packages and the MediaPipe bundles listed in
[the model inventory](models/README.md).

```sh
conda create -n ureca python=3.12
conda activate ureca
python -m pip install -r requirements.txt
python -m scripts.build_native
python -m scripts.setup_models --download-hmad
python -m classroom_behaviour --check-dependencies
```

The native build helper uses conda and Xcode Command Line Tools to build
the pinned dlib/OpenFace sources and install project-local R with `matrixcalc`.
On other platforms, provide a working OpenFace `FeatureExtraction`, R, and the
pinned HMAD checkout with `--openface-bin`, `--rscript`, and `--hmad-dir`.
The defaults use `external/OpenFace/build/bin/FeatureExtraction`,
`.runtime/r/bin/Rscript`, and `external/HMAD` when available. MediaPipe may
require local graphics access on macOS even for CPU inference.

### Install the local body detector

EnvisionHGDetector 3.0.8 runs in a separate Python environment with its bundled
LightGBM model. The local worker uses its video interface and Holistic features
to generate candidates. The setup helper defers unused CNN imports on macOS.
If the project-local R environment provides OpenMP, the helper reuses it.
Otherwise install OpenMP for LightGBM, for example with `brew install libomp`.

```sh
python -m venv .runtime/envision
.runtime/envision/bin/python -m pip install -r requirements/envision-macos.txt
.runtime/envision/bin/python -m pip install --no-deps envisionhgdetector==3.0.8
.runtime/envision/bin/python -m scripts.setup_envision
```

The CLI automatically looks for `.runtime/envision/bin/python`. Supply
`--envision-python` to use a different installation. If Envision is unavailable,
the pipeline still produces local measurements and head and face results. You
can resume detection later or pass `--detector-segments FILE.csv` with a matching
provenance sidecar. See [detector import](docs/behaviour_rules.md#detector-import).

### Reuse native face measurements

Pass `--openface-csv /prior/native/processed/analysis.csv` to reuse a zero-start
25 fps OpenFace export. Add `--hmad-results /prior/native/hmad_results` to reuse
the canonical HMAD tables and their manifest. Combined imports check the source
and OpenFace CSV hashes, crop, analysis rate, and coverage. A matching longer
native analysis can supply measurements for a shorter source prefix.

## Legacy review

`--pipeline legacy`, also selected when `--pipeline` is omitted, retains the
earlier rule-based body labels and native head, face, blink, and gaze outputs.
Its default reporting window is 30 seconds. See [legacy review rules and
outputs](docs/legacy_review.md) for camera movement, scene zones, teaching-aid
holding, and window regeneration.

Teaching-aid detection is optional in both modes. Install
`requirements/objects.txt` and run `python -m scripts.setup_models --download-object-model`
before enabling `--teaching-aids on`. To diagnose tracking, `--no-face` disables
native head and face analysis, and `--no-hands` disables the MediaPipe Hands
tracker. Rules lacking their required observations remain unknown.

## Repository map

| Path | Purpose |
| --- | --- |
| `classroom_behaviour/` | CLI, measurement extractors, codebook detection and classification, native face bridge, and reporting |
| `scripts/`, `requirements/` | Active native build, model setup, Envision compatibility, and optional dependencies |
| `configs/`, `models/` | Example configuration, model inventory, and local model files |
| `data/videos/` | Source recordings kept locally |
| `outputs/runs/`, `outputs/validation/`, `outputs/archive/` | Current runs, verification runs, and historical artifacts |
| `external/`, `.runtime/` | Local upstream source checkouts and runtimes |
| `docs/`, `docs/history/` | Current recognition and attribution documentation, and prior repository migration records |
| `tests/` | Tracking, rules, transport, timing, and CLI regression tests |

Third-party versions and license links are in [third-party sources](docs/third_party.md).
Adjust the settings in [classroom.example.json](configs/classroom.example.json)
for the camera and recording. Detector thresholds and classification rules should
be checked against annotated classroom footage before using the reported counts
as research measurements.

```sh
python -m unittest discover -s tests -v
python -m classroom_behaviour --help
```
