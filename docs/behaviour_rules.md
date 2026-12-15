# Research codebook and recognition rules

The codebook pipeline turns a recorded lecture into timed observations of one
selected teacher. Version 1.0 contains B01–B11, H01–H04, and F01–F03. These are
visible movements and expressions. The codebook leaves teaching intent,
emotion, pointing targets, and learning outcomes unspecified. For the separate
default CLI workflow, see [legacy review rules](legacy_review.md).

## Source, crop, and time

Use `--teacher-roi X0 Y0 X1 Y1` for a fixed crop containing the teacher.
The bounds are normalized to the source image, and the run records the
resulting pixel offset and size. MediaPipe processes the original frame
rate, including 29.97 fps material. OpenFace processes a local 25 fps copy
that preserves playback speed. HMAD uses that copy's native 40 ms step.
The codebook joins modalities in elapsed source-video seconds, preserving
each measuring system's frame index. A repeated face observation in adjacent
source frames still represents one native sample.

All event and window times are half-open intervals `[start, end)`. A requested
prefix can end inside the last encoded source frame. Its research summary
still ends at the requested time. Camera cuts, tracking loss, and excessive
gaps reset affected motion histories. Head and face rules run over the entire
selected duration even when Envision proposes no body candidates.

## Body gestures (B01–B11)

### Local measurements and candidates

[Body extraction](../classroom_behaviour/body_gestures.py) measures 33 pose
landmarks at the source frame rate, including image coordinates, visibility,
presence, and available world coordinates. The
[hand tracker](../classroom_behaviour/hand_tracking.py) measures up to two
hands with 21 landmarks per hand. The pipeline matches each detection to a
teacher pose wrist using crop-aware distance, handedness confidence, and
recent wrist locations. Ambiguous matches stay unassigned in the local
measurements and are excluded from anatomical hand fields in the agent input.

EnvisionHGDetector runs a separate local pass on the same teacher crop. It
uses its own Holistic features and bundled LightGBM model to find gesture
candidates. The tested 3.0.8 model distinguishes Gesture and NoGesture. Older
or alternate imported outputs can include Move when `codebook.include_move`
is enabled. The normalized detector intervals go to `segments.csv` and the
frame-level predictions stay in `detector/envision_output/`.

Overlapping candidates are combined, cut at camera changes, and divided into
bounded chunks. By default each chunk keeps up to 0.25 seconds of context
on either side, clipped to the selected video and camera cuts. The requested
sampling rate defaults to 10 Hz and aligns to a source-frame stride. The byte
budget and the configured chunk duration bound each core. The full-rate
measurements remain in `pose_hands.csv`.

### Agent input and event decisions

Each file in `agent_inputs/` contains an opaque chunk ID, source frame and time,
a core/context flag, quality masks, pose anchors at the ears, shoulders,
elbows, wrists and hips, and detailed coordinates for each reliably associated
hand. Image `x` increases to the right and `y` downward in the unmirrored crop.
The schema supplies the aspect ratio for geometric comparisons. Image depth
and world coordinates have different origins by model and by hand. The agent
input uses image coordinates and retains missing fields as blanks. Anatomical
left and right are independent of the screen direction.

In `export` mode the coordinate files stay local. In `remote` mode the selected
transport sends the allowlisted CSV, coordinate schema, core bounds, and
[versioned classification prompt](../classroom_behaviour/body_codebook_v1.txt).
In `import` mode the pipeline reads replies from disk and checks their run
fingerprint. A usable reply has the correct chunk ID, allowed code and side,
evidence, and finite ordered times inside the core. Only the core contributes
events. Adjacent reports of the same code and side can join across chunks of
the same candidate.

| Code | Movement | Distinguishing evidence |
| --- | --- | --- |
| B01 | Pointing | A distinct directional indication, including a point towards an ear or mouth |
| B02 | Tracing | A finger or hand follows a continuous path or outline |
| B03 | Beat gesture | Short pulses or a sharp downward chop. A continuous series counts once. |
| B04 | Representational gesture | A recognizable mimed action or coordinated display of size, position, or spatial relationships |
| B05 | Sweeping gesture | A broad continuous pass of the extended hand and forearm relative to the torso |
| B06 | Finger raising | Selected upright digits or a changing counting sequence |
| B07 | Open-palm or raised-hand gesture | Upward or outward palm presentation, or an open hand above shoulder level |
| B08 | Beckoning | A distinct inward pull or finger curl |
| B09 | Thumbs-up | Thumb points upwards while the four fingers curl, outside a counting sequence |
| B10 | Ear cupping | A curved hand beside or behind an ear |
| B11 | Clapping | Both hands converge rapidly with credible contact. The series counts once. |

`OTHER` records observable movement outside the codebook. `UNCERTAIN` records
ambiguous or insufficient evidence. Both stay in the audit table and are
excluded from positive counts. Pending requests, failures, and tracking gaps
leave body coverage unknown where appropriate. The visible Envision candidate
shows the detector's proposed interval; the body label appears when supported
by a validated classification.

### Detector import

To use an external detector export without rerunning extraction, resume with
`--detector-segments FILE.csv` and `--agent-mode export`. The CSV accepts
`start_time,end_time,label` or `start_s,end_s_exclusive,detector_label`. Its
`FILE.manifest.json` sidecar needs `status` set to `complete`, with the exact
`source_sha256`, `roi_px`, `source_start_s`, and `duration_s` from the saved run.
Optionally include `observed_intervals_s` as half-open pairs. Without them the
import assumes the detector covered the selection, subject to the pipeline's
local quality checks. A header-only import with matching provenance represents
a completed detector run with zero candidates.

## Head movements (H01–H04)

[Native tracking](../classroom_behaviour/native_tracking.py) runs OpenFace
`FeatureExtraction` on the selected teacher crop. Usable head observations
require a successful OpenFace fit, confidence above the configured threshold
(0.8 by default), and finite pitch, yaw, and roll. The
[codebook rules](../classroom_behaviour/codebook_rules.py) apply a short median
filter and reset episodes when their observations are interrupted.

| Code | Movement | Local rule |
| --- | --- | --- |
| H01 | Nodding | A downward pitch excursion returns toward its starting angle, with pitch dominating yaw and roll. Nearby cycles form one episode and keep separate cycle-onset times. |
| H02 | Head shaking | At least three rapid alternating yaw legs with observable reversals. A single turn and return is insufficient. |
| H03 | Head tilting | Sustained roll away from neutral, with separate entry and exit thresholds. The default neutral is calibrated at the start of a usable block. Reliable shoulder slope can compensate for torso lean. |
| H04 | Classroom scanning | A slower, wide yaw sweep between head-orientation dwells across the reference heading. Ambiguous wide movements stay unknown and the rule leaves gaze targets unspecified. |

## Facial expressions (F01–F03)

The [HMAD R bridge](../classroom_behaviour/hmad_bridge.R) processes the OpenFace
sequence and exports native smile and brow states. The pipeline masks those
states using valid OpenFace fits and the evidence needed by each rule. Missing
or unreliable HMAD states stay unknown. Brief valid states are filtered by the
configurable minimum duration. Short observed gaps can be merged. Head and
face labels can occur simultaneously.

| Code | Expression | Local rule |
| --- | --- | --- |
| F01 | Smiling | The quality-masked HMAD smile state is positive. The native intensity category is retained in the local face export. |
| F02 | Eyebrow raising | The quality-masked HMAD brow-raising state is positive. |
| F03 | Frowning | The quality-masked HMAD brow-lowering state is positive. The pipeline uses brow lowering as a movement proxy and records supporting OpenFace AU04 activation where available. |

`face_local.csv` keeps the 25 fps native index and time, source-frame mapping,
crop-relative coordinates for up to 68 facial landmarks, OpenFace pose and
activation-unit values, HMAD states, and tracking quality.

## Merge, coverage, and review

- `codebook_frames.csv` uses `1` for active, `0` for known inactive, and a blank
  for unknown. It also records detector coverage, candidate membership, and
  whether the agent reviewed the candidate.
- `codebook_events.csv` records onset, exclusive end, active seconds, source,
  evidence, and review flags. `agent_event_audit.csv` preserves individual
  agent events before the final counting rules are applied.
- `codebook_windows.csv` has one row per code per window, including the last
  shorter window. The 600-second default is configurable. An episode counts
  in its onset window, while its active duration is split at the boundary.
  Observed and unknown seconds sum to the window duration. A zero-observation
  code has a blank event count, and frequency uses the observed duration.
- Detector coverage and agent-reviewed time are separate. With the default
  `detector_negative` setting, valid detector-negative time can be included
  as observed inactivity. Hand-shape codes require hand evidence where
  applicable, and clapping requires both hands. Treat body rates as estimates
  conditional on the candidate detector and the quality of the coordinates.

## Manual audit

1. Sample intervals within candidates and outside them. Include occlusion,
   camera cuts, long chunks, and reporting-window boundaries.
2. Review the source recording locally. Annotate visible movements, sides,
   start and end times, and whether the evidence is clear. Record body
   gestures outside candidate intervals as detector misses.
3. Compare those annotations with the codebook events and their saved
   coordinate evidence. Tabulate missed detections, label disagreements,
   and unknown time separately. Record the model, codebook version,
   thresholds, and source ranges audited.
