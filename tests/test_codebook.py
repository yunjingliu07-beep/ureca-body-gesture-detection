import csv
from dataclasses import asdict, replace
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from classroom_behaviour.codebook_agent import ChatCompletions, ChatGPTCodex, PROMPT, agent_results, make_payload, validate
from classroom_behaviour.codebook_measurements import (AGENT_FIELDS, POSE_FIELDS, SCHEMA, HandAssociation,
                                                       agent_row, write_face)
from classroom_behaviour.codebook_outputs import Timeline, collect_body, window_rows
from classroom_behaviour.codebook_pipeline import write_json
from classroom_behaviour.codebook_rules import CODES, Settings, event, head_block, local_results
from classroom_behaviour.codebook_segments import export_inputs, read_segments, split_cores
from classroom_behaviour.body_gestures import BodyRules
from classroom_behaviour.config import HeadRules, TrackingRules
from classroom_behaviour.native_tracking import sha256


def chunk():
    return dict(segment_id="s000001", group_id="g000001", start_s=0, end_s_exclusive=1,
                context_start_s=0, context_end_s=1, status="ready")


def reply(label="B09", a=.1, b=.6, segment="s000001"):
    return {"segment_id": segment, "events": [
        dict(label=label, start_s=a, end_s_exclusive=b, side="right",
             evidence="Thumb up and four fingers curled")]}


class HandTests(unittest.TestCase):
    def test_swapped_missing_ambiguous_and_aspect_ratio(self):
        pose = np.full((33, 5), np.nan)
        for index, x in ((11, .2), (12, .7), (15, .25), (16, .65)):
            pose[index] = (x, .6, 0, 1, 1)
        hands = np.asarray([np.tile([.65, .6, 0], (21, 1)), np.tile([.25, .6, 0], (21, 1))])
        observations = dict(hands=hands, hand_detected=[True, True], handedness=["Right", "Left"],
                            handedness_scores=[.99, .99])
        association = HandAssociation(800, 400, BodyRules())
        self.assertEqual(association.match(pose, observations, 0), {"left": 1, "right": 0})
        for name in observations:
            observations[name] = observations[name][::-1]
        self.assertEqual(association.match(pose, observations, .04), {"left": 0, "right": 1})
        observations["hand_detected"] = [False, True]
        self.assertEqual(association.match(pose, observations, .08), {"right": 1})
        pose[15, :2] = pose[16, :2]
        observations["handedness_scores"] = [.2, .2]
        self.assertEqual(association.match(pose, observations, .12, cut=True), {})
        self.assertEqual(association.match(pose, observations, .16), {})

    def test_agent_allowlist_filters_ambiguous_hands_and_invalid_anchors(self):
        local = dict.fromkeys(POSE_FIELDS, "")
        local.update(frame_index="2", timestamp_s=".1", pose_detected="1", roi_x="80",
                     roi_y="55", left_hand_valid="0", right_hand_valid="1",
                     pose_7_x="0", pose_7_y=".1", pose_7_presence="1", pose_7_visibility="1",
                     pose_8_x=".5", pose_8_presence=".1", pose_8_visibility="1",
                     hand_slot0_anatomical_side="unknown", hand_slot0_0_x=".1",
                     hand_slot1_anatomical_side="right", hand_slot1_0_x="0")
        sent = agent_row(local, "s000001", True, .5)
        self.assertEqual(sent["left_ear_x"], "0")
        self.assertEqual(sent["right_ear_x"], "")
        self.assertEqual(sent["right_hand_0_x"], "0")
        self.assertNotIn("left_hand_0_x", sent)
        self.assertFalse(set(sent) - set(AGENT_FIELDS))
        self.assertNotIn("roi_x", sent)


class SegmentTests(unittest.TestCase):
    def test_inclusion_overlap_cut_chunks_and_offline_provenance(self):
        settings = Settings()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "segments.csv"
            path.write_text("start_time,end_time,label\n0,5,Gesture\n4,8,Gesture\n8,9,Move\n")
            manifest = dict(source_sha256="abc", roi_px=[80, 20, 800, 600], source_start_s=0, duration_s=10)
            path.with_suffix(".manifest.json").write_text(json.dumps({**manifest, "status": "complete"}))
            rows = list(read_segments(path, manifest))
            chunks = split_cores(rows, [3.003], 10, settings, 30000 / 1001)
            self.assertEqual(rows[-1]["status"], "excluded_label")
            self.assertTrue(all(not c["start_s"] < 3.003 < c["end_s_exclusive"] for c in chunks))
            self.assertAlmostEqual(sum(c["end_s_exclusive"] - c["start_s"] for c in chunks), 8)
            for first, second in zip(chunks, chunks[1:]):
                self.assertLessEqual(first["end_s_exclusive"], second["start_s"])
            with self.assertRaisesRegex(ValueError, "roi_px"):
                list(read_segments(path, {**manifest, "roi_px": [0, 0, 800, 600]}))
            path.write_text("start_time,end_time,label\n")
            self.assertEqual(list(read_segments(path, manifest)), [])

    def test_envision_terminal_source_frame_is_clipped_to_requested_duration(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "envision.csv"
            fps = 30000 / 1001
            path.write_text(f"start_time,end_time,label\n1.2,{60/fps},Gesture\n")
            manifest = dict(duration_s=2, frames=60, source_fps=fps)
            rows = list(read_segments(path, manifest, require_sidecar=False))
            self.assertEqual(rows[0]["end_s_exclusive"], 2)
            path.write_text("start_time,end_time,label\n1.2,2.04,Gesture\n")
            with self.assertRaises(ValueError):
                list(read_segments(path, manifest, require_sidecar=False))

    def test_short_core_and_empty_core_keep_explicit_status(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            fps = 30000 / 1001
            rows = [dict(frame_index=i, timestamp_s=f"{i/fps:.9f}", cut=0, pose_detected=1,
                         left_hand_valid=0, right_hand_valid=0, pose_11_x=0, pose_15_x=.2,
                         pose_11_presence=1, pose_11_visibility=1, pose_15_presence=1,
                         pose_15_visibility=1) for i in range(5)]
            with (run / "pose_hands.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=POSE_FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            first = {**chunk(), "start_s": .03, "end_s_exclusive": .04}
            second = {**chunk(), "segment_id": "s000002", "start_s": .05, "end_s_exclusive": .06}
            export_inputs(run, [first, second], dict(source_fps=fps, pose_quality_threshold=.5), Settings())
            self.assertEqual(first["status"], "ready")
            self.assertEqual(second["status"], "insufficient_evidence")
            with (run / "agent_inputs" / "s000001.csv").open(newline="") as handle:
                core = [row for row in csv.DictReader(handle) if row["core"] == "1"]
            self.assertEqual([row["frame_index"] for row in core], ["1"])


class AgentTests(unittest.TestCase):
    def test_chatgpt_uses_signed_in_cli_and_only_passes_coordinate_prompt(self):
        instructions = PROMPT.read_text().strip()
        metadata = {"core": {"segment_id": "s000001"}}
        coordinates = "segment_id,frame_index\ns000001,0\n"
        payload = {"messages": [{"content": instructions},
                                {"content": json.dumps({**metadata, "csv": coordinates})}]}
        requests = []

        def run(command, **kwargs):
            if command[1:] == ["login", "status"]:
                return subprocess.CompletedProcess(command, 0, "", "Logged in using ChatGPT")
            if command[1:] == ["--version"]:
                return subprocess.CompletedProcess(command, 0, "codex-cli 0.169.0", "")
            self.assertEqual(command[-1], "-")
            self.assertIn("--ephemeral", command)
            self.assertIn("read-only", command)
            self.assertNotIn("OPENAI_API_KEY", kwargs["env"])
            self.assertNotIn("CODEX_API_KEY", kwargs["env"])
            self.assertEqual(kwargs["input"],
                             f"{instructions}\n\n{json.dumps(metadata)}\n\nCoordinate CSV:\n{coordinates}")
            self.assertNotIn("classroom_behaviour", kwargs["input"])
            requests.append(command)
            if len(requests) == 1:
                return subprocess.CompletedProcess(command, 1, "", "429 Too Many Requests")
            write_json(Path(command[command.index("-o") + 1]), reply())
            return subprocess.CompletedProcess(command, 0, "", "")

        with patch("classroom_behaviour.codebook_agent.shutil.which", return_value="/test/codex"), patch(
                "classroom_behaviour.codebook_agent.subprocess.run", side_effect=run), patch.dict(
                    "os.environ", {"OPENAI_API_KEY": "placeholder", "CODEX_API_KEY": "placeholder"}), patch(
                        "classroom_behaviour.codebook_agent.time.sleep") as delay:
            client = ChatGPTCodex(Settings())
            self.assertEqual(client.request(json.dumps(payload).encode()), reply())
            delay.assert_called_once_with(4)

    def test_schema_and_versioned_gesture_distinctions(self):
        validate(reply(), chunk())
        for item in (reply("B12"), reply(a=-1), reply(a=float("nan")), reply(b=float("inf")),
                     reply(a=.6, b=.6), reply(segment="mismatched"), reply(b=1.01)):
            with self.subTest(item=item), self.assertRaises(ValueError):
                validate(item, chunk())
        prompt = PROMPT.read_text()
        self.assertIn("fully open hand within a count in B06", prompt)
        self.assertIn("An isolated thumbs-up is B09", prompt)
        self.assertIn("finger pointing to an ear is B01", prompt)
        self.assertIn("Image-plane overlap alone is insufficient", prompt)

    def test_mock_remote_import_repeats_and_rejects_malformed_output(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            inputs = run / "agent_inputs"
            responses = run / "responses"
            inputs.mkdir()
            responses.mkdir()
            candidate = chunk()
            path = inputs / "s000001.csv"
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=AGENT_FIELDS)
                writer.writeheader()
                writer.writerow(dict(segment_id="s000001", timestamp_s=0, core=1, frame_index=0,
                                     pose_detected=1, left_hand_valid=0, right_hand_valid=1, right_hand_0_x=.25))
            candidate["csv_sha256"] = sha256(path)
            schema = {**SCHEMA, "aspect_ratio": 2, "source_fps": 29.97, "pose_quality_threshold": .5}
            settings = replace(Settings(), agent_endpoint="http://127.0.0.1:8080/v1/chat/completions",
                               agent_model="mock")
            payload = make_payload(path, candidate, schema, settings)
            system_message, user_message = json.loads(payload)["messages"]
            self.assertEqual(system_message, {"role": "system", "content": PROMPT.read_text().strip()})
            outbound = json.loads(user_message["content"])
            self.assertNotIn("source_sha256", outbound)
            self.assertNotIn("roi_x", outbound["csv"])
            self.assertIn("right_hand_0_x", outbound["csv"])
            envelope = json.dumps({"choices": [{"message": {"content": json.dumps(reply())}}]}).encode()
            with patch.object(ChatCompletions, "__init__", return_value=None), patch.object(
                ChatCompletions, "request", return_value=reply()
            ) as remote:
                result = agent_results(run, [candidate], "abc", schema, settings, "remote", None)
                self.assertEqual(result["s000001"]["status"], "classified")
                remote.assert_called_once_with(payload)
                agent_results(run, [candidate], "abc", schema, settings, "remote", None)
                remote.assert_called_once()
            transport = ChatCompletions(settings)
            with patch.object(transport.opener, "open", return_value=io.BytesIO(envelope)) as server:
                self.assertEqual(transport.request(payload), reply())
                self.assertEqual(server.call_args.args[0].data, payload)
            write_json(responses / "manifest.json", {"run_binding": "abc"})
            write_json(responses / "s000001.json", reply())
            first = agent_results(run, [candidate], "abc", schema, settings, "import", responses)
            second = agent_results(run, [candidate], "abc", schema, settings, "import", responses)
            self.assertEqual(first, second)
            (responses / "s000001.json").write_text("{bad json")
            malformed = agent_results(run, [candidate], "abc", schema, settings, "import", responses)
            self.assertEqual(malformed["s000001"]["status"], "malformed_output")
            self.assertFalse((run / "validated_responses" / "s000001.json").exists())

    def test_chunk_continuation_counts_once(self):
        a, b = chunk(), {**chunk(), "segment_id": "s000002", "start_s": 1, "end_s_exclusive": 2}
        results = {a["segment_id"]: {"response": reply(a=.5, b=1)},
                   b["segment_id"]: {"response": reply(a=1, b=1.5, segment=b["segment_id"])}}
        events, cores, reviewed, _, audit = collect_body([a, b], results)
        self.assertEqual([(e["start_s"], e["end_s_exclusive"]) for e in events], [(.5, 1.5)])
        self.assertEqual(cores, [(0, 2)])
        self.assertEqual(reviewed, cores)
        self.assertEqual(len(audit), 2)


class LocalTests(unittest.TestCase):
    @staticmethod
    def block(pitch, yaw, roll=None):
        return [dict(t=i / 25, pitch=p, yaw=y, roll=r, torso=0)
                for i, (p, y, r) in enumerate(zip(pitch, yaw, roll or [0] * len(pitch)))]

    def test_downward_nod_shake_scan_and_tilt(self):
        settings = replace(Settings(), smoothing_frames=1, neutral_roll_deg=0)
        p = [0, -3, -6, -9, -12, -12, -11, -9, -7, -5, -3, 0]
        events, _, _ = head_block(self.block(p, [0] * len(p)), 5, settings, HeadRules())
        self.assertEqual([e["label"] for e in events], ["H01"])
        events, _, _ = head_block(self.block([-v for v in p], [0] * len(p)), 5, settings, HeadRules())
        self.assertFalse(events)
        fast = np.interp(np.arange(40), [0, 8, 16, 24, 32, 39], [0, 18, -18, 18, -18, 0]).tolist()
        events, _, _ = head_block(self.block([0] * len(fast), fast), 5, settings, HeadRules())
        self.assertEqual([e["label"] for e in events], ["H02"])
        slow = ([0] * 18 + np.linspace(0, -24, 6).tolist() + [-24] * 15
                + np.linspace(-24, 25, 30).tolist() + [25] * 12)
        events, _, _ = head_block(self.block([0] * len(slow), slow), 5, settings, HeadRules())
        self.assertEqual([e["label"] for e in events], ["H04"])

    def test_native_rate_roi_missing_cut_and_face_outside_candidates(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            from classroom_behaviour.codebook_measurements import FACE_FIELDS
            with (run / "face_local.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=FACE_FIELDS)
                writer.writeheader()
                for i in range(30):
                    writer.writerow(dict(native_index=i, head_valid=1, pitch_up_deg=0, yaw_image_deg=0,
                                         roll_deg=18, cut=int(i == 15), smiling=1, brow_raising=1,
                                         brow_lowering="" if i == 16 else 0))
            (run / "pose_hands.csv").write_text("frame_index\n")
            manifest = dict(duration_s=1.2, source_fps=30000 / 1001, pose_quality_threshold=.5,
                            tracking=asdict(TrackingRules()), cut_times_s=[15 / 25])
            events, seen, _ = local_results(run, manifest, replace(Settings(), neutral_roll_deg=0))
            self.assertEqual([e["label"] for e in events].count("H03"), 2)
            self.assertEqual([e["label"] for e in events].count("F02"), 2)
            self.assertEqual([e["label"] for e in events].count("F01"), 2)
            self.assertEqual(len(seen["F03"]), 28)
            raw, timeline = run / "raw.csv", run / "timeline.jsonl"
            raw.write_text("timestamp,x_0,y_0,AU04_r\n0,80,60,1\n.04,0,0,0\n")
            timeline.write_text("".join(json.dumps({"info": {}, "states": {}, "scores": {"AU04_r": 1}}) + "\n"
                                        for _ in range(2)))
            write_face(run / "face_local.csv", raw, timeline,
                       {**manifest, "duration_s": .10, "roi_px": [100, 50, 900, 650]})
            with (run / "face_local.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row["source_index_at_native_time"] for row in rows], ["0", "1", "2"])
            self.assertEqual(rows[0]["face_0_x"], "0.1")
            self.assertEqual(rows[1]["face_0_x"], "0.0")
            self.assertEqual(rows[2]["face_0_x"], "")

    def test_window_boundary_conserves_time_and_unknown_counts_are_blank(self):
        empty = Timeline([])
        observed = {code: empty for code in CODES}
        active = observed.copy()
        observed["B05"] = Timeline([(598, 605)])
        active["B05"] = Timeline([(599, 602)])
        rows = list(window_rows(605, 600, observed, active, [event("B05", 599, 602, "sweep")],
                                empty, empty, empty, empty))
        selected = [row for row in rows if row["code"] == "B05"]
        self.assertEqual([row["event_count"] for row in selected], [1, 0])
        self.assertEqual([row["active_s"] for row in selected], [1, 2])
        self.assertEqual([row["observed_s"] + row["unknown_s"] for row in selected], [600, 5])
        self.assertTrue(all(row["event_count"] == "" for row in rows if row["code"] != "B05"))


if __name__ == "__main__":
    unittest.main()
