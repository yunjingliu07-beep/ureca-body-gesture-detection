"""Allowlisted agent transport and validation for body codes."""

from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .codebook_measurements import AGENT_FIELDS
from .codebook_pipeline import write_json
from .codebook_rules import BODY_CODES, CODEBOOK_VERSION
from .native_tracking import sha256


PROMPT = Path(__file__).with_name("body_codebook_v1.txt")
LABELS = (*BODY_CODES, "OTHER", "UNCERTAIN")
SIDES = ("left", "right", "both", "unknown")
EVENT_FIELDS = ("label", "start_s", "end_s_exclusive", "side", "evidence")
OUTPUT_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["segment_id", "events"],
    "properties": {
        "segment_id": {"type": "string"},
        "events": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": list(EVENT_FIELDS),
            "properties": {
                "label": {"type": "string", "enum": list(LABELS)},
                "start_s": {"type": "number"}, "end_s_exclusive": {"type": "number"},
                "side": {"type": "string", "enum": list(SIDES)},
                "evidence": {"type": "string"},
            },
        }},
    },
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def decode(value):
    def unique(items):
        if len(items) != len(dict(items)):
            raise ValueError("Duplicate JSON key")
        return dict(items)

    return json.loads(value, object_pairs_hook=unique)


def validate(response, segment):
    if not isinstance(response, dict) or set(response) != {"segment_id", "events"}:
        raise ValueError("Expected exactly segment_id and events")
    if response["segment_id"] != segment["segment_id"] or not isinstance(response["events"], list):
        raise ValueError("Unexpected segment ID or event list")
    previous = -math.inf
    for item in response["events"]:
        if not isinstance(item, dict) or set(item) != set(EVENT_FIELDS):
            raise ValueError("Unexpected event fields")
        start, end = item["start_s"], item["end_s_exclusive"]
        label, side, evidence = item["label"], item["side"], item["evidence"]
        if (type(start) not in (float, int) or type(end) not in (float, int)
                or not math.isfinite(start) or not math.isfinite(end)
                or not segment["start_s"] <= start < end <= segment["end_s_exclusive"]
                or start < previous):
            raise ValueError("Event timestamps must be ordered, finite and inside the core")
        if label not in LABELS or side not in SIDES:
            raise ValueError("Unexpected label or anatomical side")
        if not isinstance(evidence, str) or not 0 < len(evidence.strip()) <= 1000:
            raise ValueError("Expected a nonempty evidence string of at most 1000 characters")
        previous = start
    return response


def make_payload(path, chunk, schema, settings):
    if path.stat().st_size > settings.max_csv_bytes or sha256(path) != chunk["csv_sha256"]:
        raise ValueError("Agent CSV exceeds the byte limit or differs from the run manifest")
    content = path.read_text()
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != AGENT_FIELDS:
            raise ValueError("Agent CSV columns differ from the outbound allowlist")
        for row in reader:
            if None in row or row["segment_id"] != chunk["segment_id"]:
                raise ValueError("Invalid agent CSV row")
            for key, value in row.items():
                if key == "segment_id" or value == "":
                    continue
                if value is None or not math.isfinite(float(value)):
                    raise ValueError("Agent CSV values must be finite numbers or blank")
    shared_schema = {key: schema[key] for key in ("version", "time", "xy", "depth", "missing",
                                                  "pose_indices", "hand_indices", "quality",
                                                  "aspect_ratio", "source_fps", "pose_quality_threshold")}
    shared_schema["depth"] = shared_schema["depth"].split("Local world arrays")[0].strip()
    shared_schema["xy"] = shared_schema["xy"].split("OpenFace")[0].strip()
    core = {key: chunk[key] for key in ("segment_id", "start_s", "end_s_exclusive")}
    input_message = json.dumps(dict(core=core, coordinate_schema=shared_schema, csv=content))
    payload = {"model": settings.agent_model, "max_completion_tokens": settings.max_output_tokens,
               "messages": [{"role": "system", "content": PROMPT.read_text().strip()},
                            {"role": "user", "content": input_message}],
               "response_format": {"type": "json_schema", "json_schema": {
                   "name": "teacher_body_events_v1", "strict": True, "schema": OUTPUT_SCHEMA}}}
    encoded = json.dumps(payload, ensure_ascii=False).encode()
    # Upper bound for byte-based tokenizers, with headroom for framing.
    if len(encoded) + settings.max_output_tokens + 512 > settings.model_context_tokens:
        raise ValueError("Agent input exceeds configured model context budget")
    return encoded


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class AgentFailure(Exception):
    def __init__(self, status, detail):
        super().__init__(detail)
        self.status = status


class ChatCompletions:
    """OpenAI-compatible JSON transport. A mock server can bind to loopback."""

    def __init__(self, settings):
        self.settings = settings
        self.endpoint = settings.agent_endpoint
        parsed = urlsplit(self.endpoint)
        local = parsed.hostname in ("localhost", "127.0.0.1", "::1")
        if (not parsed.hostname or parsed.username or parsed.password or
                not (parsed.scheme == "https" or parsed.scheme == "http" and local)
                or not settings.agent_model.strip()):
            raise ValueError("Set codebook.agent_endpoint to a full HTTPS chat-completions URL and set agent_model")
        token = os.environ.get(settings.agent_key_env)
        if not token and not local:
            raise ValueError(f"Set the agent's key in {settings.agent_key_env}")
        self.headers = {"Content-Type": "application/json"}
        if token:
            self.headers["Authorization"] = f"Bearer {token}"
        self.opener = build_opener(NoRedirect)

    def request(self, payload):
        request = Request(self.endpoint, data=payload, headers=self.headers)
        for attempt in range(self.settings.request_attempts):
            try:
                with self.opener.open(request, timeout=self.settings.request_timeout_s) as response:
                    raw = response.read(2 * 1024 * 1024 + 1)
                if len(raw) > 2 * 1024 * 1024:
                    raise AgentFailure("malformed_output", "Response exceeds size limit")
                break
            except HTTPError as error:
                failure = AgentFailure("remote_error", f"HTTP {error.code}")
                if error.code not in (408, 429, 500, 502, 503, 504):
                    raise failure from error
                if error.code == 408:
                    failure = AgentFailure("timeout", "HTTP 408")
            except (TimeoutError, socket.timeout) as error:
                failure = AgentFailure("timeout", type(error).__name__)
            except URLError as error:
                status = "timeout" if isinstance(error.reason, TimeoutError) else "remote_error"
                failure = AgentFailure(status, type(error.reason).__name__)
            if attempt + 1 == self.settings.request_attempts:
                raise failure
            time.sleep(min(4, 2 ** attempt))
        try:
            message = decode(raw)["choices"][0]["message"]
            if not message.get("content"):
                raise AgentFailure("missing_reply", "No structured message in the response")
            return decode(message["content"])
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
            raise AgentFailure("malformed_output", "Invalid chat-completions response") from error


class ChatGPTCodex:
    """Use the local Codex CLI's ChatGPT login and a structured, ephemeral turn."""

    def __init__(self, settings):
        self.settings = settings
        self.executable = shutil.which("codex")
        if self.executable is None:
            raise ValueError("ChatGPT transport requires the Codex CLI on PATH")
        # Reuse the CLI's saved sign-in without inheriting API keys or endpoint overrides.
        self.environment = {name: os.environ[name] for name in (
            "PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR", "CODEX_HOME",
            "XDG_CONFIG_HOME", "XDG_DATA_HOME", "SYSTEMROOT", "APPDATA", "LOCALAPPDATA", "USERPROFILE",
        ) if name in os.environ}
        try:
            auth = subprocess.run([self.executable, "login", "status"], env=self.environment,
                                  capture_output=True, text=True, timeout=15, check=False)
            version = subprocess.run([self.executable, "--version"], env=self.environment,
                                     capture_output=True, text=True, timeout=15, check=False)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise ValueError("Unable to check the local Codex CLI sign-in") from error
        if auth.returncode or "Logged in using ChatGPT" not in auth.stdout + auth.stderr:
            raise ValueError("Run codex login and sign in with ChatGPT to use this transport")
        if version.returncode:
            raise ValueError("Unable to identify the local Codex CLI version")
        self.version = version.stdout.strip()
        self.rate_limited = Event()

    def request(self, payload):
        if self.rate_limited.is_set():
            raise AgentFailure("rate_limited", "ChatGPT usage limit reached; resume when access resets")
        request = decode(payload)
        instructions, data = (message["content"] for message in request["messages"])
        supplied = decode(data)
        coordinates = supplied.pop("csv")
        prompt = ("Classify only the supplied numeric observations. Answer directly in the required JSON schema. "
                  "Do not call tools or inspect files. Use timestamps from the supplied data and use the exact "
                  "core endpoint if an event persists through the end of a core.\n\n"
                  f"{instructions}\n\n{json.dumps(supplied, ensure_ascii=False)}\n\nCoordinate CSV:\n{coordinates}")
        with TemporaryDirectory(prefix="ureca-chatgpt-") as directory:
            work = Path(directory)
            schema = work / "schema.json"
            response = work / "reply.json"
            schema.write_text(json.dumps(OUTPUT_SCHEMA))
            command = [self.executable, "-a", "never", "exec", "--sandbox", "read-only", "--ephemeral",
                       "--skip-git-repo-check", "--ignore-user-config", "--color", "never",
                       "-c", 'model_provider="ureca_chatgpt"',
                       "-c", 'model_providers.ureca_chatgpt={name="OpenAI",requires_openai_auth=true,supports_websockets=false}',
                       "-c", 'web_search="disabled"', "-c", "mcp_servers={}", "-c", "project_doc_max_bytes=0",
                       "--disable", "shell_tool", "--disable", "shell_snapshot", "--disable", "apps",
                       "--disable", "plugins", "--disable", "multi_agent", "--disable", "multi_agent_v2",
                       "--output-schema", str(schema), "-o", str(response)]
            if self.settings.agent_model:
                command.extend(("--model", self.settings.agent_model))
            for attempt in range(self.settings.request_attempts):
                response.unlink(missing_ok=True)
                try:
                    result = subprocess.run([*command, "-"], cwd=work, env=self.environment, input=prompt,
                                            capture_output=True, text=True, errors="replace",
                                            timeout=self.settings.request_timeout_s, check=False)
                    if not result.returncode:
                        break
                    diagnostic = (result.stdout + result.stderr).lower()
                    if any(token in diagnostic for token in ("usage_limit_reached", "hit your usage limit")):
                        self.rate_limited.set()
                        raise AgentFailure("rate_limited", "ChatGPT usage limit reached; resume when access resets")
                    if any(token in diagnostic for token in ("401 unauthorized", "failed to refresh", "not logged in")):
                        raise AgentFailure("configuration_error", "Codex could not authenticate with ChatGPT")
                    if any(token in diagnostic for token in ("rate limit exceeded", "429 too many requests")):
                        failure = AgentFailure("rate_limited", "ChatGPT temporarily rate-limited the request")
                    elif any(token in diagnostic for token in ("connection reset", "stream disconnected",
                                                                "503 service unavailable", "502 bad gateway")):
                        failure = AgentFailure("remote_error", "Codex could not complete the connection to ChatGPT")
                    else:
                        raise AgentFailure("remote_error", f"Codex CLI exited with status {result.returncode}")
                except subprocess.TimeoutExpired:
                    failure = AgentFailure("timeout", "Codex CLI timed out")
                except OSError as error:
                    raise AgentFailure("remote_error", f"Unable to launch Codex CLI: {type(error).__name__}") from error
                if attempt + 1 == self.settings.request_attempts:
                    if failure.status == "rate_limited":
                        self.rate_limited.set()
                    raise failure
                delay = (4 if failure.status == "rate_limited" else 1) * (2 ** min(attempt, 2))
                time.sleep(delay)
            if not response.is_file() or response.stat().st_size == 0:
                raise AgentFailure("missing_reply", "Codex returned no structured final response")
            if response.stat().st_size > 2 * 1024 * 1024:
                raise AgentFailure("malformed_output", "Response exceeds size limit")
            return decode(response.read_text())


def agent_results(run, chunks, binding, schema, settings, mode, responses_dir, transport="http"):
    cache_dir = run / "agent_cache"
    validated = run / "validated_responses"
    cache_dir.mkdir(exist_ok=True)
    validated.mkdir(exist_ok=True)
    import_error = None
    client = None
    use_chatgpt = transport == "chatgpt" and mode == "remote"
    if mode == "remote" and chunks:
        try:
            client = ChatGPTCodex(settings) if use_chatgpt else ChatCompletions(settings)
        except ValueError as error:
            import_error = str(error)
    if mode == "import" and chunks:
        try:
            supplied = decode((responses_dir / "manifest.json").read_text())
            if not isinstance(supplied, dict) or supplied.get("run_binding") != binding:
                raise ValueError("Response manifest does not match this run and its candidate inputs")
        except (OSError, ValueError) as error:
            import_error = str(error)
    def classify(chunk):
        segment_id = chunk["segment_id"]
        path = run / "agent_inputs" / f"{segment_id}.csv"
        validated_path = validated / f"{segment_id}.json"
        status, detail, response = chunk["status"], "", None
        try:
            if validated_path.exists():
                validated_path.unlink()
            if status != "ready":
                pass
            elif mode == "export":
                status = "pending"
            elif import_error:
                status = "configuration_error"
                detail = import_error
            else:
                incoming = responses_dir / f"{segment_id}.json" if mode == "import" else None
                if incoming and not incoming.is_file():
                    raise AgentFailure("missing_reply", "Response file is missing")
                payload = make_payload(path, chunk, schema, settings)
                identity = dict(segment=chunk, binding=binding, model=settings.agent_model,
                                endpoint=settings.agent_endpoint, prompt=sha256(PROMPT), schema=schema,
                                mode=mode, codebook=CODEBOOK_VERSION,
                                imported=sha256(incoming) if incoming else None)
                if use_chatgpt:
                    identity.update(transport="chatgpt-codex-v1", cli_version=client.version)
                fingerprint = digest(identity)
                cached = cache_dir / f"{fingerprint}.json"
                if cached.is_file():
                    reply = decode(cached.read_text())
                elif incoming:
                    if incoming.stat().st_size > 2 * 1024 * 1024:
                        raise AgentFailure("malformed_output", "Response file exceeds size limit")
                    reply = decode(incoming.read_text())
                else:
                    reply = client.request(payload)
                response = validate(reply, chunk)
                if not cached.exists():
                    write_json(cached, response)
                write_json(validated_path, response)
                status = "classified"
        except AgentFailure as error:
            status, detail = error.status, str(error)
        except (ValueError, OSError, OverflowError) as error:
            status, detail = "malformed_output", str(error)
        return segment_id, dict(status=status, detail=detail, response=response)

    results = {}

    def save(outcomes):
        states = {}
        for segment_id, item in outcomes:
            results[segment_id] = item
            states[segment_id] = {key: value for key, value in item.items() if key != "response"}
            write_json(run / "agent_status.json", states)
            if use_chatgpt:
                print(f'ChatGPT review {len(results)}/{len(chunks)} | {segment_id} {item["status"]}', flush=True)
        if not results:
            write_json(run / "agent_status.json", {})

    if use_chatgpt and client is not None and settings.agent_workers > 1:
        with ThreadPoolExecutor(max_workers=settings.agent_workers) as pool:
            save(pool.map(classify, chunks))
    else:
        save(map(classify, chunks))
    return results
