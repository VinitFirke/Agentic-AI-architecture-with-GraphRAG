"""VLM adapter: Qwen3-VL through Ollama and LangChain. The only module that imports LangChain."""

from __future__ import annotations

import base64
import enum
import json
import time
import urllib.request
from dataclasses import asdict, dataclass

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

PROMPT_VERSION = "action.v1"

SYSTEM_PROMPT = """\
You see the hands of a worker at a table, from a camera.
Image 1 was taken when the hand started to move. Image 2 is now.
Name the action between the two images. Use exactly one label:
- pick_up: the hand takes an object and lifts it from the table.
- push: the hand presses or pushes an object; the object stays on the table.
- place: an object is put down at a different position than in image 1.
- rotate: an object is turned; it stays at about the same position.
- none: no object is moved, or you are not sure.
Answer only with JSON."""

# Feature 05: one call with many frames, no MediaPipe.
# "about 3 frames per second" must match RAW_FRAME_STEP in server/config.py (30 fps / 10).
RAW_PROMPT_VERSION = "raw_action.v1"

RAW_SYSTEM_PROMPT = """\
You see frames from a camera that looks at a table. One person, the user, works at the table \
with their hands.
The frames are in time order, about 3 frames per second. Frame 1 is the oldest; the last frame \
is now.
Your task: recognize the action that the user's hands did with an object in these frames. \
Use exactly one label:
- pick_up: the user takes an object and lifts it from the table. At the end, the object is in \
the hand.
- place: the user puts an object from the hand down on the table and lets it go.
- push: the user pushes or slides an object; the object stays on the table.
- rotate: the user turns an object; it stays at about the same position.
- none: no object moves, the action is not finished in the last frames, or you are not sure.
Only report an action that is complete in these frames.
Then give key_frames: up to 10 frame numbers that show the key steps of the action, in time order
(for example: the hand reaches the object, the fingers close on it, the object leaves the table).
If the label is none, give an empty list.
Answer only with JSON."""

MAX_KEY_FRAMES = 10  # upper limit in the JSON schema of ClipResult

# Empty thinking block: the "thinking" qwen3-vl:2b then answers at once.
_EMPTY_THINK = "<think>\n\n</think>\n\n"


class Action(enum.StrEnum):
    pick_up = "pick_up"
    push = "push"
    place = "place"
    rotate = "rotate"
    none = "none"


class ActionResult(BaseModel):
    action: Action


class ClipResult(BaseModel):
    action: Action
    key_frames: list[int] = Field(default_factory=list, max_length=MAX_KEY_FRAMES)


@dataclass
class VlmCall:
    action: str  # one Action value, "unknown" (answer did not parse) or "error"
    parse_ok: bool
    latency_ms: float  # wall time of the call, from send to parsed answer
    ollama_total_ms: float | None = None
    ollama_load_ms: float | None = None
    prompt_eval_ms: float | None = None
    prompt_tokens: int | None = None
    eval_ms: float | None = None
    output_tokens: int | None = None
    raw_text: str = ""
    error: str | None = None
    key_frames: list[int] | None = None  # ClipVLM only: frame numbers 1..N

    def as_dict(self) -> dict:
        return asdict(self)


class ActionVLM:
    def __init__(
        self,
        model: str,
        base_url: str,
        temperature: float,
        keep_alive: str,
        timeout_s: float,
        skip_thinking: bool,
        num_predict: int,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.skip_thinking = skip_thinking
        llm = ChatOllama(
            model=model,
            base_url=base_url,
            temperature=temperature,
            reasoning=False,
            num_predict=num_predict,
            keep_alive=keep_alive,
            client_kwargs={"timeout": timeout_s},
        )
        # json_schema = Ollama "format": the answer must match ActionResult.
        # include_raw keeps the AIMessage with the Ollama time values.
        self._chain = llm.with_structured_output(
            ActionResult, method="json_schema", include_raw=True
        )

    def classify(self, before_jpeg: bytes, now_jpeg: bytes, motion_text: str | None) -> VlmCall:
        messages = self._messages(before_jpeg, now_jpeg, motion_text)
        start = time.perf_counter()
        try:
            result = self._chain.invoke(messages)
        except Exception as err:  # connection error, timeout, Ollama error: never crash
            latency_ms = (time.perf_counter() - start) * 1000
            return VlmCall(
                "error", False, round(latency_ms, 2), error=f"{type(err).__name__}: {err}"
            )
        latency_ms = (time.perf_counter() - start) * 1000

        raw = result["raw"]
        meta = raw.response_metadata if raw is not None else {}
        parsed = result["parsed"]
        return VlmCall(
            action=parsed.action.value if parsed is not None else "unknown",
            parse_ok=parsed is not None,
            latency_ms=round(latency_ms, 2),
            ollama_total_ms=_ns_to_ms(meta.get("total_duration")),
            ollama_load_ms=_ns_to_ms(meta.get("load_duration")),
            prompt_eval_ms=_ns_to_ms(meta.get("prompt_eval_duration")),
            prompt_tokens=meta.get("prompt_eval_count"),
            eval_ms=_ns_to_ms(meta.get("eval_duration")),
            output_tokens=meta.get("eval_count"),
            raw_text=str(raw.content) if raw is not None else "",
            error=str(result["parsing_error"]) if result.get("parsing_error") else None,
        )

    def _messages(
        self, before_jpeg: bytes, now_jpeg: bytes, motion_text: str | None
    ) -> list[BaseMessage]:
        # Fixed text first, then the images, then the variable text (cache-friendly order).
        content: list[dict] = [
            {"type": "text", "text": "Image 1 (when the motion started):"},
            {"type": "image_url", "image_url": _data_url(before_jpeg)},
            {"type": "text", "text": "Image 2 (now):"},
            {"type": "image_url", "image_url": _data_url(now_jpeg)},
        ]
        if motion_text:
            text = f"Hand motion from the skeleton: {motion_text}"
            content.append({"type": "text", "text": text})
        content.append({"type": "text", "text": "Answer with JSON."})
        messages: list[BaseMessage] = [SystemMessage(SYSTEM_PROMPT), HumanMessage(content=content)]
        if self.skip_thinking:
            messages.append(AIMessage(_EMPTY_THINK))
        return messages

    def describe(self) -> dict:
        """Ollama version and model digest, for the log. Empty values if Ollama is down."""
        return _describe(self.base_url, self.model, PROMPT_VERSION)


class ClipVLM:
    """Feature 05: one call with all frames of a window. Returns the action and key frames."""

    def __init__(
        self,
        model: str,
        base_url: str,
        temperature: float,
        keep_alive: str,
        timeout_s: float,
        skip_thinking: bool,
        num_predict: int,
        num_ctx: int,
        max_key_frames: int = MAX_KEY_FRAMES,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.skip_thinking = skip_thinking
        self.max_key_frames = min(max_key_frames, MAX_KEY_FRAMES)
        llm = ChatOllama(
            model=model,
            base_url=base_url,
            temperature=temperature,
            reasoning=False,
            num_predict=num_predict,
            num_ctx=num_ctx,  # large enough for all images: Ollama must not cut the prompt
            keep_alive=keep_alive,
            client_kwargs={"timeout": timeout_s},
        )
        self._chain = llm.with_structured_output(ClipResult, method="json_schema", include_raw=True)

    def classify_clip(self, frames: list[bytes]) -> VlmCall:
        """frames: JPEGs in time order, oldest first. Key frames are numbers 1..len(frames)."""
        messages = self._messages(frames)
        start = time.perf_counter()
        try:
            result = self._chain.invoke(messages)
        except Exception as err:  # connection error, timeout, Ollama error: never crash
            latency_ms = (time.perf_counter() - start) * 1000
            return VlmCall(
                "error",
                False,
                round(latency_ms, 2),
                error=f"{type(err).__name__}: {err}",
                key_frames=[],
            )
        latency_ms = (time.perf_counter() - start) * 1000

        raw = result["raw"]
        meta = raw.response_metadata if raw is not None else {}
        parsed = result["parsed"]
        if parsed is None:
            action, key_frames = "unknown", []
        else:
            action = parsed.action.value
            key_frames = self._clean_key_frames(parsed, len(frames))
        return VlmCall(
            action=action,
            parse_ok=parsed is not None,
            latency_ms=round(latency_ms, 2),
            ollama_total_ms=_ns_to_ms(meta.get("total_duration")),
            ollama_load_ms=_ns_to_ms(meta.get("load_duration")),
            prompt_eval_ms=_ns_to_ms(meta.get("prompt_eval_duration")),
            prompt_tokens=meta.get("prompt_eval_count"),
            eval_ms=_ns_to_ms(meta.get("eval_duration")),
            output_tokens=meta.get("eval_count"),
            raw_text=str(raw.content) if raw is not None else "",
            error=str(result["parsing_error"]) if result.get("parsing_error") else None,
            key_frames=key_frames,
        )

    def _clean_key_frames(self, parsed: ClipResult, num_frames: int) -> list[int]:
        """Only numbers 1..N, no duplicates, sorted, max_key_frames or fewer; none = empty."""
        if parsed.action == Action.none:
            return []
        valid = sorted({k for k in parsed.key_frames if 1 <= k <= num_frames})
        return valid[: self.max_key_frames]

    def _messages(self, frames: list[bytes]) -> list[BaseMessage]:
        content: list[dict] = []
        for number, jpeg in enumerate(frames, start=1):
            content.append({"type": "text", "text": f"Frame {number}:"})
            content.append({"type": "image_url", "image_url": _data_url(jpeg)})
        closing = f"There are {len(frames)} frames. Answer with JSON."
        content.append({"type": "text", "text": closing})
        messages: list[BaseMessage] = [
            SystemMessage(RAW_SYSTEM_PROMPT),
            HumanMessage(content=content),
        ]
        if self.skip_thinking:
            messages.append(AIMessage(_EMPTY_THINK))
        return messages

    def describe(self) -> dict:
        """Ollama version and model digest, for the log. Empty values if Ollama is down."""
        return _describe(self.base_url, self.model, RAW_PROMPT_VERSION)


def _describe(base_url: str, model: str, prompt_version: str) -> dict:
    info: dict = {"model": model, "prompt_version": prompt_version}
    try:
        info["ollama_version"] = _get_json(f"{base_url}/api/version").get("version")
        for entry in _get_json(f"{base_url}/api/tags").get("models", []):
            if entry.get("name") == model:
                info["model_digest"] = entry.get("digest")
                info["model_details"] = entry.get("details")
    except OSError as err:
        info["ollama_error"] = str(err)
    return info


def _data_url(jpeg: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")


def _ns_to_ms(value: int | None) -> float | None:
    return None if value is None else round(value / 1e6, 2)


def _get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=5) as response:
        return json.load(response)
