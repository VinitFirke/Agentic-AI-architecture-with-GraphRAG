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
from pydantic import BaseModel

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
        info: dict = {"model": self.model, "prompt_version": PROMPT_VERSION}
        try:
            info["ollama_version"] = _get_json(f"{self.base_url}/api/version").get("version")
            for entry in _get_json(f"{self.base_url}/api/tags").get("models", []):
                if entry.get("name") == self.model:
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
