"""VLM adapter: Qwen3.5-9B on vLLM through LangChain ChatOpenAI. The only module that imports
LangChain. The prompt text is in server/prompts.py.

One call = one video: the sampled JPEGs as a vLLM JPEG sequence (data:video/jpeg;base64,f1,f2,...)
with the sampling fps in media_io_kwargs, so Qwen knows the time of each frame.
"""

from __future__ import annotations

import base64
import json
import math
import time
import urllib.request
from dataclasses import asdict, dataclass
from typing import Literal

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from assembly_assistant.server.prompts import PROMPT_VERSION, SYSTEM_PROMPT, USER_TEXT

Action = Literal["pick_up", "place", "push", "rotate", "none"]
ACTION_LABELS: tuple[str, ...] = ("pick_up", "place", "push", "rotate", "none")
ObjectKind = Literal["cube", "cylinder", "rectangular_block", "unknown"]


class VideoResult(BaseModel):
    # action first: its value is the first value token of the answer (the confidence token)
    action: Action
    object: ObjectKind


@dataclass
class VlmCall:
    action: str  # an Action label, "unknown" (answer did not parse) or "error"
    object: str  # an ObjectKind label
    confidence: float | None  # probability of the first token of the action value
    parse_ok: bool
    latency_ms: float  # wall time of the call, from send to parsed answer
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    raw_text: str = ""
    error: str | None = None
    # Probability of each label at the action token, from the top logprobs (feature 07)
    label_probs: dict[str, float] | None = None

    def as_dict(self) -> dict:
        return asdict(self)


class VideoVLM:
    def __init__(
        self,
        model: str,
        base_url: str,
        temperature: float,
        timeout_s: float,
        max_tokens: int,
        top_logprobs: int,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._llm_kwargs = {
            "model": model,
            "base_url": self.base_url,
            "api_key": "EMPTY",
            "temperature": temperature,
            "max_tokens": max_tokens,
            "logprobs": True,
            "top_logprobs": top_logprobs,
            "timeout": timeout_s,
            "max_retries": 0,
        }
        self._chains: dict[float, Runnable] = {}  # one chain per sampling fps

    def _chain(self, fps: float) -> Runnable:
        if fps not in self._chains:
            llm = ChatOpenAI(
                **self._llm_kwargs,
                extra_body={"media_io_kwargs": {"video": {"fps": fps}}},
            )
            # json_schema = vLLM structured output: the answer must match VideoResult.
            # include_raw keeps the AIMessage with token counts and logprobs.
            self._chains[fps] = llm.with_structured_output(
                VideoResult, method="json_schema", include_raw=True
            )
        return self._chains[fps]

    def classify_clip(self, frames: list[bytes], fps: float) -> VlmCall:
        """frames: JPEGs in time order, oldest first, taken at `fps` frames per second."""
        messages = _messages(frames)
        start = time.perf_counter()
        try:
            result = self._chain(fps).invoke(messages)
        except Exception as err:  # connection error, timeout, vLLM error: never crash
            latency_ms = (time.perf_counter() - start) * 1000
            return VlmCall(
                "error",
                "unknown",
                None,
                False,
                round(latency_ms, 2),
                error=f"{type(err).__name__}: {err}",
            )
        latency_ms = (time.perf_counter() - start) * 1000

        raw = result["raw"]
        parsed = result["parsed"]
        raw_text = str(raw.content) if raw is not None else ""
        usage = (raw.usage_metadata or {}) if raw is not None else {}
        logprobs = (raw.response_metadata.get("logprobs") or {}) if raw is not None else {}
        confidence, label_probs = action_probs(raw_text, logprobs.get("content") or [])
        return VlmCall(
            action=parsed.action if parsed is not None else "unknown",
            object=parsed.object if parsed is not None else "unknown",
            confidence=confidence,
            parse_ok=parsed is not None,
            latency_ms=round(latency_ms, 2),
            prompt_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            raw_text=raw_text,
            error=str(result["parsing_error"]) if result.get("parsing_error") else None,
            label_probs=label_probs,
        )

    def describe(self) -> dict:
        """vLLM version and model info, for the log. An error text if vLLM is down."""
        info: dict = {"model": self.model, "prompt_version": PROMPT_VERSION}
        try:
            root = self.base_url.removesuffix("/v1")
            info["vllm_version"] = _get_json(f"{root}/version").get("version")
            for entry in _get_json(f"{self.base_url}/models").get("data", []):
                if entry.get("id") == self.model:
                    info["max_model_len"] = entry.get("max_model_len")
        except OSError as err:
            info["vllm_error"] = str(err)
        return info


def _messages(frames: list[bytes]) -> list[BaseMessage]:
    # Fixed text first, then the video, then the question (cache-friendly order).
    content: list[dict] = [
        {"type": "video_url", "video_url": {"url": video_data_url(frames)}},
        {"type": "text", "text": USER_TEXT},
    ]
    return [SystemMessage(SYSTEM_PROMPT), HumanMessage(content=content)]


def video_data_url(frames: list[bytes]) -> str:
    """vLLM JPEG sequence: one base64 part per frame, joined with commas."""
    parts = ",".join(base64.b64encode(jpeg).decode("ascii") for jpeg in frames)
    return "data:video/jpeg;base64," + parts


def action_probs(raw_text: str, tokens: list[dict]) -> tuple[float | None, dict[str, float] | None]:
    """Confidence and label probabilities at the token in which the action value starts.

    confidence = exp(logprob) of that token. label_probs: each top-logprob alternative of that
    token that starts exactly one label (e.g. "pick" -> pick_up). (None, None) if not found.
    """
    key = raw_text.find('"action"')
    if key < 0:
        return None, None
    colon = raw_text.find(":", key)
    quote = raw_text.find('"', colon + 1) if colon >= 0 else -1
    if quote < 0:
        return None, None
    value_start = quote + 1  # first character of the label

    position = 0
    for token in tokens:
        text = token.get("token", "")
        if position + len(text) > value_start:
            offset = value_start - position  # label characters start here in this token
            probs: dict[str, float] = {}
            for alt in token.get("top_logprobs") or []:
                prefix = alt.get("token", "")[offset:]
                labels = [label for label in ACTION_LABELS if prefix and label.startswith(prefix)]
                if len(labels) == 1:
                    probs[labels[0]] = probs.get(labels[0], 0.0) + math.exp(alt["logprob"])
            probs = {label: round(p, 4) for label, p in probs.items()}
            return round(math.exp(token["logprob"]), 4), probs or None
        position += len(text)
    return None, None


def _get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=5) as response:
        return json.load(response)
