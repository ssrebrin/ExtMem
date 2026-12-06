"""Chat model contract, model profiles and Ollama adapter."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from .data import digest
from .inventory import request_json


@dataclass(frozen=True)
class Generation:
    content: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str
    runtime_load_ms: float | None = None


class LLMAdapter(Protocol):
    def identify(self) -> dict: ...
    def count_tokens(self, messages: list[dict[str, str]]) -> int: ...
    def generate(self, messages: list[dict[str, str]]) -> Generation: ...


class OllamaAdapter:
    def __init__(self, settings: dict) -> None:
        self.settings = settings
        self.url = settings["url"].rstrip("/")
        self.timeout = settings["timeout_seconds"]
        self.model = settings["model"]

    def identify(self) -> dict:
        tags = request_json(self.url + "/api/tags", timeout=self.timeout)["models"]
        model = next((item for item in tags if item.get("name") == self.model), None)
        if model is None or model.get("digest") != self.settings["expected_digest"]:
            actual = model.get("digest") if model else None
            raise ValueError(f"Digest for {self.model!r} differs from the configured digest (actual: {actual}).")
        version = request_json(self.url + "/api/version", timeout=self.timeout)["version"]
        show = request_json(self.url + "/api/show", {"model": self.model}, self.timeout)
        return {
            "runtime": "ollama",
            "runtime_version": version,
            "model": self.model,
            "digest": model["digest"],
            "template_sha256": digest(show.get("template")),
            "details": show.get("details"),
        }

    def chat(self, messages: list[dict[str, str]], *, probe: bool = False) -> dict:
        options = {key: self.settings[key] for key in ("temperature", "seed", "num_ctx", "num_predict")}
        if probe:
            options["num_predict"] = 1
        return request_json(self.url + "/api/chat", {
            "model": self.model,
            "messages": messages,
            "format": "json",
            "stream": False,
            "options": options,
        }, self.timeout)

    def count_tokens(self, messages: list[dict[str, str]]) -> int:
        return positive_token_count(self.chat(messages, probe=True).get("prompt_eval_count"))

    def generate(self, messages: list[dict[str, str]]) -> Generation:
        response = self.chat(messages)
        content = response["message"]["content"]
        completion_tokens = response.get("eval_count")
        finish_reason = response.get("done_reason")
        if not isinstance(content, str) or type(completion_tokens) is not int or not isinstance(finish_reason, str):
            raise ValueError("The chat response has no content, token count or finish reason.")
        load_ns = response.get("load_duration")
        return Generation(content, positive_token_count(response.get("prompt_eval_count")), completion_tokens,
                          finish_reason, load_ns / 1_000_000 if type(load_ns) is int else None)


def positive_token_count(value: object) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError("The model did not return a positive input token count.")
    return value


LLMFactory = Callable[[dict], LLMAdapter]
_LLM_FACTORIES: dict[str, LLMFactory] = {}


def register_llm_adapter(name: str, factory: LLMFactory) -> None:
    _LLM_FACTORIES[name] = factory


def model_settings(protocol: dict, experiment: dict) -> dict | None:
    profile = experiment.get("llm_model")
    if profile is None:
        return None
    registered = experiment.get("models", {})
    if not isinstance(profile, str) or not isinstance(registered, dict):
        raise ValueError("Choose an LLM profile by name and register profiles in the 'models' object.")
    profiles = {"protocol": {}, **registered}
    if profile not in profiles:
        raise ValueError(f"Unknown LLM profile {profile!r}. Available: {', '.join(profiles)}.")
    overrides = profiles[profile]
    if not isinstance(overrides, dict):
        raise ValueError(f"LLM profile {profile!r} must contain model settings.")
    settings = {**protocol["llm"], **overrides}
    if "model" in overrides and overrides["model"] != protocol["llm"]["model"] and "expected_digest" not in overrides:
        raise ValueError(f"LLM profile {profile!r} must pin the digest for its model.")
    return settings


def create_llm(settings: dict) -> LLMAdapter:
    runtime = settings["runtime"]
    if runtime not in _LLM_FACTORIES:
        raise ValueError(f"Unknown LLM adapter {runtime!r}. Available: {', '.join(_LLM_FACTORIES)}.")
    return _LLM_FACTORIES[runtime](settings)


register_llm_adapter("ollama", OllamaAdapter)
