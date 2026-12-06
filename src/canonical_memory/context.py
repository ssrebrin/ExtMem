"""Use a common prompt and whole-evidence token budgeting."""
from collections.abc import Callable
from time import perf_counter

from experiment import build_prompt

from .llm import positive_token_count


def pack_context(
    text: str,
    candidates: list[dict],
    budget: int,
    count_tokens: Callable[[list[dict[str, str]]], int],
) -> tuple[list[dict], dict]:
    context = [{"id": item["id"], "text": item["text"]} for item in candidates]
    started = perf_counter()
    calls = 0
    while True:
        count = positive_token_count(count_tokens(build_prompt(text, context)))
        calls += 1
        if count <= budget:
            return context, {
                "input_tokens_probe": count,
                "token_count_calls": calls,
                "context_preparation_ms": (perf_counter() - started) * 1000,
            }
        if not context:
            raise ValueError("The instructions and question alone exceed the input budget.")
        context.pop()
