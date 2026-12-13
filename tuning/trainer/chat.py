"""Train text as generate serves it: the shared part of sft.py and dpo.py."""

from trl.data_utils import apply_chat_template


def as_text(
    processor, prompt: list[dict], report: str, kwargs: dict
) -> tuple[str, str]:
    """The served prompt and the completion after it: the prompt exactly as generate's
    vLLM renders it (the generation prompt, which with thinking off ends with the empty
    thinking block), the completion as the rest of the template's rendering of the
    whole turn (the report and the turn's end). TRL's own split (the common prefix of
    the generation prompt and the whole turn) loses Gemma 4's empty thought block,
    which its template drops from a rendered reply. ``kwargs``: the sampler's
    chat_template_kwargs."""
    served = processor.apply_chat_template(
        prompt, add_generation_prompt=True, tokenize=False, **kwargs
    )
    turn = apply_chat_template(
        {
            "prompt": prompt,
            "completion": [{"role": "assistant", "content": report}],
            "chat_template_kwargs": kwargs,
        },
        processor,
    )
    if not served.startswith(turn["prompt"]):
        raise SystemExit("the generation prompt doesn't extend the turn's prompt")
    return served, turn["completion"]
