"""Shared deterministic GEC generation utilities with anti-repetition guardrails."""

from __future__ import annotations

import time
from dataclasses import asdict
from typing import Any, Sequence

from src.config import DecodingConfig, ProjectConfig
from src.data_utils import GECExample, build_chat_messages
from src.parser import sanitize_generation_output


def compute_bounded_max_new_tokens(
    source_token_lengths: Sequence[int],
    decoding: DecodingConfig,
) -> int:
    """Compute a tight `max_new_tokens` cap proportional to batch input lengths."""
    max_src = max(source_token_lengths) if source_token_lengths else 0
    scaled = int(max_src * decoding.length_multiplier) + decoding.length_buffer
    bounded = max(decoding.min_new_tokens_cap, scaled)
    return min(decoding.max_new_tokens, bounded)


def build_generation_kwargs(
    decoding: DecodingConfig,
    max_new_tokens: int,
    pad_token_id: int | None = None,
    eos_token_id: int | None = None,
) -> dict[str, Any]:
    """Build deterministic HuggingFace `generate()` kwargs.

    Repetition penalties are disabled by default (`1.0` / `0`) so GEC copying
    from the source sentence is never distorted; bounded `max_new_tokens` and
    post-generation `sanitize_generation_output` handle any runaway loops.
    """
    kwargs: dict[str, Any] = {
        "do_sample": decoding.do_sample,
        "max_new_tokens": max_new_tokens,
        "repetition_penalty": decoding.repetition_penalty,
        "no_repeat_ngram_size": decoding.no_repeat_ngram_size,
    }
    if pad_token_id is not None:
        kwargs["pad_token_id"] = pad_token_id
    if eos_token_id is not None:
        kwargs["eos_token_id"] = eos_token_id
    if decoding.do_sample:
        kwargs["temperature"] = decoding.temperature
        kwargs["top_p"] = decoding.top_p
    return kwargs


def generate_gec_predictions(
    model: Any,
    tokenizer: Any,
    examples: Sequence[GECExample],
    config: ProjectConfig,
    batch_size: int = 16,
    show_progress: bool = True,
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Run length-bucketed greedy decoding with anti-repetition and length guardrails.

    Returns:
        `(raw_outputs, sanitized_outputs, generation_stats)` aligned to `examples` order.
    """
    import torch

    if not examples:
        return [], [], {
            "runtime_seconds": 0.0,
            "num_examples": 0,
            "repetition_capped_count": 0,
            "length_capped_count": 0,
            "max_batch_new_tokens": 0,
            "decoding": asdict(config.decoding),
        }

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    prompts: list[str] = [
        tokenizer.apply_chat_template(
            build_chat_messages(ex.source, target=None),
            tokenize=False,
            add_generation_prompt=True,
        )
        for ex in examples
    ]

    # Length-bucket indices for faster batched generation and tight per-batch token caps
    indexed_lengths = [
        (idx, len(ex.source.split())) for idx, ex in enumerate(examples)
    ]
    indexed_lengths.sort(key=lambda pair: pair[1])
    sorted_indices = [idx for idx, _ in indexed_lengths]

    raw_outputs = [""] * len(examples)
    max_batch_new_tokens = 0

    batches = [
        sorted_indices[i : i + batch_size]
        for i in range(0, len(sorted_indices), batch_size)
    ]
    iterator: Any = batches
    if show_progress:
        try:
            from tqdm.auto import tqdm

            iterator = tqdm(batches, desc="Greedy decoding")
        except ImportError:
            pass

    model.eval()
    start_t = time.perf_counter()
    for batch_idx_list in iterator:
        batch_prompts = [prompts[idx] for idx in batch_idx_list]
        max_prompt_budget = max(128, config.max_seq_length - config.decoding.max_new_tokens)
        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_prompt_budget,
        ).to(model.device)

        src_tok_lengths = [
            max(1, int(len(examples[idx].source.split()) * 2.2))
            for idx in batch_idx_list
        ]
        batch_max_new = compute_bounded_max_new_tokens(
            src_tok_lengths, config.decoding
        )
        max_batch_new_tokens = max(max_batch_new_tokens, batch_max_new)

        gen_kwargs = build_generation_kwargs(
            decoding=config.decoding,
            max_new_tokens=batch_max_new,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

        with torch.inference_mode():
            generated = model.generate(**inputs, **gen_kwargs)

        prompt_len = inputs["input_ids"].shape[1]
        for orig_idx, row in zip(batch_idx_list, generated):
            gen_tokens = row[prompt_len:]
            raw_outputs[orig_idx] = tokenizer.decode(
                gen_tokens, skip_special_tokens=True
            )

    elapsed = time.perf_counter() - start_t

    sanitized_outputs: list[str] = []
    rep_capped_count = 0
    len_capped_count = 0
    for ex, raw in zip(examples, raw_outputs):
        clean, flags = sanitize_generation_output(
            raw,
            source_text=ex.source,
            norm_config=config.normalization,
            cap_repetitions=True,
        )
        sanitized_outputs.append(clean)
        if flags["repetition_capped"]:
            rep_capped_count += 1
        if flags["length_capped"]:
            len_capped_count += 1

    stats: dict[str, Any] = {
        "runtime_seconds": elapsed,
        "num_examples": len(examples),
        "repetition_capped_count": rep_capped_count,
        "length_capped_count": len_capped_count,
        "max_batch_new_tokens": max_batch_new_tokens,
        "decoding": asdict(config.decoding),
    }
    return raw_outputs, sanitized_outputs, stats
