"""Dataset loading, ID stripping, zero-leakage checks, prompts, and SFT masking."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from src.config import EXPECTED_SPLIT_COUNTS, PathConfig

_TAB_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_CORPUS_DOC_ID_RE = re.compile(
    r"^(?:[A-Za-z]{1,8}_\d+(?:_\d+)*(?:\.[A-Za-z0-9]+)?|[A-Za-z0-9_-]+\.(?:ar|txt|xml|sgm))$",
    re.IGNORECASE,
)
_SPACE_ID_RE = re.compile(
    r"^(?:\d+(?:[._-]\d+)*|(?:DOC|ID|SENT|QALB)[A-Za-z0-9._-]*|[A-Za-z]{1,8}_\d+(?:_\d+)*(?:\.[A-Za-z0-9]+)?|[A-Za-z0-9_-]+\.(?:ar|txt|xml|sgm))$",
    re.IGNORECASE,
)

SYSTEM_INSTRUCTION = (
    "You are an expert Arabic Grammatical Error Correction (GEC) assistant. "
    "Correct all spelling, grammatical, morphological, and punctuation errors in the "
    "following Modern Standard Arabic sentence while preserving the original meaning. "
    "Output ONLY the corrected Arabic sentence as plain text with no explanations, "
    "no markdown formatting, no quotes, and no extra lines.\n"
    "أنت مساعد متخصص في التصحيح اللغوي والنحوي للغة العربية. "
    "صحح جميع الأخطاء الإملائية والنحوية وعلامات الترقيم في الجملة التالية مع الحفاظ على المعنى الأصلي، "
    "واكتب الجملة المصححة فقط دون أي شرح أو تنسيق أو علامات تنصيص أو أسطر إضافية."
)

USER_PROMPT_TEMPLATE = (
    "صحح الأخطاء الإملائية والنحوية وعلامات الترقيم في الجملة التالية واكتب الجملة المصححة فقط:\n"
    "{source}"
)


@dataclass
class GECExample:
    """A single source/target Arabic GEC example."""

    source: str
    target: str | None = None
    doc_id: str | None = None
    index: int = 0


def strip_leading_id(line: str, force_strip: bool | None = None) -> tuple[str | None, str]:
    """Strip an optional leading document/sentence ID from a `.sent` or `.cor` line.

    QALB `.sent` files may prepend a document or sentence ID before the sentence,
    separated by a tab or whitespace (e.g., `10234\\tالجملة...` or `DOC_01 الجملة...`).

    Args:
        line: Raw line from `.sent` or `.cor`.
        force_strip: If `True`, always split off the first whitespace-delimited token
            as an ID (when at least two tokens exist). If `False`, never strip an ID.
            If `None` (default), auto-detect tab-separated IDs or numeric/prefixed IDs.

    Returns:
        Tuple of `(doc_id, sentence_text)`. `doc_id` is `None` if no ID was stripped.
    """
    cleaned = line.rstrip("\r\n")
    stripped = cleaned.strip()
    if not stripped:
        return None, ""

    if force_strip is False:
        return None, stripped

    if force_strip is True:
        parts = stripped.split(maxsplit=1)
        if len(parts) == 2:
            return parts[0], parts[1].strip()
        return None, stripped

    # Auto-detect mode
    if "\t" in stripped:
        head, tail = stripped.split("\t", maxsplit=1)
        head_clean = head.strip()
        if head_clean and _TAB_ID_RE.match(head_clean) and tail.strip():
            return head_clean, tail.strip()

    parts = stripped.split(maxsplit=1)
    if len(parts) == 2:
        first_tok, rest = parts[0], parts[1].strip()
        if first_tok == "S" and rest:
            rest_parts = rest.split(maxsplit=1)
            if len(rest_parts) == 2 and _CORPUS_DOC_ID_RE.match(rest_parts[0]):
                return rest_parts[0], rest_parts[1].strip()
            return None, rest
        if _SPACE_ID_RE.match(first_tok):
            return first_tok, rest

    return None, stripped


def load_sent_file(
    path: str | Path,
    strip_id: bool | None = None,
) -> tuple[list[str], list[str | None]]:
    """Load sentences and optional leading IDs from a `.sent` or `.cor` file."""
    file_path = Path(path)
    sentences: list[str] = []
    doc_ids: list[str | None] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            doc_id, sentence = strip_leading_id(raw_line, force_strip=strip_id)
            sentences.append(sentence)
            doc_ids.append(doc_id)
    return sentences, doc_ids


def load_sent_cor_pair(
    sent_path: str | Path,
    cor_path: str | Path,
    strip_id: bool | None = None,
) -> list[GECExample]:
    """Load paired `.sent` (source) and `.cor` (target) files into `GECExample` items."""
    sources, src_ids = load_sent_file(sent_path, strip_id=strip_id)
    targets, tgt_ids = load_sent_file(cor_path, strip_id=strip_id)

    if len(sources) != len(targets):
        raise ValueError(
            f"Line count mismatch between '{sent_path}' ({len(sources)}) "
            f"and '{cor_path}' ({len(targets)})."
        )

    examples: list[GECExample] = []
    for idx, (src, tgt, src_id, tgt_id) in enumerate(
        zip(sources, targets, src_ids, tgt_ids)
    ):
        examples.append(
            GECExample(
                source=src,
                target=tgt,
                doc_id=src_id if src_id is not None else tgt_id,
                index=idx,
            )
        )
    return examples


def _clean_m2_source(raw_body: str) -> str:
    """Strip whitespace and optional corpus doc ID from an `.m2` `S ` line."""
    text = raw_body.strip()
    parts = text.split(maxsplit=1)
    if len(parts) == 2 and _CORPUS_DOC_ID_RE.match(parts[0]):
        return parts[1].strip()
    return text


def load_m2_sources(m2_path: str | Path) -> list[str]:
    """Extract source sentences from `S ` lines in an `.m2` file."""
    file_path = Path(m2_path)
    sources: list[str] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\r\n")
            if line.startswith("S "):
                sources.append(_clean_m2_source(line[2:]))
    return sources


def apply_m2_edits(source_sentence: str, edits: Sequence[tuple[int, int, str]]) -> str:
    """Apply token-indexed M2 edits `(start, end, replacement)` to a source sentence.

    Supports insertions (`start == end`), deletions (`replacement == ""` or `"-NONE-"`),
    and span replacements (`start < end`). Edits are sorted and applied in reverse order
    so earlier token offsets remain valid.
    """
    tokens = source_sentence.split()
    valid_edits = [
        (start, end, "" if repl == "-NONE-" else repl)
        for start, end, repl in edits
        if start >= 0 and end >= start
    ]
    valid_edits.sort(key=lambda item: (item[0], item[1]), reverse=True)

    for start, end, repl in valid_edits:
        repl_tokens = repl.split() if repl else []
        tokens[start:end] = repl_tokens
    return " ".join(tokens)


def load_m2_pairs(m2_path: str | Path, annotator_id: int = 0) -> list[GECExample]:
    """Load source and reconstructed target sentences from an `.m2` annotation file."""
    file_path = Path(m2_path)
    examples: list[GECExample] = []
    current_source: str | None = None
    current_edits: list[tuple[int, int, str]] = []

    def _flush() -> None:
        if current_source is None:
            return
        target = apply_m2_edits(current_source, current_edits)
        examples.append(
            GECExample(
                source=current_source,
                target=target,
                doc_id=None,
                index=len(examples),
            )
        )

    with file_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\r\n")
            if not line.strip():
                _flush()
                current_source = None
                current_edits = []
                continue

            if line.startswith("S "):
                if current_source is not None:
                    _flush()
                    current_edits = []
                current_source = _clean_m2_source(line[2:])
            elif line.startswith("I "):
                continue
            elif line.startswith("A "):
                fields = line[2:].split("|||")
                if len(fields) < 3:
                    continue
                span_parts = fields[0].split()
                if len(span_parts) != 2:
                    continue
                start_offset = int(span_parts[0])
                end_offset = int(span_parts[1])
                etype = fields[1].strip()
                if etype.lower() == "noop" or start_offset < 0 or end_offset < 0:
                    continue
                ann_id = int(fields[5]) if len(fields) > 5 and fields[5].strip() else 0
                if ann_id != annotator_id:
                    continue
                correction = fields[2].split("||")[0].strip()
                current_edits.append((start_offset, end_offset, correction))

    _flush()
    return examples


def verify_split_count(split: str, count: int, strict: bool = True) -> None:
    """Verify that a QALB-2014 split has its official sentence count.

    Expected counts: train = 19,411, dev = 1,017, test = 968.
    """
    split_key = split.lower()
    if split_key not in EXPECTED_SPLIT_COUNTS:
        raise ValueError(
            f"Unknown split '{split}'. Expected one of {sorted(EXPECTED_SPLIT_COUNTS)}."
        )
    expected = EXPECTED_SPLIT_COUNTS[split_key]
    if count != expected and strict:
        raise ValueError(
            f"Split '{split_key}' count mismatch: expected {expected}, found {count}."
        )


def load_qalb_split(
    split: str,
    data_dir: str | Path,
    prefer_m2: bool = False,
    strip_id: bool | None = None,
    verify_counts: bool = True,
    allow_test: bool = False,
) -> list[GECExample]:
    """Load a QALB-2014 split while enforcing strict train/dev/test isolation.

    Args:
        split: One of `"train"`, `"dev"`, `"test"`.
        data_dir: Base directory containing QALB-2014 files.
        prefer_m2: When `True`, load source/target pairs from `.m2` instead of `.sent`/`.cor`.
        strip_id: Passed to `strip_leading_id` when reading `.sent`/`.cor`.
        verify_counts: Verify exact official counts (`19411`, `1017`, `968`).
        allow_test: Safety guard; must be `True` when loading `"test"` for final evaluation.

    Returns:
        List of `GECExample` records.
    """
    split_key = split.lower()
    if split_key == "test" and not allow_test:
        raise ValueError(
            "Zero-leakage guard: loading the 'test' split is blocked unless "
            "allow_test=True is passed in final evaluation routines."
        )

    paths = PathConfig(data_dir=str(data_dir))
    sent_path = paths.resolve_split_file(split_key, "sent")
    cor_path = paths.resolve_split_file(split_key, "cor")
    m2_path = paths.resolve_split_file(split_key, "m2")

    if prefer_m2 and m2_path.exists():
        examples = load_m2_pairs(m2_path)
    elif sent_path.exists() and cor_path.exists():
        examples = load_sent_cor_pair(sent_path, cor_path, strip_id=strip_id)
    elif m2_path.exists():
        examples = load_m2_pairs(m2_path)
    elif sent_path.exists():
        sources, doc_ids = load_sent_file(sent_path, strip_id=strip_id)
        examples = [
            GECExample(source=src, target=None, doc_id=doc_id, index=idx)
            for idx, (src, doc_id) in enumerate(zip(sources, doc_ids))
        ]
    else:
        raise FileNotFoundError(
            f"Could not find QALB-2014 files for split '{split_key}' under '{data_dir}'."
        )

    if verify_counts:
        verify_split_count(split_key, len(examples), strict=True)
    return examples


def build_chat_messages(source: str, target: str | None = None) -> list[dict[str, str]]:
    """Build chat-formatted messages for instruction-tuned decoder-only LLMs."""
    messages = [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {"role": "user", "content": USER_PROMPT_TEMPLATE.format(source=source)},
    ]
    if target is not None:
        messages.append({"role": "assistant", "content": target})
    return messages


def build_plain_prompt(source: str, target: str | None = None) -> str:
    """Build a deterministic plain-text prompt fallback when chat templates are unavailable."""
    prompt = (
        f"{SYSTEM_INSTRUCTION}\n\n"
        f"{USER_PROMPT_TEMPLATE.format(source=source)}\n"
        "الجملة المصححة:\n"
    )
    if target is not None:
        return f"{prompt}{target}"
    return prompt


def _estimate_token_count(text: str, tokenizer: Any = None) -> int:
    """Count tokens using a HuggingFace tokenizer or a conservative word heuristic."""
    if tokenizer is not None:
        return len(tokenizer.encode(text, add_special_tokens=False))
    word_count = len(text.split())
    return int(word_count * 1.6) + 8


def _estimate_example_tokens(
    example: GECExample,
    max_new_tokens: int,
    tokenizer: Any = None,
) -> tuple[int, int]:
    """Return `(prompt_tokens, total_tokens)` for a GECExample."""
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        prompt_text = tokenizer.apply_chat_template(
            build_chat_messages(example.source, target=None),
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        prompt_text = build_plain_prompt(example.source, target=None)

    prompt_tokens = _estimate_token_count(prompt_text, tokenizer=tokenizer)
    if example.target is not None:
        target_tokens = _estimate_token_count(example.target, tokenizer=tokenizer)
        total_tokens = prompt_tokens + target_tokens + 4
    else:
        total_tokens = prompt_tokens + max_new_tokens
    return prompt_tokens, total_tokens


def check_and_filter_context_length(
    examples: Sequence[GECExample],
    max_seq_length: int = 1024,
    max_new_tokens: int = 256,
    policy: str = "filter",
    tokenizer: Any = None,
) -> tuple[list[GECExample], dict[str, Any]]:
    """Enforce context-window constraints across examples before training or inference.

    Args:
        examples: Sequence of `GECExample` items.
        max_seq_length: Model maximum context length.
        max_new_tokens: Generation budget used when `example.target` is `None`.
        policy: `"filter"` drops examples exceeding `max_seq_length`;
            `"truncate"` trims excess words from source/target so the example fits.
        tokenizer: Optional HuggingFace tokenizer for exact subword token counts.

    Returns:
        Tuple `(processed_examples, stats_dict)`.
    """
    if policy not in ("filter", "truncate"):
        raise ValueError(f"Invalid context policy '{policy}'. Expected 'filter' or 'truncate'.")

    kept: list[GECExample] = []
    dropped = 0
    truncated = 0
    max_prompt_seen = 0
    max_total_seen = 0

    for ex in examples:
        prompt_tokens, total_tokens = _estimate_example_tokens(
            ex, max_new_tokens=max_new_tokens, tokenizer=tokenizer
        )
        max_prompt_seen = max(max_prompt_seen, prompt_tokens)
        max_total_seen = max(max_total_seen, total_tokens)

        if total_tokens <= max_seq_length:
            kept.append(ex)
            continue

        if policy == "filter":
            dropped += 1
            continue

        # Truncate policy: trim source (and target proportionally if present)
        src_words = ex.source.split()
        tgt_words = ex.target.split() if ex.target is not None else None
        overhead = _estimate_token_count(build_plain_prompt("", target=None), tokenizer=None)
        budget_words = max(8, int((max_seq_length - overhead - (max_new_tokens if tgt_words is None else 0)) / 1.6))

        if tgt_words is not None:
            half_budget = max(4, budget_words // 2)
            new_src = " ".join(src_words[:half_budget])
            new_tgt = " ".join(tgt_words[:half_budget])
        else:
            new_src = " ".join(src_words[:budget_words])
            new_tgt = None

        truncated += 1
        kept.append(
            GECExample(
                source=new_src,
                target=new_tgt,
                doc_id=ex.doc_id,
                index=ex.index,
            )
        )

    stats: dict[str, Any] = {
        "policy": policy,
        "max_seq_length": max_seq_length,
        "total": len(examples),
        "kept": len(kept),
        "dropped": dropped,
        "truncated": truncated,
        "max_prompt_tokens": max_prompt_seen,
        "max_total_tokens": max_total_seen,
    }
    return kept, stats


def build_response_only_features(
    prompt_ids: Sequence[int],
    response_ids: Sequence[int],
    max_seq_length: int,
) -> dict[str, list[int]]:
    """Build SFT token features where loss is computed ONLY on response tokens.

    Prompt tokens receive label `-100` so PyTorch CrossEntropyLoss ignores them.
    """
    if max_seq_length <= 0:
        raise ValueError("max_seq_length must be positive.")
    if not response_ids:
        raise ValueError("response_ids must be non-empty for supervised fine-tuning.")

    prompt_list = list(prompt_ids)
    response_list = list(response_ids)

    if len(prompt_list) >= max_seq_length:
        raise ValueError(
            f"Prompt length ({len(prompt_list)}) leaves no room for response tokens "
            f"within max_seq_length={max_seq_length}."
        )

    remaining = max_seq_length - len(prompt_list)
    kept_response = response_list[:remaining]

    input_ids = prompt_list + kept_response
    attention_mask = [1] * len(input_ids)
    labels = [-100] * len(prompt_list) + kept_response

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


class ResponseOnlyDataCollator:
    """Dynamic padding collator preserving `-100` prompt/padding masks for causal LM SFT."""

    def __init__(self, pad_token_id: int = 0, label_pad_token_id: int = -100) -> None:
        self.pad_token_id = pad_token_id
        self.label_pad_token_id = label_pad_token_id

    def __call__(self, features: Sequence[dict[str, Sequence[int]]]) -> dict[str, Any]:
        if not features:
            raise ValueError("Cannot collate an empty batch.")

        max_len = max(len(item["input_ids"]) for item in features)
        batch_input_ids: list[list[int]] = []
        batch_attention_mask: list[list[int]] = []
        batch_labels: list[list[int]] = []

        for item in features:
            seq_len = len(item["input_ids"])
            pad_len = max_len - seq_len
            batch_input_ids.append(list(item["input_ids"]) + [self.pad_token_id] * pad_len)
            batch_attention_mask.append(list(item["attention_mask"]) + [0] * pad_len)
            batch_labels.append(list(item["labels"]) + [self.label_pad_token_id] * pad_len)

        try:
            import torch  # type: ignore

            return {
                "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
                "labels": torch.tensor(batch_labels, dtype=torch.long),
            }
        except ImportError:
            return {
                "input_ids": batch_input_ids,
                "attention_mask": batch_attention_mask,
                "labels": batch_labels,
            }
