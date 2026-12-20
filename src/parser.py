"""Deterministic Arabic text normalization, output parsing, and degeneracy checks."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any, Sequence

from src.config import NormalizationConfig

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
_TATWEEL_RE = re.compile(r"\u0640")
_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670]")
_ALEF_RE = re.compile(r"[أإآٱ]")
_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_STRIP_RE = re.compile(r"[^\w\s\u0600-\u06FF]", re.UNICODE)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_-]+)?\s*(.*?)\s*```", re.DOTALL)
_INTRO_LINE_RE = re.compile(
    r"^(?:"
    r"here\s+(?:is|are)\s+the\s+corrected(?:\s+(?:arabic\s+)?(?:sentence|text))?\s*[:：]?|"
    r"corrected\s*(?:sentence|text|arabic)?\s*[:：]?|"
    r"correction\s*[:：]?|"
    r"output\s*[:：]?|"
    r"answer\s*[:：]?|"
    r"إليك\s+(?:ال)?جملة\s+(?:ال)?مصححة\s*[:：]?|"
    r"إليك\s+(?:ال)?نص\s+(?:ال)?مصحح\s*[:：]?|"
    r"إليك\s+التصحيح\s*[:：]?|"
    r"فيما\s+يلي\s+(?:ال)?(?:جملة|نص|تصحيح)(?:\s+(?:ال)?مصحح(?:ة)?)?\s*[:：]?|"
    r"هذه\s+هي\s+(?:ال)?جملة\s+(?:ال)?مصححة\s*[:：]?|"
    r"(?:ال)?جملة\s+(?:ال)?مصححة\s*[:：]?|"
    r"(?:ال)?نص\s+(?:ال)?مصحح\s*[:：]?|"
    r"(?:ال)?تصحيح\s*[:：]?|"
    r"(?:ال)?إجابة\s*[:：]?"
    r")$",
    re.IGNORECASE,
)
_INLINE_LABEL_PREFIX_RE = re.compile(
    r"^(?:"
    r"(?:here\s+(?:is|are)\s+the\s+corrected(?:\s+(?:arabic\s+)?(?:sentence|text))?|corrected\s*(?:sentence|text|arabic)?|correction|output|answer)\s*[:：]\s*|"
    r"(?:إليك\s+(?:ال)?جملة\s+(?:ال)?مصححة|إليك\s+(?:ال)?نص\s+(?:ال)?مصحح|إليك\s+التصحيح|فيما\s+يلي\s+(?:ال)?(?:جملة|نص|تصحيح)(?:\s+(?:ال)?مصحح(?:ة)?)?|هذه\s+هي\s+(?:ال)?جملة\s+(?:ال)?مصححة|(?:ال)?جملة\s+(?:ال)?مصححة|(?:ال)?نص\s+(?:ال)?مصحح|(?:ال)?تصحيح|(?:ال)?إجابة)\s*[:：]\s*"
    r")",
    re.IGNORECASE,
)
_LIST_BULLET_PREFIX_RE = re.compile(r"^(?:[-*•]|\d+[.)])\s+")
_INLINE_PREFIX_RE = re.compile(
    r"^(?:"
    r"(?:here\s+(?:is|are)\s+the\s+corrected(?:\s+(?:arabic\s+)?(?:sentence|text))?|corrected\s*(?:sentence|text|arabic)?|correction|output|answer)\s*[:：]\s*|"
    r"(?:إليك\s+(?:ال)?جملة\s+(?:ال)?مصححة|إليك\s+(?:ال)?نص\s+(?:ال)?مصحح|إليك\s+التصحيح|فيما\s+يلي\s+(?:ال)?(?:جملة|نص|تصحيح)(?:\s+(?:ال)?مصحح(?:ة)?)?|هذه\s+هي\s+(?:ال)?جملة\s+(?:ال)?مصححة|(?:ال)?جملة\s+(?:ال)?مصححة|(?:ال)?نص\s+(?:ال)?مصحح|(?:ال)?تصحيح|(?:ال)?إجابة)\s*[:：]\s*|"
    r"(?:[-*•]|\d+[.)])\s+"
    r")",
    re.IGNORECASE,
)
_TRAILER_LINE_RE = re.compile(
    r"^(?:ملاحظة|ملاحظات|شرح|التعديلات|التغييرات|note|notes|explanation|changes)\s*[:：].*$",
    re.IGNORECASE,
)
_CHAR_LOOP_RE = re.compile(r"(.{4,})\1{2,}")

_QUOTE_PAIRS: tuple[tuple[str, str], ...] = (
    ('"', '"'),
    ("'", "'"),
    ("«", "»"),
    ("“", "”"),
    ("‘", "’"),
    ("`", "`"),
)


def normalize_text(text: str, config: NormalizationConfig | None = None) -> str:
    """Apply deterministic, documented normalization to an Arabic sentence.

    This function is shared across all baselines and fine-tuned models so that
    whitespace, invisible control characters, and optional orthographic flags
    are handled identically for every compared system.
    """
    cfg = config or NormalizationConfig()
    out = unicodedata.normalize("NFC", text)

    if cfg.strip_zero_width:
        out = _ZERO_WIDTH_RE.sub("", out)
    if cfg.strip_tatweel:
        out = _TATWEEL_RE.sub("", out)
    if cfg.strip_diacritics:
        out = _DIACRITICS_RE.sub("", out)
    if cfg.normalize_alef:
        out = _ALEF_RE.sub("ا", out)
    if cfg.normalize_alef_maksura:
        out = out.replace("ى", "ي")
    if cfg.normalize_teh_marbuta:
        out = out.replace("ة", "ه")
    if cfg.normalize_punctuation:
        out = out.replace(",", "،").replace(";", "؛").replace("?", "؟")
    if cfg.strip_punctuation:
        out = _PUNCT_STRIP_RE.sub(" ", out)
    if cfg.normalize_whitespace:
        out = _WHITESPACE_RE.sub(" ", out).strip()

    return out


def _strip_outer_quotes(text: str) -> str:
    """Iteratively remove matching enclosing quotation marks."""
    current = text.strip()
    changed = True
    while changed and len(current) >= 2:
        changed = False
        for left, right in _QUOTE_PAIRS:
            if current.startswith(left) and current.endswith(right):
                current = current[len(left) : len(current) - len(right)].strip()
                changed = True
                break
    return current


def _is_punct_only_token(token: str) -> bool:
    return bool(token) and all(not ch.isalnum() for ch in token)


def parse_model_output(
    raw_output: str,
    norm_config: NormalizationConfig | None = None,
    source_text: str | None = None,
) -> str:
    """Deterministically extract and normalize ONLY the single corrected sentence.

    Handles reasoning blocks, markdown code fences, conversational prefixes,
    extra explanation lines, and wrapping quotation marks.
    """
    if not raw_output:
        return ""

    text = _THINK_BLOCK_RE.sub("", raw_output).strip()
    fence_match = _CODE_FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs:
        return ""

    selected = ""
    for para in paragraphs:
        lines = [line.strip() for line in para.splitlines() if line.strip()]
        while lines and _INTRO_LINE_RE.match(lines[0]):
            lines.pop(0)
        while lines and _TRAILER_LINE_RE.match(lines[-1]):
            lines.pop()
        if not lines:
            continue

        lines[0] = _INLINE_LABEL_PREFIX_RE.sub("", lines[0]).strip()
        bullet_match = _LIST_BULLET_PREFIX_RE.match(lines[0])
        if bullet_match:
            prefix_tok = bullet_match.group(0).strip()
            src_stripped = source_text.strip() if source_text is not None else ""
            src_bullet = _LIST_BULLET_PREFIX_RE.match(src_stripped)
            if not (src_bullet is not None and src_bullet.group(0).strip() == prefix_tok):
                lines[0] = lines[0][bullet_match.end():].strip()
        lines = [line for line in lines if line]
        if not lines:
            continue

        candidate = " ".join(lines)
        candidate = _strip_outer_quotes(candidate)
        if candidate:
            selected = candidate
            break

    if not selected:
        return ""
    return normalize_text(selected, config=norm_config)


def truncate_repetition_loop(
    text: str,
    ngram_size: int = 4,
    max_ngram_repeats: int = 2,
    max_consecutive_token: int = 3,
) -> tuple[str, bool]:
    """Truncate runaway consecutive-token or n-gram repetition loops cleanly."""
    tokens = text.split()
    if not tokens:
        return text, False

    gram_counts: Counter[tuple[str, ...]] = Counter()
    run = 0
    prev_tok: str | None = None

    for idx, tok in enumerate(tokens):
        if _is_punct_only_token(tok):
            run = 0
            prev_tok = None
        else:
            if tok == prev_tok:
                run += 1
            else:
                run = 1
                prev_tok = tok

            if run > max_consecutive_token:
                return " ".join(tokens[:idx]), True

        if ngram_size > 0 and idx >= ngram_size - 1:
            start = idx - ngram_size + 1
            gram = tuple(tokens[start : idx + 1])
            if start >= ngram_size:
                prev_gram = tuple(tokens[start - ngram_size : start])
                if gram == prev_gram:
                    return " ".join(tokens[:start]), True
            gram_counts[gram] += 1
            if gram_counts[gram] > max_ngram_repeats:
                return " ".join(tokens[:start]), True

    return " ".join(tokens), False


def cap_output_length(
    text: str,
    source_text: str,
    max_word_ratio: float = 2.0,
    min_word_cap: int = 20,
    word_buffer: int = 16,
) -> tuple[str, bool]:
    """Cap output word length relative to source length to prevent runaway outputs."""
    words = text.split()
    max_words = max(min_word_cap, int(len(source_text.split()) * max_word_ratio) + word_buffer)
    if len(words) > max_words:
        return " ".join(words[:max_words]), True
    return text, False


def sanitize_generation_output(
    raw_output: str,
    source_text: str | None = None,
    norm_config: NormalizationConfig | None = None,
    cap_repetitions: bool = True,
    max_word_ratio: float = 2.0,
) -> tuple[str, dict[str, bool]]:
    """Parse, normalize, and apply anti-repetition and length guardrails to model output."""
    cleaned = parse_model_output(
        raw_output,
        norm_config=norm_config,
        source_text=source_text,
    )
    rep_capped = False
    len_capped = False

    if cap_repetitions and cleaned:
        cleaned, rep_capped = truncate_repetition_loop(cleaned)

    if source_text is not None and cleaned:
        cleaned, len_capped = cap_output_length(
            cleaned,
            source_text=source_text,
            max_word_ratio=max_word_ratio,
        )

    return cleaned, {"repetition_capped": rep_capped, "length_capped": len_capped}


def has_repetitive_ngrams(
    text: str,
    ngram_size: int = 3,
    min_repeats: int = 3,
    max_consecutive_token: int = 4,
) -> bool:
    """Detect degenerate repetition via consecutive tokens, repeated n-grams, or char loops."""
    if not text:
        return False

    if _CHAR_LOOP_RE.search(text):
        return True

    tokens = text.split()
    if not tokens:
        return False

    # Consecutive identical token run
    run = 1
    for prev, curr in zip(tokens, tokens[1:]):
        if curr == prev:
            run += 1
            if run >= max_consecutive_token:
                return True
        else:
            run = 1

    # Repeated n-grams
    if len(tokens) >= ngram_size * min_repeats:
        ngrams = [
            tuple(tokens[i : i + ngram_size])
            for i in range(len(tokens) - ngram_size + 1)
        ]
        counts = Counter(ngrams)
        if any(count >= min_repeats for count in counts.values()):
            return True

    return False


def _is_arabic_letter(ch: str) -> bool:
    code = ord(ch)
    return (0x0621 <= code <= 0x064A) or (0x0671 <= code <= 0x06D3)


def is_non_arabic(text: str, min_arabic_ratio: float = 0.5) -> bool:
    """Return `True` when non-empty text lacks sufficient Arabic alphabetic content."""
    stripped = text.strip()
    if not stripped:
        return False

    alpha_chars = [ch for ch in stripped if ch.isalpha()]
    if not alpha_chars:
        return True

    arabic_count = sum(1 for ch in alpha_chars if _is_arabic_letter(ch))
    return (arabic_count / len(alpha_chars)) < min_arabic_ratio


def _is_malformed_multiline(raw_output: str) -> bool:
    stripped = raw_output.strip()
    if not stripped:
        return False
    if "```" in stripped or "<think>" in stripped.lower():
        return True
    non_empty_lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    if len(non_empty_lines) > 1:
        return True
    return bool(
        _INTRO_LINE_RE.match(non_empty_lines[0])
        or _INLINE_PREFIX_RE.match(non_empty_lines[0])
    )


def detect_degenerate_outputs(
    raw_outputs: Sequence[str],
    parsed_outputs: Sequence[str] | None = None,
    norm_config: NormalizationConfig | None = None,
) -> dict[str, Any]:
    """Compute counts and rates for degenerate LLM generation failure modes.

    Tracked failure categories:
    - `empty`: parsed output is empty.
    - `malformed_multiline`: raw output contains extra lines, code fences, or chatter prefixes.
    - `repetitive`: parsed output contains repeated tokens, n-grams, or character loops.
    - `non_arabic`: non-empty parsed output is predominantly non-Arabic (e.g., English).
    """
    parsed = (
        list(parsed_outputs)
        if parsed_outputs is not None
        else [parse_model_output(raw, norm_config=norm_config) for raw in raw_outputs]
    )
    if len(parsed) != len(raw_outputs):
        raise ValueError(
            f"Length mismatch between raw_outputs ({len(raw_outputs)}) "
            f"and parsed_outputs ({len(parsed)})."
        )

    total = len(raw_outputs)
    empty_count = 0
    malformed_count = 0
    repetitive_count = 0
    non_arabic_count = 0
    any_count = 0

    for raw, clean in zip(raw_outputs, parsed):
        is_empty = len(clean.strip()) == 0
        is_malformed = _is_malformed_multiline(raw)
        is_rep = has_repetitive_ngrams(clean)
        is_non_ar = is_non_arabic(clean)

        if is_empty:
            empty_count += 1
        if is_malformed:
            malformed_count += 1
        if is_rep:
            repetitive_count += 1
        if is_non_ar:
            non_arabic_count += 1
        if is_empty or is_malformed or is_rep or is_non_ar:
            any_count += 1

    denom = total if total > 0 else 1
    return {
        "total": total,
        "empty_count": empty_count,
        "empty_rate": empty_count / denom if total > 0 else 0.0,
        "malformed_multiline_count": malformed_count,
        "malformed_multiline_rate": malformed_count / denom if total > 0 else 0.0,
        "repetitive_count": repetitive_count,
        "repetitive_rate": repetitive_count / denom if total > 0 else 0.0,
        "non_arabic_count": non_arabic_count,
        "non_arabic_rate": non_arabic_count / denom if total > 0 else 0.0,
        "any_degenerate_count": any_count,
        "any_degenerate_rate": any_count / denom if total > 0 else 0.0,
    }
