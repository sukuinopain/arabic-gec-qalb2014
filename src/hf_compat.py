"""Compatibility helpers across HuggingFace `transformers` v4 and v5 APIs."""

from __future__ import annotations

import inspect
import math
import re
from typing import Any

_VERSION_RE = re.compile(r"^(\d+)\.(\d+)")


def compute_warmup_steps(
    num_examples: int,
    per_device_train_batch_size: int,
    gradient_accumulation_steps: int,
    num_train_epochs: float,
    warmup_ratio: float,
) -> int:
    """Compute integer `warmup_steps` from dataset size, batch setup, epochs, and ratio."""
    if num_examples <= 0 or warmup_ratio <= 0.0 or num_train_epochs <= 0.0:
        return 0
    effective_batch = max(1, per_device_train_batch_size * gradient_accumulation_steps)
    steps_per_epoch = max(1, math.ceil(num_examples / effective_batch))
    total_steps = max(1, int(math.ceil(steps_per_epoch * num_train_epochs)))
    return max(0, int(round(total_steps * warmup_ratio)))


def resolve_dtype_kwarg(transformers_version: str | None = None) -> str:
    """Return `'dtype'` on `transformers >= 4.56` (including v5) else `'torch_dtype'`."""
    version_str = transformers_version
    if version_str is None:
        try:
            import transformers  # type: ignore

            version_str = str(getattr(transformers, "__version__", "5.0.0"))
        except ImportError:
            version_str = "5.0.0"

    match = _VERSION_RE.match(version_str.strip())
    if not match:
        return "dtype"
    major, minor = int(match.group(1)), int(match.group(2))
    return "dtype" if (major, minor) >= (4, 56) else "torch_dtype"


def build_training_args_kwargs(
    base_kwargs: dict[str, Any],
    training_args_cls: Any,
    num_train_examples: int,
    warmup_ratio: float | None = None,
) -> dict[str, Any]:
    """Build `TrainingArguments` kwargs compatible with both `transformers` v4 and v5.

    Replaces deprecated/removed `warmup_ratio` with integer `warmup_steps` and
    maps `eval_strategy` to `evaluation_strategy` only on legacy v4 versions.
    """
    kwargs = dict(base_kwargs)
    popped_ratio = kwargs.pop("warmup_ratio", None)
    effective_ratio = warmup_ratio if warmup_ratio is not None else popped_ratio

    if effective_ratio is not None and "warmup_steps" not in kwargs:
        kwargs["warmup_steps"] = compute_warmup_steps(
            num_examples=num_train_examples,
            per_device_train_batch_size=int(kwargs.get("per_device_train_batch_size", 8)),
            gradient_accumulation_steps=int(kwargs.get("gradient_accumulation_steps", 1)),
            num_train_epochs=float(kwargs.get("num_train_epochs", 3.0)),
            warmup_ratio=float(effective_ratio),
        )

    params = inspect.signature(training_args_cls.__init__).parameters
    if "eval_strategy" in kwargs and "eval_strategy" not in params and "evaluation_strategy" in params:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")

    return kwargs


def build_trainer_kwargs(
    base_kwargs: dict[str, Any],
    trainer_cls: Any,
    tokenizer: Any = None,
) -> dict[str, Any]:
    """Build `Trainer` kwargs selecting `processing_class` (v5/late v4) or `tokenizer`."""
    kwargs = dict(base_kwargs)
    if tokenizer is not None:
        params = inspect.signature(trainer_cls.__init__).parameters
        if "processing_class" in params:
            kwargs["processing_class"] = tokenizer
        elif "tokenizer" in params:
            kwargs["tokenizer"] = tokenizer
        else:
            kwargs["processing_class"] = tokenizer
    return kwargs
