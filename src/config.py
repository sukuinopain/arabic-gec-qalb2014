"""Central configuration dataclasses and reproducibility helpers for Arabic GEC."""

from __future__ import annotations

import os
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

EXPECTED_SPLIT_COUNTS: dict[str, int] = {
    "train": 19411,
    "dev": 1017,
    "test": 968,
}

SPLIT_FILE_PREFIXES: dict[str, str] = {
    "train": "QALB-2014-L1-Train",
    "dev": "QALB-2014-L1-Dev",
    "test": "QALB-2014-L1-Test",
}


@dataclass
class PathConfig:
    """Filesystem and Google Drive paths for QALB-2014 data, scripts, and artifacts."""

    data_dir: str = "/content/drive/MyDrive/qalb2014/data/2014"
    m2_scripts_dir: str = "/content/drive/MyDrive/qalb2014/m2Scripts"
    output_dir: str = "/content/drive/MyDrive/qalb2014/outputs"
    checkpoint_dir: str = "/content/drive/MyDrive/qalb2014/checkpoints"

    def resolve_split_file(self, split: str, ext: str) -> Path:
        """Resolve a QALB-2014 split file path under `<data_dir>/<split>/` or `<data_dir>/`.

        Args:
            split: Dataset split name (`"train"`, `"dev"`, or `"test"`).
            ext: File extension without leading dot (`"sent"`, `"cor"`, `"m2"`, `"column"`).

        Returns:
            Resolved `Path` (preferring `<data_dir>/<split>/<prefix>.<ext>` if present).
        """
        split_key = split.lower()
        if split_key not in SPLIT_FILE_PREFIXES:
            raise ValueError(
                f"Unknown split '{split}'. Expected one of {sorted(SPLIT_FILE_PREFIXES)}."
            )

        clean_ext = ext.lstrip(".")
        filename = f"{SPLIT_FILE_PREFIXES[split_key]}.{clean_ext}"
        root = Path(self.data_dir)
        nested = root / split_key / filename
        if nested.exists():
            return nested
        flat = root / filename
        if flat.exists():
            return flat
        return nested

    def resolve_m2_scorer(self) -> Path:
        """Return the expected path to `m2scorer.py` inside `m2_scripts_dir`."""
        return Path(self.m2_scripts_dir) / "m2scorer.py"


@dataclass
class NormalizationConfig:
    """Flags controlling deterministic Arabic text normalization.

    All systems compared in an experiment must share the exact same NormalizationConfig.
    """

    normalize_whitespace: bool = True
    strip_zero_width: bool = True
    normalize_alef: bool = False
    normalize_alef_maksura: bool = False
    normalize_teh_marbuta: bool = False
    strip_diacritics: bool = False
    strip_tatweel: bool = False
    normalize_punctuation: bool = False
    strip_punctuation: bool = False


@dataclass
class DecodingConfig:
    """Deterministic generation settings with bounded length guardrails.

    Paragraph splitting (`\\n\\n`) is handled deterministically post-generation in
    `src/parser.py` rather than via HF `generate()` stop strings.
    """

    do_sample: bool = False
    temperature: float = 0.0
    top_p: float = 1.0
    max_new_tokens: int = 256
    min_new_tokens_cap: int = 32
    length_multiplier: float = 1.5
    length_buffer: int = 24
    repetition_penalty: float = 1.0
    no_repeat_ngram_size: int = 0


@dataclass
class LoRAConfig:
    """QLoRA / LoRA adapter hyperparameters for decoder-only SFT."""

    use_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )


@dataclass
class ProjectConfig:
    """Top-level configuration aggregating seeds, model, context policy, and sub-configs."""

    seed: int = 42
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    max_seq_length: int = 1024
    length_policy: str = "filter"
    paths: PathConfig = field(default_factory=PathConfig)
    normalization: NormalizationConfig = field(default_factory=NormalizationConfig)
    decoding: DecodingConfig = field(default_factory=DecodingConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)

    def __post_init__(self) -> None:
        if self.length_policy not in ("filter", "truncate"):
            raise ValueError(
                f"Invalid length_policy '{self.length_policy}'. Expected 'filter' or 'truncate'."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the configuration into a JSON-compatible dictionary."""
        return asdict(self)


def set_global_seed(seed: int = 42) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch (when installed)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np  # type: ignore

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch  # type: ignore

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
