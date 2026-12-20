"""Edit rate calculation, M2 scorer wrapper, baselines, and artifact logging."""

from __future__ import annotations

import ast
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from src.config import NormalizationConfig
from src.data_utils import load_m2_sources
from src.parser import detect_degenerate_outputs, normalize_text

_PRECISION_RE = re.compile(r"Precision\s*:\s*([0-9]*\.?[0-9]+)", re.IGNORECASE)
_RECALL_RE = re.compile(r"Recall\s*:\s*([0-9]*\.?[0-9]+)", re.IGNORECASE)
_FBETA_RE = re.compile(r"F_([0-9]*\.?[0-9]+)\s*:\s*([0-9]*\.?[0-9]+)", re.IGNORECASE)
_CAPPED_RE = re.compile(r"Capped_Sent\s*:\s*(\d+)", re.IGNORECASE)
_SKIPPED_RE = re.compile(r"Skipped_Sent\s*:\s*(\d+)", re.IGNORECASE)
DEFAULT_PY3_M2_SCORER: Path = Path(__file__).resolve().parent / "m2scorer_py3" / "m2scorer.py"
DEV_SUBPROCESS_TIMEOUT_SECONDS: int = 600
DEV_MAX_SECONDS_PER_SENTENCE: float = 1.0
TEST_MAX_SECONDS_PER_SENTENCE: float | None = None


def token_levenshtein_distance(
    src_tokens: Sequence[str],
    hyp_tokens: Sequence[str],
) -> int:
    """Compute exact token-level Levenshtein edit distance in O(min(m, n)) space."""
    m, n = len(src_tokens), len(hyp_tokens)
    if m == 0:
        return n
    if n == 0:
        return m

    if m < n:
        src_tokens, hyp_tokens = hyp_tokens, src_tokens
        m, n = n, m

    previous = list(range(n + 1))
    for i in range(1, m + 1):
        current = [i] + [0] * n
        s_tok = src_tokens[i - 1]
        for j in range(1, n + 1):
            cost = 0 if s_tok == hyp_tokens[j - 1] else 1
            current[j] = min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + cost,
            )
        previous = current
    return previous[n]


def compute_edit_rate(
    sources: Sequence[str],
    predictions: Sequence[str],
) -> dict[str, float | int]:
    """Compute corpus/sentence token-level Levenshtein edit rate and % modified sentences."""
    if len(sources) != len(predictions):
        raise ValueError(
            f"Length mismatch between sources ({len(sources)}) "
            f"and predictions ({len(predictions)})."
        )

    total_sentences = len(sources)
    total_edits = 0
    total_source_tokens = 0
    modified_sentences = 0
    sentence_rates: list[float] = []

    for src, hyp in zip(sources, predictions):
        src_tokens = src.split()
        hyp_tokens = hyp.split()
        dist = token_levenshtein_distance(src_tokens, hyp_tokens)
        total_edits += dist
        total_source_tokens += len(src_tokens)
        if src.strip() != hyp.strip():
            modified_sentences += 1

        denom = max(len(src_tokens), 1)
        sentence_rates.append(dist / denom)

    token_edit_rate = (
        total_edits / total_source_tokens if total_source_tokens > 0 else 0.0
    )
    mean_sentence_edit_rate = (
        sum(sentence_rates) / total_sentences if total_sentences > 0 else 0.0
    )
    modified_rate = (
        modified_sentences / total_sentences if total_sentences > 0 else 0.0
    )

    return {
        "token_edit_rate": token_edit_rate,
        "mean_sentence_edit_rate": mean_sentence_edit_rate,
        "modified_sentence_rate": modified_rate,
        "modified_sentence_pct": modified_rate * 100.0,
        "total_edits": total_edits,
        "total_source_tokens": total_source_tokens,
        "modified_sentences": modified_sentences,
        "total_sentences": total_sentences,
    }


def compute_f_beta(precision: float, recall: float, beta: float) -> float:
    """Compute F-beta score from precision and recall."""
    if precision <= 0.0 or recall <= 0.0:
        return 0.0
    beta_sq = beta * beta
    denom = beta_sq * precision + recall
    if denom == 0.0:
        return 0.0
    return (1.0 + beta_sq) * precision * recall / denom


def parse_m2_stdout(stdout: str) -> dict[str, float | int]:
    """Parse Precision, Recall, F1, F0.5, and optional capped/skipped counts from stdout."""
    p_match = _PRECISION_RE.search(stdout)
    r_match = _RECALL_RE.search(stdout)
    if not p_match or not r_match:
        raise ValueError(
            f"Could not parse Precision/Recall from m2scorer output:\n{stdout}"
        )

    precision = float(p_match.group(1))
    recall = float(r_match.group(1))
    f0_5: float | None = None
    f1: float | None = None

    for f_match in _FBETA_RE.finditer(stdout):
        beta_val = float(f_match.group(1))
        score_val = float(f_match.group(2))
        if abs(beta_val - 0.5) < 1e-6:
            f0_5 = score_val
        elif abs(beta_val - 1.0) < 1e-6:
            f1 = score_val

    if f0_5 is None:
        f0_5 = compute_f_beta(precision, recall, beta=0.5)
    if f1 is None:
        f1 = compute_f_beta(precision, recall, beta=1.0)

    capped_match = _CAPPED_RE.search(stdout)
    skipped_match = _SKIPPED_RE.search(stdout)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f0_5": f0_5,
        "capped_sentences": int(capped_match.group(1)) if capped_match else 0,
        "skipped_sentences": int(skipped_match.group(1)) if skipped_match else 0,
    }


def check_m2_scorer_compatibility(m2_script_path: str | Path) -> dict[str, Any]:
    """Inspect whether `m2scorer.py` parses under Python 3 or requires Python 2.

    The official NUS/QALB `m2scorer.py` uses Python 2 syntax (`print >> sys.stderr`,
    `.iteritems()`). This helper detects syntax compatibility via `ast.parse` and
    checks whether `python2` is available on PATH.
    """
    script_path = Path(m2_script_path)
    if not script_path.exists():
        raise FileNotFoundError(f"M2 scorer script not found: {script_path}")

    source_code = script_path.read_text(encoding="utf-8", errors="replace")
    is_py3 = True
    syntax_error: str | None = None
    try:
        ast.parse(source_code)
    except SyntaxError as exc:
        is_py3 = False
        syntax_error = f"{exc.msg} (line {exc.lineno})"

    if is_py3 and any(
        token in source_code
        for token in (".iteritems(", ".itervalues(", ".iterkeys(", "print >>")
    ):
        is_py3 = False
        syntax_error = "Python 2 idiom detected (.iteritems / print >>)"

    python2_path = shutil.which("python2")
    python3_path = shutil.which("python3") or sys.executable

    if is_py3:
        recommended = python3_path
        note = "m2scorer.py is Python 3 syntax-compatible."
    elif python2_path:
        recommended = python2_path
        note = (
            f"m2scorer.py requires Python 2 ({syntax_error}); "
            f"using detected python2 at '{python2_path}'."
        )
    else:
        recommended = None
        note = (
            f"m2scorer.py uses Python 2 syntax ({syntax_error}) and 'python2' was not found. "
            "On Colab, either install Python 2 (e.g., apt/conda) or point m2_script_path to "
            "a Python-3-ported m2scorer.py."
        )

    return {
        "script_path": str(script_path),
        "is_python3_compatible": is_py3,
        "syntax_error": syntax_error,
        "python2_path": python2_path,
        "python3_path": python3_path,
        "recommended_interpreter": recommended,
        "note": note,
    }


def run_m2_scorer(
    hyp_path: str | Path,
    gold_m2_path: str | Path,
    m2_script_path: str | Path | None = None,
    mode: str = "dev",
    beta: float = 0.5,
    max_unchanged_words: int = 2,
    timeout_seconds: int | None = None,
    ignore_whitespace_casing: bool = False,
    allow_py3_fallback: bool = True,
    max_seconds_per_sentence: float | None = None,
    max_graph_vertices: int | None = None,
    max_token_product: int | None = None,
) -> dict[str, Any]:
    """Run M2 scoring on a hypothesis file against a gold `.m2` file.

    Args:
        hyp_path: Plain-text predictions file (one sentence per line, no IDs).
        gold_m2_path: Gold `.m2` reference file.
        m2_script_path: Path to `m2scorer.py`. If `None`, uses the bundled
            Python 3 port at `src/m2scorer_py3/m2scorer.py`.
        mode: `"dev"` (defaults to 600s total / 1.0s per-sentence / 1500 vertices /
            120000 token-product guard for fast iteration) or `"test"` (unbounded official
            scorer settings: no total timeout, vertex, token-product, or per-sentence time cap).
        beta: F-measure beta (`0.5` is primary metric for GEC).
        max_unchanged_words: M2 `--max_unchanged_words` parameter.
        timeout_seconds: Explicit timeout override in seconds.
        ignore_whitespace_casing: Pass `--ignore_whitespace_casing` when True.
        allow_py3_fallback: If `True` and `m2_script_path` requires Python 2 but
            `python2` is not installed, fall back to the bundled Python 3 port.
        max_seconds_per_sentence: Per-sentence transitive-arc time budget (Py3 port).
        max_graph_vertices: Max graph vertices before skipping transitive closure (Py3 port).
        max_token_product: Max `len(src) * len(hyp)` before skipping sentence (Py3 port).

    Returns:
        Dictionary containing `precision`, `recall`, `f1`, `f0_5`, `mode`,
        `capped_sentences`, `skipped_sentences`, `runtime_seconds`,
        `used_py3_port`, `fallback_note`, and raw `stdout`.
    """
    if mode not in ("dev", "test"):
        raise ValueError(f"Invalid M2 scorer mode '{mode}'. Expected 'dev' or 'test'.")

    effective_timeout = (
        (DEV_SUBPROCESS_TIMEOUT_SECONDS if mode == "dev" else None)
        if timeout_seconds is None
        else timeout_seconds
    )

    hyp_file = Path(hyp_path)
    gold_file = Path(gold_m2_path)
    if not hyp_file.exists():
        raise FileNotFoundError(f"Hypothesis file not found: {hyp_file}")
    if not gold_file.exists():
        raise FileNotFoundError(f"Gold M2 file not found: {gold_file}")

    hyp_lines = hyp_file.read_text(encoding="utf-8").splitlines()
    gold_sources = load_m2_sources(gold_file)
    if len(hyp_lines) != len(gold_sources):
        raise ValueError(
            f"Line count mismatch: hypothesis '{hyp_file}' has {len(hyp_lines)} lines, "
            f"gold M2 '{gold_file}' has {len(gold_sources)} sentences."
        )

    fallback_note: str | None = None
    if m2_script_path is None:
        if not DEFAULT_PY3_M2_SCORER.exists():
            raise FileNotFoundError(
                f"Bundled Python 3 M2 scorer not found: {DEFAULT_PY3_M2_SCORER}"
            )
        script_to_run = DEFAULT_PY3_M2_SCORER
        interpreter = sys.executable
        used_py3_port = True
    else:
        compat = check_m2_scorer_compatibility(m2_script_path)
        if compat["recommended_interpreter"] is not None:
            script_to_run = Path(m2_script_path)
            interpreter = compat["recommended_interpreter"]
            used_py3_port = script_to_run.resolve() == DEFAULT_PY3_M2_SCORER.resolve()
        elif allow_py3_fallback and DEFAULT_PY3_M2_SCORER.exists():
            script_to_run = DEFAULT_PY3_M2_SCORER
            interpreter = sys.executable
            used_py3_port = True
            fallback_note = (
                f"{compat['note']} Automatically fell back to bundled Python 3 M2 scorer "
                f"at '{DEFAULT_PY3_M2_SCORER}'."
            )
        else:
            raise RuntimeError(compat["note"])

    cmd = [
        interpreter,
        str(script_to_run),
        "--beta",
        str(beta),
        "--max_unchanged_words",
        str(max_unchanged_words),
    ]
    if ignore_whitespace_casing:
        cmd.append("--ignore_whitespace_casing")

    eff_sent_sec: float | None = None
    eff_max_verts: int | None = None
    eff_max_prod: int | None = None
    if used_py3_port:
        eff_sent_sec = (
            (DEV_MAX_SECONDS_PER_SENTENCE if mode == "dev" else TEST_MAX_SECONDS_PER_SENTENCE)
            if max_seconds_per_sentence is None
            else max_seconds_per_sentence
        )
        eff_max_verts = (
            (1500 if mode == "dev" else None)
            if max_graph_vertices is None
            else max_graph_vertices
        )
        eff_max_prod = (
            (120000 if mode == "dev" else None)
            if max_token_product is None
            else max_token_product
        )
        if eff_sent_sec is not None:
            cmd.extend(["--max_seconds_per_sentence", str(eff_sent_sec)])
        if eff_max_verts is not None:
            cmd.extend(["--max_graph_vertices", str(eff_max_verts)])
        if eff_max_prod is not None:
            cmd.extend(["--max_token_product", str(eff_max_prod)])

    cmd.extend([str(hyp_file), str(gold_file)])

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    start_time = time.perf_counter()
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=effective_timeout,
        check=False,
    )
    elapsed = time.perf_counter() - start_time

    if proc.returncode != 0:
        raise RuntimeError(
            f"m2scorer exited with code {proc.returncode}.\n"
            f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
        )

    scores = parse_m2_stdout(proc.stdout)
    return {
        **scores,
        "beta": beta,
        "mode": mode,
        "timeout_seconds": effective_timeout,
        "max_seconds_per_sentence": eff_sent_sec,
        "max_graph_vertices": eff_max_verts,
        "max_token_product": eff_max_prod,
        "runtime_seconds": elapsed,
        "interpreter": interpreter,
        "script_path": str(script_to_run),
        "used_py3_port": used_py3_port,
        "fallback_note": fallback_note,
        "stdout": proc.stdout,
    }


def _get_package_version(module_name: str) -> str:
    try:
        mod = __import__(module_name)
        return str(getattr(mod, "__version__", "unknown"))
    except ImportError:
        return "not_installed"


def collect_reproducibility_metadata(
    seed: int = 42,
    runtime_seconds: float | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Capture seeds, software versions, GPU info, and timing for experiment logs."""
    gpu_info: dict[str, Any] = {"available": False, "device_name": None, "vram_gb": None}
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu_info = {
                "available": True,
                "device_name": torch.cuda.get_device_name(0),
                "vram_gb": round(props.total_memory / (1024**3), 2),
                "cuda_version": torch.version.cuda,
            }
    except ImportError:
        pass

    metadata: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "libraries": {
            "torch": _get_package_version("torch"),
            "transformers": _get_package_version("transformers"),
            "peft": _get_package_version("peft"),
            "trl": _get_package_version("trl"),
            "bitsandbytes": _get_package_version("bitsandbytes"),
            "datasets": _get_package_version("datasets"),
        },
        "gpu": gpu_info,
        "runtime_seconds": runtime_seconds,
    }
    if extra:
        metadata["extra"] = extra
    return metadata


def _fmt_metric(value: Any, decimals: int = 4) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, (int, float)):
        return f"{value:.{decimals}f}"
    return str(value)


def format_results_markdown(rows: Sequence[dict[str, Any]]) -> str:
    """Format one or more evaluation result payloads into a Markdown summary table."""
    header = (
        "| System | Split | Precision | Recall | F1 | F0.5 | "
        "Token Edit Rate | Modified (%) | Degenerate (%) | Runtime (s) |\n"
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    lines = [header]
    for row in rows:
        m2 = row.get("m2") or {}
        edit = row.get("edit_rate") or {}
        deg = row.get("degenerate") or {}
        meta = row.get("metadata") or {}
        deg_pct = (
            deg["any_degenerate_rate"] * 100.0
            if isinstance(deg.get("any_degenerate_rate"), (int, float))
            else None
        )
        lines.append(
            f"| {row.get('system', 'unknown')} "
            f"| {row.get('split', 'unknown')} "
            f"| {_fmt_metric(m2.get('precision'))} "
            f"| {_fmt_metric(m2.get('recall'))} "
            f"| {_fmt_metric(m2.get('f1'))} "
            f"| {_fmt_metric(m2.get('f0_5'))} "
            f"| {_fmt_metric(edit.get('token_edit_rate'))} "
            f"| {_fmt_metric(edit.get('modified_sentence_pct'), decimals=2)} "
            f"| {_fmt_metric(deg_pct, decimals=2)} "
            f"| {_fmt_metric(meta.get('runtime_seconds'), decimals=2)} |"
        )
    return "\n".join(lines)


def save_evaluation_artifacts(
    output_dir: str | Path,
    run_name: str,
    predictions: Sequence[str],
    metrics_payload: dict[str, Any],
) -> dict[str, Path]:
    """Save plain-text predictions, JSON metrics/metadata, and Markdown summary table."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_path = out_dir / f"{run_name}_predictions.txt"
    json_path = out_dir / f"{run_name}_metrics.json"
    md_path = out_dir / f"{run_name}_summary.md"

    pred_path.write_text("\n".join(predictions) + ("\n" if predictions else ""), encoding="utf-8")
    json_path.write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md_table = format_results_markdown([metrics_payload])
    md_path.write_text(md_table + "\n", encoding="utf-8")

    return {
        "predictions_path": pred_path,
        "metrics_json_path": json_path,
        "summary_md_path": md_path,
    }


def run_no_correction_baseline(
    sources: Sequence[str],
    split: str,
    output_dir: str | Path | None = None,
    norm_config: NormalizationConfig | None = None,
    apply_normalization: bool = False,
    gold_m2_path: str | Path | None = None,
    m2_script_path: str | Path | None = None,
    m2_mode: str = "dev",
    seed: int = 42,
    run_name: str | None = None,
) -> dict[str, Any]:
    """Run the No-Correction Baseline (`output = input`) and log metrics & metadata.

    Args:
        sources: Input source sentences.
        split: Split name (`"dev"` or `"test"`).
        output_dir: Optional directory to write predictions, JSON metrics, and Markdown table.
        norm_config: Normalization config (used only if `apply_normalization=True` or
            when checking degenerate outputs).
        apply_normalization: If `False` (default), predictions equal `sources` verbatim.
        gold_m2_path: Optional gold `.m2` file for M2 scoring.
        m2_script_path: Optional path to `m2scorer.py`.
        m2_mode: `"dev"` or `"test"` mode passed to `run_m2_scorer`.
        seed: Reproducibility seed recorded in metadata.
        run_name: Optional artifact filename prefix.

    Returns:
        Dictionary with `system`, `split`, `predictions`, `edit_rate`, `degenerate`,
        `m2`, `metadata`, and optional `artifacts`.
    """
    start_time = time.perf_counter()
    if apply_normalization:
        predictions = [normalize_text(s, config=norm_config) for s in sources]
        eval_sources = predictions
    else:
        predictions = list(sources)
        eval_sources = list(sources)

    edit_rate = compute_edit_rate(eval_sources, predictions)
    degenerate = detect_degenerate_outputs(predictions, parsed_outputs=predictions, norm_config=norm_config)
    runtime = time.perf_counter() - start_time

    payload: dict[str, Any] = {
        "system": "no_correction_baseline",
        "split": split,
        "num_examples": len(sources),
        "edit_rate": edit_rate,
        "degenerate": degenerate,
        "m2": None,
        "m2_error": None,
        "metadata": collect_reproducibility_metadata(seed=seed, runtime_seconds=runtime),
    }

    effective_run_name = run_name or f"no_correction_{split}"
    if output_dir is not None:
        artifacts = save_evaluation_artifacts(output_dir, effective_run_name, predictions, payload)
        hyp_for_m2 = artifacts["predictions_path"]
    else:
        artifacts = {}
        hyp_for_m2 = None

    if gold_m2_path is not None:
        temp_file: Path | None = None
        if hyp_for_m2 is None:
            import tempfile

            tmp = tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False)
            tmp.write("\n".join(predictions) + ("\n" if predictions else ""))
            tmp.close()
            hyp_for_m2 = Path(tmp.name)
            temp_file = hyp_for_m2

        try:
            payload["m2"] = run_m2_scorer(
                hyp_path=hyp_for_m2,
                gold_m2_path=gold_m2_path,
                m2_script_path=m2_script_path,
                mode=m2_mode,
            )
        except Exception as exc:
            if m2_mode == "test":
                raise
            payload["m2_error"] = str(exc)
        finally:
            if temp_file is not None and temp_file.exists():
                temp_file.unlink()

        if output_dir is not None:
            artifacts = save_evaluation_artifacts(output_dir, effective_run_name, predictions, payload)

    payload["predictions"] = predictions
    payload["artifacts"] = {k: str(v) for k, v in artifacts.items()}
    return payload
