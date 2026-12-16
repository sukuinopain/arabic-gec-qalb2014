# Arabic Grammatical Error Correction (GEC) on QALB-2014

Reproducible coursework codebase for **Arabic Grammatical Error Correction (GEC)** on the **QALB-2014** dataset using Decoder-Only Large Language Models (`Qwen/Qwen2.5-1.5B-Instruct` by default) with **LoRA / QLoRA** Supervised Fine-Tuning (SFT).

---

## License & Data Safety

- The QALB-2014 dataset and official `m2Scripts` are **never committed** to this repository.
- `.gitignore` strictly excludes `data/`, `m2Scripts/`, `QALB-*/`, `*.zip`, `*.m2`, `*.sent`, `*.cor`, `*.column`, `outputs/`, `checkpoints/`, `.venv/`, and `__pycache__/`.
- Store the dataset on Google Drive (default expected root: `/content/drive/MyDrive/qalb2014/`) when running on Google Colab.

---

## Repository Structure

```text
.
├── .gitignore
├── requirements.txt
├── README.md
├── src/
│   ├── __init__.py
│   ├── config.py          # Central dataclasses (seeds, model, decoding, normalization, LoRA, paths)
│   ├── data_utils.py      # QALB-2014 loaders, ID stripping, zero-leakage guard, prompts, response-only masking
│   ├── parser.py          # Deterministic text normalization, output parser, degenerate output detector
│   └── metrics.py         # Token Levenshtein edit rate, M2 scorer wrapper, No-Correction baseline, logging
├── notebooks/
│   ├── 01_data_check_and_baselines.ipynb   # Drive mount, split verification, No-Correction & Zero-Shot baselines
│   └── 02_sft_lora_train.ipynb             # QLoRA SFT (response-only loss), dev checkpoint selection, test eval
├── tests/
│   └── test_pipeline.py   # Pytest unit tests using synthetic Arabic fixtures
└── outputs/               # Gitignored local/Colab outputs directory
```

---

## Official QALB-2014 Splits & Zero-Leakage Policy

Expected line counts enforced by `src/data_utils.py`:
- `train` (`QALB-2014-L1-Train.{sent,cor,m2}`): **19,411** sentences
- `dev` (`QALB-2014-L1-Dev.{sent,cor,m2}`): **1,017** sentences
- `test` (`QALB-2014-L1-Test.{sent,cor,m2}`): **968** sentences

**Zero-Leakage Guard**: `load_qalb_split("test", ...)` raises a `ValueError` unless `allow_test=True` is explicitly passed in final evaluation routines. All prompt tuning, checkpoint selection, and hyperparameter decisions use `dev` only.

---

## Prompt Format & Context-Length Policy

Each example uses a deterministic chat format (`SYSTEM_INSTRUCTION` + `USER_PROMPT_TEMPLATE` in `src/data_utils.py`):

- **System instruction**: Instructs the model in English and Arabic to correct spelling, grammar, and punctuation errors in Modern Standard Arabic while preserving the original meaning and outputting **only** the corrected Arabic sentence with no explanations, markdown, or quotes.
- **User message**:
  ```text
  صحح الأخطاء الإملائية والنحوية وعلامات الترقيم في الجملة التالية واكتب الجملة المصححة فقط:
  <erroneous Arabic sentence>
  ```
- **Target**: The corrected Arabic sentence only, as plain text.
- **Context-Length Policy**: `check_and_filter_context_length(..., max_seq_length=1024, max_new_tokens=256, policy="filter")` checks every sample before training or evaluation and drops (or truncates if `policy="truncate"`) examples exceeding the context window.

---

## Normalization & Output Parsing Rules

All systems (No-Correction, Zero-Shot, and SFT LoRA) pass through the same deterministic functions in `src/parser.py`:

1. **`normalize_text`**:
   - Unicode NFC normalization.
   - Removes zero-width characters (`\u200b`–`\u200f`, `\u202a`–`\u202e`, `\ufeff`) when `strip_zero_width=True`.
   - Collapses tabs, newlines, and repeated whitespace into single spaces when `normalize_whitespace=True`.
   - Optional flags (disabled by default for exact evaluation, configurable in `NormalizationConfig`): Alef normalization (`أ إ آ ٱ → ا`), Alef Maksura (`ى → ي`), Teh Marbuta (`ة → ه`), diacritic/tatweel removal, and Arabic punctuation normalization/stripping.
2. **`parse_model_output`**:
   - Strips `<think>...</think>` reasoning blocks and Markdown code fences.
   - Drops conversational intro lines (e.g., `"Here is the corrected sentence:"`, `"الجملة المصححة:"`) and inline prefixes/bullets.
   - Removes matching outer quotes (`"`, `'`, `«»`, `“”`) and normalizes to a single line.
3. **`detect_degenerate_outputs`**:
   - Tracks rates for `empty`, `malformed_multiline`, `repetitive` (repeated token n-grams or consecutive tokens), and `non_arabic` outputs.

---

## M2 Evaluation Notes (Precision, Recall, F1, F0.5)

- **Primary metric**: `F0.5` (via `m2scorer.py --beta 0.5`), alongside `Precision`, `Recall`, `F1`, token-level Levenshtein **Edit Rate**, and **% Modified Sentences**.
- **Python 2 vs Python 3 Compatibility**: The official QALB `m2Scripts/m2scorer.py` uses Python 2 syntax (`print >> sys.stderr`, `.iteritems()`). `src/metrics.py` inspects the script with `check_m2_scorer_compatibility(...)` and selects `python2` when available, or provides a clear error message if only Python 3 is installed. On Colab, either install `python2` / use a Python-3-compatible `m2scorer.py` port, or run dev evaluation with `mode="dev"` (default 180s timeout) and final test evaluation with `mode="test"` (no timeout).

---

## Running on Google Colab

1. Upload your QALB-2014 directory to Google Drive (e.g., `/content/drive/MyDrive/qalb2014/data/2014/{train,dev,test}/` and `/content/drive/MyDrive/qalb2014/m2Scripts/`).
2. Open `notebooks/01_data_check_and_baselines.ipynb` in Colab (GPU runtime recommended):
   - Mounts Drive, verifies split sizes (`19411` / `1017` / `968`), runs the **No-Correction Baseline** and **Zero-Shot Baseline** on `dev`, and saves predictions, JSON metrics, and Markdown tables to Drive.
3. Open `notebooks/02_sft_lora_train.ipynb` in Colab (T4 / L4 / A100 GPU):
   - Runs 4-bit QLoRA SFT on `Qwen/Qwen2.5-1.5B-Instruct` with **loss computed strictly on corrected response tokens** (`-100` prompt masking), evaluates saved checkpoints on `dev` only, selects the best checkpoint by `dev F0.5`, and includes a guarded final `test` evaluation cell (`ALLOW_TEST_EVAL = True`).

---

## Running Local Unit Tests

Unit tests use small synthetic Arabic fixtures and require only Python and `pytest` (no GPU or QALB dataset files needed):

```bash
pytest tests/test_pipeline.py -v
```
