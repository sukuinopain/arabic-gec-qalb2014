# Arabic Grammatical Error Correction (GEC) on QALB-2014

**Project #6 — Arabic Grammatical Error Correction using Decoder-Only LLMs on QALB-2014**  
*Helwan National University · Faculty of Computer Science and Information Technology · Natural Language Processing · Academic Year 2026/2027*

A clean, reproducible PyTorch / HuggingFace pipeline for **Arabic Grammatical Error Correction (GEC)** on the **QALB-2014** shared-task benchmark using a decoder-only causal language model (`Qwen/Qwen2.5-1.5B-Instruct`) adapted via **response-only Supervised Fine-Tuning (SFT) with LoRA**.

For full methodology, training dynamics, error-type breakdowns (Bonus B1), length/error-density robustness (Bonus B2), and qualitative error analysis, see [REPORT.md](REPORT.md).

---

## Headline Experimental Results (Official M2 Scorer, $\beta = 0.5$)

All systems share identical greedy decoding (`do_sample=False`), deterministic text normalization, and Arabic/English preamble stripping. The best checkpoint (`checkpoint-1821`, Epoch 3) was selected strictly on `dev` `F0.5` before unlocking `test` once for final reporting.

| System | Split | Precision | Recall | F1 | F0.5 | Token Edit Rate | Degenerate (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No-Correction Baseline | dev | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 11.60 |
| Zero-Shot (`Qwen/Qwen2.5-1.5B-Instruct`) | dev | 0.3945 | 0.1885 | 0.2551 | 0.3238 | 0.3133 | 4.82 |
| SFT LoRA — Epoch 1 (`checkpoint-607`) | dev | 0.7811 | 0.6334 | 0.6995 | 0.7463 | 0.3170 | 10.82 |
| SFT LoRA — Epoch 2 (`checkpoint-1214`) | dev | 0.8000 | 0.6282 | 0.7038 | 0.7585 | 0.3080 | 10.82 |
| SFT LoRA — Epoch 3 (`checkpoint-1821`) | dev | 0.7901 | 0.6552 | 0.7164 | 0.7588 | 0.3249 | 10.52 |
| No-Correction Baseline | test | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 10.33 |
| Zero-Shot (`Qwen/Qwen2.5-1.5B-Instruct`) | test | 0.3478 | 0.1287 | 0.1879 | 0.2595 | 0.3330 | 5.06 |
| **SFT LoRA — Best (`checkpoint-1821`)** | **test** | **0.8058** | **0.6613** | **0.7264** | **0.7720** | **0.3200** | **10.33** |

- **+51.25 F0.5 points** over the unadapted Zero-Shot baseline on held-out QALB-2014 `test` (`0.2595` → `0.7720`).
- **Strong generalization**: `test F0.5` (`0.7720`) exceeds `dev F0.5` (`0.7588`), while the `test` degenerate rate (`10.33%`) matches the unmodified No-Correction baseline (`10.33%`).

---

## Repository Structure

```text
.
├── .gitignore
├── requirements.txt
├── README.md
├── REPORT.md
├── src/
│   ├── __init__.py
│   ├── config.py          # Central dataclasses (seed, model, decoding, normalization, LoRA, Drive paths)
│   ├── data_utils.py      # QALB-2014 loaders, ID & "S " stripping, zero-leakage guard, prompts, -100 masking
│   ├── parser.py          # Deterministic normalization, Arabic/English preamble stripping, degeneracy & loop caps
│   ├── generation.py      # Length-bucketed greedy decoding with input-bounded max_new_tokens
│   ├── hf_compat.py       # Transformers v4/v5 compatibility (warmup_steps, eval_strategy, processing_class, dtype)
│   ├── metrics.py         # Token Levenshtein edit rate, M2 scorer wrapper, No-Correction baseline, JSON/MD logging
│   └── m2scorer_py3/      # Python 3 port of official NUS/QALB M2 scorer with per-sentence time/graph bounds
│       ├── __init__.py
│       ├── m2scorer.py
│       ├── levenshtein.py
│       └── util.py
├── notebooks/
│   ├── 01_data_check_and_baselines.ipynb  # Drive mount, split checks, No-Correction & Zero-Shot baselines
│   └── 02_sft_lora_train.ipynb            # Response-only LoRA SFT (L4 bf16 / T4 QLoRA), dev selection, test eval
├── tests/
│   └── test_pipeline.py   # 16 pytest unit tests on synthetic Arabic fixtures
└── outputs/               # Gitignored local/Colab evaluation artifacts
```

---

## Configuration & Modeling Summary

All hyperparameters and defaults are defined in `src/config.py` and `notebooks/02_sft_lora_train.ipynb`:

- **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (1.5B decoder-only causal LM, Apache 2.0 license; plain Arabic text generated directly from the LM head).
- **LoRA & SFT Setup (NVIDIA L4 24GB `torch.bfloat16`; auto-falls back to 4-bit NF4 QLoRA on <20GB GPUs):**
  - `r = 16`, `lora_alpha = 32`, `lora_dropout = 0.05`
  - `target_modules = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")`
  - Response-only cross-entropy loss (`ResponseOnlyDataCollator` masks prompt and padding tokens with `-100`)
  - `max_seq_length = 1024`, `length_policy = "filter"`, `seed = 42`
  - `num_train_epochs = 3` (`1,821` steps across `19,411` training examples), effective batch size `32` (`per_device_train_batch_size = 8`, `gradient_accumulation_steps = 4`), `learning_rate = 2e-4`, cosine schedule with `warmup_steps = 91`, `weight_decay = 0.01`, `optim = "adamw_torch_fused"`
- **Deterministic Decoding (`DecodingConfig`):**
  - Greedy decoding (`do_sample=False`), `repetition_penalty=1.0`, `no_repeat_ngram_size=0`, `stop_sequences=("\n\n",)`
  - Input-bounded generation cap: `min(256, max(32, int(src_len * 1.5) + 24))` + post-generation repetition-loop truncation and word-ratio capping (`src/parser.py`)
- **Normalization (`NormalizationConfig`):**
  - Unicode NFC, zero-width character stripping (`strip_zero_width=True`), whitespace normalization (`normalize_whitespace=True`), with orthographic/punctuation flags (`normalize_alef`, `normalize_alef_maksura`, `normalize_teh_marbuta`, `strip_diacritics`, `strip_tatweel`, `normalize_punctuation`, `strip_punctuation`) all `False` by default so exact M2 evaluation is preserved identically across systems.

---

## Quickstart & Reproducibility

### 1. Local Environment & Unit Tests
The unit test suite uses small synthetic Arabic fixtures and runs on CPU with no GPU or QALB-2014 dataset files required:

```bash
pip install -r requirements.txt
pytest tests/test_pipeline.py -v
```

All 16 tests verify `.sent`/`.cor`/`.m2` loading, `aj_...` / `S ` ID stripping, split-count and zero-leakage guards, response-only `-100` masking, normalization and preamble stripping, repetition-loop capping, token edit rate, `transformers` v4/v5 compatibility helpers, and end-to-end Python 3 M2 scoring.

### 2. Running on Google Colab
1. Place your licensed QALB-2014 files on Google Drive under `/content/drive/MyDrive/qalb2014/data/2014/{train,dev,test}/` following official naming (`QALB-2014-L1-{Train,Dev,Test}.{sent,cor,m2}`).
2. Run **`notebooks/01_data_check_and_baselines.ipynb`**:
   - Cell 1 mounts Google Drive and clones/pulls this repository into `/content/arabic-gec-qalb2014` (stripping any GitHub PAT from `origin` immediately in `finally`).
   - Verifies exact split counts (`train = 19,411`, `dev = 1,017`, `test = 968`), evaluates the No-Correction and Zero-Shot baselines on `dev` using the bundled Python 3 M2 scorer (`src/m2scorer_py3/m2scorer.py`), and saves predictions, JSON metrics, and Markdown summaries to Drive.
3. Run **`notebooks/02_sft_lora_train.ipynb`** (NVIDIA L4 GPU recommended):
   - Fine-tunes `Qwen/Qwen2.5-1.5B-Instruct` with LoRA in `bfloat16` (`16.59 GB` peak VRAM, ~3h 43m for 3 epochs), evaluates all epoch checkpoints on `dev` only, selects `checkpoint-1821` by `dev F0.5`, and leaves `ALLOW_TEST_EVAL = False` until final test evaluation.

---

## Compliance, Data Safety & Disclosures

- **License & Redistribution:** QALB-2014 shared-task access terms are respected. `.gitignore` strictly excludes `data/`, `m2Scripts/`, `QALB-*/`, `*.zip`, `*.m2`, `*.sent`, `*.cor`, `*.column`, `outputs/`, `checkpoints/`, `.venv/`, and `__pycache__/`. No dataset files or checkpoints are committed.
- **Zero-Leakage Enforcement:** `load_qalb_split("test", ...)` raises a `ValueError` unless `allow_test=True`, and `ALLOW_TEST_EVAL` remains `False` throughout development and checkpoint selection.
- **Shared-Task Setting Departure:** The original QALB-2014 shared task restricted participants strictly to QALB-2014 training data; using a pretrained LLM (`Qwen/Qwen2.5-1.5B-Instruct`) departs from that closed-data setting.
- **Data Contamination Disclosure:** Because QALB-2014 is a public benchmark, pretrained LLMs may have encountered portions of it during pretraining. However, the unadapted zero-shot baseline scored only `F0.5 = 0.2595` on `test` (`0.3238` on `dev`), demonstrating that pretraining memorization does not account for the post-SFT gain (`0.7720`).
