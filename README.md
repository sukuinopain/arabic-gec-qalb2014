# Arabic Grammatical Error Correction (GEC) on QALB-2014

**Project #6 — Arabic Grammatical Error Correction using Decoder-Only LLMs on QALB-2014**  
*Helwan National University · Faculty of Computer Science and Information Technology · Natural Language Processing · Academic Year 2026/2027*

A clean, reproducible PyTorch / HuggingFace pipeline for **Arabic Grammatical Error Correction (GEC)** on the **QALB-2014** shared-task benchmark using a decoder-only causal language model (`Qwen/Qwen2.5-1.5B-Instruct`) adapted via **response-only Supervised Fine-Tuning (SFT) with LoRA in native `torch.bfloat16`** (`18.46M` trainable parameters = `1.18%`).

For full methodology, training dynamics, Bonus B1 error-type analysis (M2 + Official CAMeL-Lab ARETA), Bonus B2 Robustness Track, and qualitative error analysis, see [REPORT.md](REPORT.md).

---

## Headline Experimental Results (Official M2 Scorer, $\beta = 0.5$)

All systems share identical greedy decoding (`do_sample=False`), deterministic text normalization (`apply_normalization=True`), and Arabic/English preamble stripping. The best checkpoint (`checkpoint-1821`, Epoch 3) was selected strictly on `dev` M2 `F0.5` before unlocking `test` (`968` sentences) once under the **Unbounded Official M2 Scorer** (`capped_sentences = 0`, `skipped_sentences = 0`).

| System | Split | Precision | Recall | F1 | F0.5 | Token Edit Rate | Modified (%) | Degenerate (%) | Runtime (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No-Correction Baseline | dev | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.00 | 11.60 | 2.18 |
| Zero-Shot (`Qwen/Qwen2.5-1.5B-Instruct`) | dev | 0.3915 | 0.1887 | 0.2547 | 0.3222 | 0.3119 | 96.95 | 4.92 | 209.56 |
| SFT LoRA — Epoch 1 (`checkpoint-607`) | dev | 0.7846 | 0.6431 | 0.7068 | 0.7515 | 0.3053 | 99.51 | 10.91 | 414.73 |
| SFT LoRA — Epoch 2 (`checkpoint-1214`) | dev | 0.8033 | 0.6376 | 0.7109 | 0.7636 | 0.2958 | 99.61 | 10.82 | 396.23 |
| SFT LoRA — Epoch 3 (`checkpoint-1821`) | dev | 0.7931 | 0.6654 | 0.7237 | 0.7638 | 0.3131 | 99.71 | 10.52 | 403.52 |
| No-Correction Baseline | test | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.00 | 10.33 | 2.08 |
| Zero-Shot (`Qwen/Qwen2.5-1.5B-Instruct`) | test | 0.4057 | 0.1839 | 0.2531 | 0.3268 | 0.3031 | 96.80 | 4.86 | 200.78 |
| **SFT LoRA — Best (`checkpoint-1821`)** | **test** | **0.8076** | **0.6653** | **0.7296** | **0.7745** | **0.3081** | **99.38** | **10.33** | **385.70** |

- **`+0.4477` F0.5 (`+44.77` points)** over the unadapted Zero-Shot baseline on held-out QALB-2014 `test` (`0.3268` → `0.7745`).
- **Strong generalization & zero extra degeneracy:** `test F0.5` (`0.7745`) exceeds `dev F0.5` (`0.7638`), while the `test` degenerate rate (`10.33%`) matches the unmodified No-Correction baseline (`10.33%`; `0` empty, `0` malformed multiline, `0` non-Arabic).

---

## Visual Highlights (Bonus B1 & Bonus B2)

- **Bonus B1 (M2 Edit-Graph + Official CAMeL-Lab ARETA):** 8-category M2 edit-graph alignment sums identically to `0.7745` micro F0.5; Official ARETA (`morphology-db-msa-r13`) achieves **`micro avg F0.5 = 0.7676`** (`F1 = 0.7413`, `weighted avg F0.5 = 0.7775`, repairing `11,548 / 16,467` errors; `+0.5057` F0.5 over Zero-Shot), with near-ceiling orthography/split-merge scores (`OH = 0.9623`, `SP = 0.9577`, `OT = 0.9482`, `OA = 0.8655`, `MG = 0.8625`).
- **Bonus B2 (Robustness Track):** Strong resilience across high-error-density inputs (`25–35%`: `0.7895`, `>35%`: `0.7827`), steady length scaling (`<=40`: `0.8390`, `41–70`: `0.7743`, `71–100`: `0.7293`), and **`84.1%–89.1%`** F0.5 retention across 5 unseen-error stress perturbations (`n = 100`, Clean Baseline `0.7729`), plus a deterministic **Pre-Normalization** fix for diacritics and tatweel.

![Bonus B1 — M2 Error-Type Comparison](outputs/bonus_b1_error_type_comparison.png)

![Bonus B1 — Official CAMeL-Lab ARETA Comparison](outputs/bonus_b1_areta_comparison.png)

![Bonus B2 — Robustness Analysis](outputs/bonus_b2_robustness_plots.png)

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
│   ├── parser.py          # Deterministic normalization, preamble/bullet stripping, punctuation-safe loop caps
│   ├── generation.py      # Length-bucketed greedy decoding with 2.2x Arabic subword token heuristic
│   ├── hf_compat.py       # Transformers v4/v5 compatibility (warmup_steps, eval_strategy, processing_class, dtype)
│   ├── metrics.py         # Token Levenshtein edit rate, unbounded test M2 wrapper, No-Correction baseline, logging
│   └── m2scorer_py3/      # Verified Python 3 port of official NUS/QALB M2 scorer
│       ├── __init__.py
│       ├── m2scorer.py
│       ├── levenshtein.py
│       └── util.py
├── notebooks/
│   ├── 01_data_check_and_baselines.ipynb  # Drive mount, split checks, No-Correction & Zero-Shot baselines
│   └── 02_sft_lora_train.ipynb            # Native bf16 LoRA SFT, dev selection, test eval, B1/B2 & 2-tab Gradio demo
├── tests/
│   └── test_pipeline.py   # 20 pytest unit tests on synthetic Arabic fixtures
└── outputs/               # Tracked verified metrics JSONs, summaries, ARETA TSVs, and 300 DPI plots (predictions gitignored)
    ├── *_metrics.json / *_summary.md
    ├── bonus_b1_m2_error_types.{md,json}
    ├── bonus_b1_areta_official.{md,json} & areta_*_test.tsv
    ├── bonus_b2_robustness.{md,json}
    ├── bonus_b1_error_type_comparison.png
    ├── bonus_b1_areta_comparison.png
    └── bonus_b2_robustness_plots.png
```

---

## Configuration & Modeling Summary

All hyperparameters and defaults are defined in `src/config.py` and `notebooks/02_sft_lora_train.ipynb`:

- **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (1.5B decoder-only causal LM, Apache 2.0 license; plain Arabic text generated directly from the LM head).
- **LoRA & SFT Setup (NVIDIA L4 `22.03 GB` VRAM, native `torch.bfloat16` without quantization):**
  - `18,464,768` trainable parameters / `1,562,179,072` total (`18.46M` = `1.18%`), `16.59 GB` peak VRAM
  - `r = 16`, `lora_alpha = 32`, `lora_dropout = 0.05`
  - `target_modules = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")`
  - Response-only cross-entropy loss (`ResponseOnlyDataCollator` masks prompt and padding tokens with `-100`)
  - `max_seq_length = 1024`, `length_policy = "filter"`, `seed = 42`
  - `num_train_epochs = 3` (`1,821` steps across `19,411` training examples), effective batch size `32` (`per_device_train_batch_size = 8`, `gradient_accumulation_steps = 4`), `learning_rate = 2e-4`, cosine schedule with `warmup_steps = 91`, `weight_decay = 0.01`, `optim = "adamw_torch_fused"`
- **Deterministic Decoding (`DecodingConfig`, `src/generation.py`):**
  - Greedy decoding (`do_sample=False`), `repetition_penalty=1.0`, `no_repeat_ngram_size=0`
  - Input-bounded generation cap using a `2.2 × word_count` Arabic token estimate: `min(256, max(32, int(src_tok * 1.5) + 24))` + deterministic `\n\n` paragraph splitting, preamble stripping, punctuation-safe repetition-loop truncation, and word-ratio capping in `src/parser.py`
- **Normalization (`NormalizationConfig`):**
  - Unicode NFC, zero-width character stripping (`strip_zero_width=True`), whitespace normalization (`normalize_whitespace=True`), with orthographic/punctuation flags (`normalize_alef`, `normalize_alef_maksura`, `normalize_teh_marbuta`, `strip_diacritics`, `strip_tatweel`, `normalize_punctuation`, `strip_punctuation`) all `False` during benchmark evaluation so exact M2 scoring is preserved identically across systems.

---

## Quickstart & Reproducibility

### 1. Local Environment & Unit Tests
The unit test suite uses small synthetic Arabic fixtures and runs on CPU with no GPU or QALB-2014 dataset files required:

```bash
pip install -r requirements.txt
pytest tests/test_pipeline.py -v
```

All **20** unit tests verify `.sent`/`.cor`/`.m2` loading, corpus ID & `"S "` stripping (while preserving leading numbers), split-count and zero-leakage guards, response-only `-100` masking, normalization, preamble/list-prefix handling, punctuation-safe repetition-loop capping, token edit rate, `merge_graph` edge deduplication, skipped-sentence recall accounting, unbounded test M2 defaults, `transformers` v4/v5 compatibility helpers, and notebook JSON validity.

### 2. Running on Google Colab & Live Demo
1. Place your licensed QALB-2014 files on Google Drive under `/content/drive/MyDrive/qalb2014/data/2014/{train,dev,test}/` following official naming (`QALB-2014-L1-{Train,Dev,Test}.{sent,cor,m2}`).
2. Run **`notebooks/01_data_check_and_baselines.ipynb`**:
   - Mounts Google Drive and clones/pulls this repository into `/content/arabic-gec-qalb2014` (stripping any GitHub PAT from `origin` immediately in `finally`).
   - Verifies exact split counts (`train = 19,411`, `dev = 1,017`, `test = 968`), evaluates No-Correction and Zero-Shot baselines on `dev` and guarded `test` using the bundled Python 3 M2 scorer (`src/m2scorer_py3/m2scorer.py`), and saves metrics/summaries to `outputs/`.
3. Run **`notebooks/02_sft_lora_train.ipynb`** (NVIDIA L4 GPU recommended):
   - Fine-tunes `Qwen/Qwen2.5-1.5B-Instruct` with native `bfloat16` LoRA (`16.59 GB` peak VRAM, ~3h 43m for 3 epochs), evaluates all epoch checkpoints on `dev` only, selects `checkpoint-1821` by `dev F0.5` (`0.7638`), and unlocks `test` once for final unbounded M2 evaluation (`0.7745`).
   - Runs **Bonus B1** (8-category M2 + Official CAMeL-Lab ARETA), **Bonus B2** (Robustness Track: length, error density, and synthetic unseen-error stress tests), and launches the **standalone 2-tab Gradio defense demo** (Cell 14: Tab 1 dynamic QALB-2014 Test Zero-Shot vs. SFT + live B1 edit classifier & RTL diff; Tab 2 live B2 unseen-error stress lab comparing raw SFT vs. SFT + deterministic Pre-Normalization fix).

---

## Compliance, Data Safety & Disclosures

- **License & Redistribution:** QALB-2014 shared-task access terms are respected. `.gitignore` strictly excludes `data/`, `m2Scripts/`, `QALB-*/`, `*.zip`, `*.m2`, `*.sent`, `*.cor`, `*.column`, `outputs/*_predictions.txt`, `checkpoints/`, `.venv/`, and `__pycache__/`. Only verified aggregate metrics, ARETA TSVs, summaries, and plots (`outputs/*.{png,md,json,tsv}`) are tracked; no raw QALB split files, full hypothesis predictions, or model weights are committed.
- **Zero-Leakage Enforcement:** `load_qalb_split("test", ...)` raises a `ValueError` unless `allow_test=True`, and `ALLOW_TEST_EVAL` remains `False` throughout development and checkpoint selection.
- **Shared-Task Setting Departure:** The original QALB-2014 shared task restricted participants strictly to QALB-2014 training data; using a pretrained LLM (`Qwen/Qwen2.5-1.5B-Instruct`) departs from that closed-data setting.
- **Data Contamination Disclosure:** Because QALB-2014 is a public benchmark, pretrained LLMs may have encountered portions of it during pretraining. However, the unadapted zero-shot baseline scored only `F0.5 = 0.3268` on `test` (`0.3222` on `dev`), demonstrating that pretraining memorization does not account for the post-SFT gain (`+0.4477` to `0.7745`).
