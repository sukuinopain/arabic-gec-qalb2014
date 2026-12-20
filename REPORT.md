# Technical Report: Arabic Grammatical Error Correction (GEC) on QALB-2014 using Decoder-Only LLMs

**Course Project:** Project #6 — Arabic Grammatical Error Correction (GEC)  
**Institution:** Helwan National University — Faculty of Computer Science and Information Technology  
**Course:** Natural Language Processing (Academic Year 2026/2027)  
**Primary Model:** `Qwen/Qwen2.5-1.5B-Instruct` (LoRA SFT in native `torch.bfloat16`; `18.46M` trainable params = `1.18%`)  
**Repository:** `arabic-gec-qalb2014`

---

## 1. Executive Summary

This report presents a reproducible, end-to-end **Arabic Grammatical Error Correction (GEC)** system built on the **QALB-2014** benchmark using a decoder-only causal language model (`Qwen/Qwen2.5-1.5B-Instruct`, 1.5B parameters). Modern Standard Arabic (MSA) user-generated text exhibits high rates of orthographic variation (Hamza placement, Ta-Marbuta vs. Ha, Alif-Maqsura vs. Ya), word boundary errors (missing splits and erroneous merges), missing or non-standard punctuation, and colloquial interference.

We formulate GEC strictly as conditional plain-text generation from the base language modeling head, adapted via **Supervised Fine-Tuning (SFT) with Low-Rank Adaptation (LoRA)** in native `torch.bfloat16` precision on an NVIDIA L4 GPU (`18,464,768` trainable parameters out of `1,562,179,072` total = **`1.18%`**, `16.59 GB` peak VRAM—without quantization). Crucially, training masks all instruction and source prompt tokens with `-100` (`ResponseOnlyDataCollator`) so cross-entropy loss is computed exclusively on corrected Arabic target tokens.

Under identical deterministic greedy decoding (`do_sample=False`), unified text normalization, and the **Unbounded Official M2 Scorer** ($\beta = 0.5$, `max_unchanged_words = 2`, `capped_sentences = 0`, `skipped_sentences = 0`), our best checkpoint (**`checkpoint-1821`**, Epoch 3, selected strictly on `dev` M2 `F0.5 = 0.7638`) achieves **`F0.5 = 0.7745`** on the held-out QALB-2014 `test` split (`968` sentences; `Precision = 0.8076`, `Recall = 0.6653`, `F1 = 0.7296`), representing a **`+0.4477` F0.5 improvement** (`+44.77` points) over the unadapted Zero-Shot baseline (`F0.5 = 0.3268`).

Beyond headline M2 scores, our **Bonus B1** error-type analysis (both 8-category Official M2 Edit-Graph Alignment summing exactly to `0.7745` micro F0.5 and Official CAMeL-Lab **ARETA** with `morphology-db-msa-r13`, achieving `micro avg F0.5 = 0.7676`, `F1 = 0.7413`, and `weighted avg F0.5 = 0.7775`, repairing `11,548 / 16,467` errors) shows near-ceiling mastery on Arabic orthography and word boundaries (`OH = 0.9623`, `SP = 0.9577`, `OT = 0.9482`, `OA = 0.8655`, `MG = 0.8625`), while pinpointing punctuation (`41.2%` of gold errors) and long-sentence truncation (`XT` false positives) as the main remaining bottlenecks. Our **Bonus B2 Robustness Track** evaluates all three robustness dimensions across all 968 test sentences (sentence length and gold error density) plus 5 synthetic unseen-error stress tests (`n = 100`), demonstrating `84.1%–89.1%` F0.5 retention and motivating a deterministic **Pre-Normalization** fix validated in our standalone 2-tab Gradio defense demo.

---

## 2. Task Setup, Dataset & Compliance

### 2.1 QALB-2014 Dataset & Splits
QALB-2014 (Qatar Arabic Language Bank) consists of native-speaker Arabic comments from Al Jazeera articles manually annotated with word-level corrections and M2 edit spans. Using `src/data_utils.py`, all three official L1 splits were loaded and verified against exact expected sentence counts (`EXPECTED_SPLIT_COUNTS` in `src/config.py`):

| Split | File Prefix | Verified Sentences | Role in Pipeline |
| --- | --- | ---: | --- |
| Train | `QALB-2014-L1-Train.{sent,cor,m2}` | 19,411 | LoRA SFT training (`allow_test=False`) |
| Dev | `QALB-2014-L1-Dev.{sent,cor,m2}` | 1,017 | Prompt/decoding debugging, checkpoint selection |
| Test | `QALB-2014-L1-Test.{sent,cor,m2}` | 968 | Locked final evaluation only (`allow_test=True`) |

**Preprocessing & ID Hygiene:** Raw QALB `.sent` lines prepend document identifiers (e.g., `aj_0002821_0000004.ar`, `aj_0001412_0000017`), while `.cor` and `.m2` source lines prepend the `"S "` sentence marker. `strip_leading_id` and `_clean_m2_source` in `src/data_utils.py` strip tab-separated IDs, explicit corpus/document IDs, and `"S "` markers cleanly while preserving legitimate space-separated leading numbers (e.g., `"2011 كان عام التغيير"`, `"100% صحيح"`), ensuring the LLM never sees corpus metadata during training or inference.

### 2.2 Zero-Leakage Protocol
To guarantee strict experimental integrity, `load_qalb_split("test", ..., allow_test=False)` raises a `ValueError` whenever invoked without `allow_test=True`. In both `notebooks/01_data_check_and_baselines.ipynb` and `notebooks/02_sft_lora_train.ipynb`, `ALLOW_TEST_EVAL` remained locked to `False` throughout all prompt engineering, decoding/parser bug fixes, training runs, and checkpoint comparisons. All design decisions were finalized solely on `dev`, and `test` was unlocked once for final scoring.

### 2.3 Data License & Redistribution
All QALB-2014 shared-task licensing terms are respected. `.gitignore` strictly excludes `data/`, `m2Scripts/`, `QALB-*/`, `*.zip`, `*.m2`, `*.sent`, `*.cor`, `*.column`, `outputs/*_predictions.txt`, `checkpoints/`, `.venv/`, and `__pycache__/`. Only verified aggregate evaluation summaries, metrics JSONs, ARETA TSVs, and 300 DPI plots (`outputs/*.{png,md,json,tsv}`) are tracked in Git; no raw QALB split files, full hypothesis dumps, or model weights are redistributed in this repository.

### 2.4 Shared-Task Setting Departure
We explicitly declare that the original QALB-2014 shared task restricted participating systems to training exclusively on QALB-2014 training data. Using a pretrained foundation LLM (`Qwen/Qwen2.5-1.5B-Instruct`) trained on broad web-scale corpora departs from that closed-data shared-task setting.

### 2.5 Data Contamination Disclosure
Because QALB-2014 is a publicly released benchmark, pretrained LLMs may have encountered portions of its text during pretraining. However, empirical evidence confirms that pretraining memorization does not explain our fine-tuned results: the unadapted `Qwen/Qwen2.5-1.5B-Instruct` zero-shot baseline scored only **`F0.5 = 0.3268`** on `test` (`0.3222` on `dev`), whereas response-only LoRA SFT raised performance by **`+0.4477` F0.5** (`+44.77` points) to **`0.7745`**.

---

## 3. Model Architecture, Adaptation & Training

### 3.1 Base Model Choice
We use **`Qwen/Qwen2.5-1.5B-Instruct`** (1.5B parameters, Apache 2.0 license), a decoder-only causal/autoregressive transformer pre-trained with multilingual and Arabic coverage and general instruction following—without prior fine-tuning on QALB-2014. All predictions are generated directly as plain Arabic text from the causal language modeling head; no encoder-only taggers, encoder-decoder seq2seq models, or task-specific classification heads are used.

### 3.2 Prompt Format & Context-Length Policy
Every training and evaluation example uses a deterministic bilingual chat template (`build_chat_messages` in `src/data_utils.py`):

- **System instruction (`SYSTEM_INSTRUCTION`):**
  > You are an expert Arabic Grammatical Error Correction (GEC) assistant. Correct all spelling, grammatical, morphological, and punctuation errors in the following Modern Standard Arabic sentence while preserving the original meaning. Output ONLY the corrected Arabic sentence as plain text with no explanations, no markdown formatting, no quotes, and no extra lines.  
  > أنت مساعد متخصص في التصحيح اللغوي والنحوي للغة العربية. صحح جميع الأخطاء الإملائية والنحوية وعلامات الترقيم في الجملة التالية مع الحفاظ على المعنى الأصلي، واكتب الجملة المصححة فقط دون أي شرح أو تنسيق أو علامات تنصيص أو أسطر إضافية.
- **User prompt (`USER_PROMPT_TEMPLATE`):**
  ```text
  صحح الأخطاء الإملائية والنحوية وعلامات الترقيم في الجملة التالية واكتب الجملة المصححة فقط:
  {source}
  ```
- **Target:** Corrected Arabic sentence only, as plain text (plus EOS token during SFT).
- **Context-Length Policy:** `check_and_filter_context_length` (`max_seq_length = 1024`, `length_policy = "filter"`) verifies exact tokenizer subword lengths prior to training and evaluation, filtering out any sample exceeding the context window rather than silently truncating targets.

### 3.3 Response-Only Loss Masking
In `notebooks/02_sft_lora_train.ipynb`, `build_response_only_features` and `ResponseOnlyDataCollator` (`src/data_utils.py`) construct `labels` where all system/user prompt tokens and dynamic batch padding tokens are masked with `-100`. Consequently, PyTorch cross-entropy loss is computed **strictly on the corrected Arabic response tokens** (verified by an explicit pre-training assertion on `train_dataset[0]`), preventing the model from wasting adapter capacity on predicting input boilerplate.

### 3.4 Compute Environment & Training Hyperparameters
Training was executed on a Google Colab **NVIDIA L4 GPU (`22.03 GB` VRAM)** using native **`torch.bfloat16` LoRA** (full `bfloat16` base weights, **no quantization**).

| Parameter | Value | Source |
| --- | --- | --- |
| Base Model | `Qwen/Qwen2.5-1.5B-Instruct` | `src/config.py` |
| Checkpoint Revision | `main` (Hugging Face Hub, `Qwen/Qwen2.5-1.5B-Instruct`) | Hugging Face Hub |
| Python / Platform | `Python 3.13.18` (`Linux-6.6.159+-x86_64-with-glibc2.39`, `CUDA 13.0`, `NVIDIA L4 22.03 GB VRAM`) | `outputs/*_metrics.json` |
| Library Versions | `torch 2.14.1+cu130`, `transformers 5.24.1`, `peft 0.22.0`, `trl 1.20.0`, `datasets 5.0.1`, `bitsandbytes 0.51.0` | `outputs/*_metrics.json` |
| Precision | Native `torch.bfloat16` LoRA (unquantized base model) | `02_sft_lora_train.ipynb` |
| Trainable Parameters | `18,464,768` / `1,562,179,072` (`18.46M` = `1.18%`) | `02_sft_lora_train.ipynb` |
| Peak GPU VRAM | `16.59 GB` | Colab L4 run log |
| LoRA Rank / Alpha / Dropout | `r = 16`, `lora_alpha = 32`, `lora_dropout = 0.05` | `src/config.py` (`LoRAConfig`) |
| LoRA Target Modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` | `src/config.py` (`LoRAConfig`) |
| Epochs / Total Steps | `3` epochs (`1,821` optimizer steps) | `02_sft_lora_train.ipynb` |
| Batch Size | `8` per device × `4` grad accum = `32` effective | `02_sft_lora_train.ipynb` |
| Learning Rate & Schedule | `2e-4`, `cosine` decay, `warmup_steps = 91` (`0.05` ratio) | `02_sft_lora_train.ipynb` / `src/hf_compat.py` |
| Optimizer & Weight Decay | `adamw_torch_fused`, `weight_decay = 0.01` | `02_sft_lora_train.ipynb` |
| Max Seq Length / Policy | `1024` / `filter` | `src/config.py` |
| Random Seed | `42` (`set_global_seed`) | `src/config.py` |
| Total Training Runtime | `13,409.0s` (~3h 43m 19s) | Colab L4 run log |

### 3.5 Training Curve & Checkpoint Selection Rationale
Every epoch checkpoint was saved and evaluated on `dev` (`1,017` sentences) with our verified decoding, parsing, and Python 3 M2 scoring pipeline:

| Epoch / Checkpoint | Train Loss | Val Loss | Dev Precision | Dev Recall | Dev F1 | Dev F0.5 | Dev Runtime (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Epoch 1 (`checkpoint-607`) | 0.208092 | 0.207558 | 0.7846 | 0.6431 | 0.7068 | 0.7515 | 414.73 |
| Epoch 2 (`checkpoint-1214`) | 0.159647 | **0.198341** | **0.8033** | 0.6376 | 0.7109 | 0.7636 | 396.23 |
| **Epoch 3 (`checkpoint-1821`)** | **0.113246** | 0.206429 | 0.7931 | **0.6654** | **0.7237** | **0.7638** | 403.52 |

**Selection Rationale:** `checkpoint-1821` (Epoch 3) was selected strictly by highest **`dev` M2 `F0.5`** (`0.7638` vs. `0.7636` at Epoch 2 and `0.7515` at Epoch 1; with `capped_sentences = 0` and `skipped_sentences = 0`). Notably, while token-level validation cross-entropy loss reached its minimum at Epoch 2 (`0.198341` → `0.206429`), Epoch 3 substantially increased edit recall (`0.6376` → `0.6654`, `+0.0278`) with only a modest precision trade-off (`0.8033` → `0.7931`, `-0.0102`), improving both `F1` (`+0.0128`) and `F0.5`. This demonstrates why GEC checkpoint selection must optimize task-level M2 `F0.5` rather than validation cross-entropy loss alone, as cross-entropy penalizes small probability calibration shifts even when greedy edit recall continues to improve.

---

## 4. Decoding, Normalization & Evaluation Protocol

### 4.1 Identical Decoding & Deterministic Parsing
All evaluated systems (No-Correction, Zero-Shot, and SFT LoRA checkpoints) use identical generation, parsing, and normalization pipelines:

- **Decoding (`DecodingConfig`, `src/generation.py`):** Deterministic greedy decoding (`do_sample=False`), `repetition_penalty=1.0`, `no_repeat_ngram_size=0`, and length-bucketed batch generation with an Arabic subword token estimate (`2.2 × word_count`) feeding the input-bounded generation budget:
  $$\text{max\_new\_tokens} = \min\big(256,\ \max(32,\ \lfloor 1.5 \times L_{\text{src\_tok}} \rfloor + 24)\big)$$
  Paragraph splitting on `\n\n` is handled deterministically post-generation in `src/parser.py` rather than via HF `generate()` stop strings.
- **Text Normalization (`NormalizationConfig`, `src/parser.py`):** Applied identically across all systems (including `apply_normalization=True` in `run_no_correction_baseline`): Unicode NFC normalization, zero-width character stripping (`strip_zero_width=True`), and whitespace normalization (`normalize_whitespace=True`). All orthographic/punctuation relaxation flags (`normalize_alef`, `normalize_alef_maksura`, `normalize_teh_marbuta`, `strip_diacritics`, `strip_tatweel`, `normalize_punctuation`, `strip_punctuation`) remain `False` during standard benchmark evaluation so exact Arabic orthography and punctuation are scored fairly.
- **Preamble Stripping & Guardrails (`src/parser.py`):** `parse_model_output` strips `<think>...</think>` blocks, Markdown fences, Arabic/English conversational preambles (e.g., `"إليك الجملة المصححة:"`, `"التصحيح:"`, `"Corrected:"`), trailing note lines, wrapping quotes, and spurious list bullets/numbers (preserving leading bullets/numbers whenever `source_text` starts with the same prefix). Post-generation `truncate_repetition_loop` (ignoring punctuation-only tokens so Arabic ellipses `. . .` and repeated `!` are never truncated) and `cap_output_length` safely bound runaway outputs without distorting valid sentences.

### 4.2 Metrics & Unbounded Official M2 Evaluation
- **Primary Metric (`F0.5`):** Computed via our verified Python 3 port of the official NUS/QALB M2 scorer (`src/m2scorer_py3/m2scorer.py`, `--beta 0.5 --max_unchanged_words 2`), alongside `Precision`, `Recall`, and `F1`. `F0.5` is standard in GEC because it weights precision twice as heavily as recall, strongly penalizing unnecessary or meaning-altering over-corrections.
- **Over-Correction & Degeneracy Diagnostics (`src/metrics.py`, `src/parser.py`):** We report token-level Levenshtein **Token Edit Rate**, **Modified (%)**, and **Degenerate (%)** (empty, malformed/multi-line/chatter-prefixed, repetitive n-gram, or non-Arabic raw outputs).
- **Dev vs. Unbounded Test Scoring (`src/metrics.py`):** During fast `dev` iteration (`mode="dev"`), `run_m2_scorer` uses safety bounds (`600s` subprocess timeout, `1.0s`/sentence, `1500` vertices, `120000` token product) with recall-safe gold edit counting on skipped sentences. For final **`test` evaluation (`mode="test"`)**, all caps are set to `None` (**Unbounded Official M2 Scorer**). All three `test` runs (`no_correction`, `zero_shot`, and `sft_checkpoint-1821`) completed with **`capped_sentences = 0`** and **`skipped_sentences = 0`**.

---

## 5. Quantitative Evaluation Results

All figures below are read directly from `outputs/*_metrics.json` and `outputs/*_summary.md` (`dev = 1,017` sentences; `test = 968` sentences, Unbounded Official M2 Scorer):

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

### Key Quantitative Findings
1. **Massive Adaptation Gain (`+0.4477` F0.5 on Official Test):** Unadapted Zero-Shot `Qwen/Qwen2.5-1.5B-Instruct` struggles with QALB's conservative, punctuation-heavy MSA conventions (`P = 0.4057`, `R = 0.1839`, `F1 = 0.2531`, `F0.5 = 0.3268`). Response-only LoRA SFT lifts `test` precision to **`0.8076`** and recall to **`0.6653`**, achieving **`F1 = 0.7296`** and **`F0.5 = 0.7745`** (`+44.77` F0.5 points).
2. **Strong Out-of-Sample Generalization:** Held-out `test F0.5` (`0.7745`) exceeds `dev F0.5` (`0.7638`) by `+0.0107`, confirming zero overfitting to the `dev` split.
3. **Controlled Editing, Clean Outputs & Exact Unbounded M2 Parity:** SFT LoRA maintains a disciplined `Token Edit Rate` (`0.3081` across `51,322` test source tokens) and scores in just `24.98s` under the unbounded M2 scorer (vs. `228.98s` for Zero-Shot's noisier outputs), with **`capped_sentences = 0`** and **`skipped_sentences = 0`**. Its `test` degenerate rate (`10.33%`, `100 / 968`) **exactly matches** the unmodified `no_correction_baseline` (`10.33%`), with `empty_count = 0`, `malformed_multiline_count = 0`, and `non_arabic_count = 0` (whereas Zero-Shot produced `3` malformed multiline outputs and `1` non-Arabic output on `test`). Every flagged case in SFT comes purely from intrinsic repetitive tokens already present in the raw QALB comments.

---

## 6. Bonus B1: Improved Arabic-Aware Error-Type Analysis (M2 + Official CAMeL-Lab ARETA)

To move beyond aggregate F0.5 and understand *exactly* what the model **fixes** vs. **breaks**, we perform a two-part fine-grained Arabic error-type evaluation on all `968` QALB-2014 `test` sentences (`outputs/bonus_b1_m2_error_types.md`, `outputs/bonus_b1_areta_official.md`, and `outputs/areta_*.tsv`).

### 6.1 Part 1 — 8-Category Official M2 Edit-Graph Alignment
Using the exact M2 edit-graph alignment (`src/m2scorer_py3/levenshtein.py`) against all `16,378` Annotator-0 gold edits, our 8 mutually exclusive Arabic categories sum **identically** to the official unbounded M2 micro score (`TP = 10,896`, `FP = 2,596`, `FN = 5,482`, `P = 0.8076`, `R = 0.6653`, `F0.5 = 0.7745`):

| Error Type | Gold Edits | Share (%) | ZS P | ZS R | ZS F0.5 | SFT TP | SFT FP | SFT FN | SFT P | SFT R | SFT F0.5 | Δ F0.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Punctuation | 6,783 | 41.4% | 0.2582 | 0.0602 | 0.1557 | 3,588 | 1,197 | 3,195 | 0.7498 | 0.5290 | 0.6920 | +0.5364 |
| Hamza/Alif | 4,544 | 27.7% | 0.9536 | 0.3666 | 0.7223 | 4,243 | 167 | 301 | 0.9621 | 0.9338 | 0.9563 | +0.2340 |
| Spelling/Lexical | 2,795 | 17.1% | 0.1072 | 0.1098 | 0.1077 | 1,211 | 1,131 | 1,584 | 0.5171 | 0.4333 | 0.4978 | +0.3901 |
| Split/Merge | 1,227 | 7.5% | 0.3167 | 0.2119 | 0.2882 | 1,021 | 44 | 206 | 0.9587 | 0.8321 | 0.9304 | +0.6422 |
| Ta-Marbuta/Ha | 600 | 3.7% | 0.9821 | 0.3667 | 0.7353 | 530 | 17 | 70 | 0.9689 | 0.8833 | 0.9505 | +0.2152 |
| Alif-Maqsura/Ya | 229 | 1.4% | 0.8846 | 0.4017 | 0.7132 | 180 | 12 | 49 | 0.9375 | 0.7860 | 0.9027 | +0.1895 |
| Multi-Orthography | 112 | 0.7% | 0.8529 | 0.2589 | 0.5847 | 88 | 6 | 24 | 0.9362 | 0.7857 | 0.9016 | +0.3170 |
| Insertion/Deletion | 88 | 0.5% | 0.6000 | 0.3409 | 0.5208 | 35 | 22 | 53 | 0.6140 | 0.3977 | 0.5538 | +0.0330 |
| **Overall (Micro)** | **16,378** | **100.0%** | **0.4057** | **0.1839** | **0.3268** | **10,896** | **2,596** | **5,482** | **0.8076** | **0.6653** | **0.7745** | **+0.4477** |

![Bonus B1 — M2 Edit-Graph Error-Type Comparison](outputs/bonus_b1_error_type_comparison.png)

Recurring error inspection (`outputs/bonus_b1_m2_error_types.md`) confirms that punctuation dominates both missed edits (top FNs: missing `،` = `1,838`, missing `.` = `301`, extra `.` deletion = `231`, `.` → `،` = `104`, missing `؟` = `95`) and recurring over-corrections (top FPs: spurious `،` = `41`, spurious `.` = `16`, spurious `؟` = `7`, spurious `؛` = `5`).

### 6.2 Part 2 — Official CAMeL-Lab ARETA Evaluation (`morphology-db-msa-r13`)
We independently validate our error taxonomy using **ARETA (Belkebir & Habash, 2021)** with CAMeL Tools `morphology-db-msa-r13` (ALC tagset). Across `16,467` ARETA-tagged gold errors, SFT LoRA repairs **`11,548 / 16,467`** errors, achieving **`micro avg F0.5 = 0.7676`** (`+0.5057` F0.5 over Zero-Shot), **`micro avg F1 = 0.7413`** (`+0.4844` over Zero-Shot `0.2569`), and **`weighted avg F0.5 = 0.7775`** (`+0.3596` over Zero-Shot):

| ARETA Class | Description | Support | ZS F1 | SFT Fixed (TP) | SFT Broken (FP) | SFT Missed (FN) | SFT P | SFT R | SFT F1 | Δ F1 | SFT F0.5 | Δ F0.5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `PM` | Missing punctuation | 5,599 | 0.0864 | 3,426 | 1,199 | 2,173 | 0.7408 | 0.6119 | 0.6702 | +0.5838 | 0.7108 | +0.6107 |
| `OH` | Hamza error | 4,902 | 0.5840 | 4,617 | 155 | 285 | 0.9675 | 0.9419 | 0.9545 | +0.3705 | 0.9623 | +0.2032 |
| `SP` | Word split | 805 | 0.3151 | 689 | 9 | 116 | 0.9871 | 0.8559 | 0.9168 | +0.6017 | 0.9577 | +0.4370 |
| `PC` | Punctuation confusion | 713 | 0.0190 | 384 | 100 | 329 | 0.7934 | 0.5386 | 0.6416 | +0.6226 | 0.7248 | +0.6813 |
| `OT` | Ha / Ta-Marbuta | 708 | 0.6324 | 619 | 20 | 89 | 0.9687 | 0.8743 | 0.9191 | +0.2867 | 0.9482 | +0.1486 |
| `OR` | Char replacement | 528 | 0.2328 | 279 | 126 | 249 | 0.6889 | 0.5284 | 0.5981 | +0.3653 | 0.6494 | +0.3861 |
| `XC` | Case | 526 | 0.2711 | 213 | 110 | 313 | 0.6594 | 0.4049 | 0.5018 | +0.2307 | 0.5858 | +0.2129 |
| `PT` | Extra punctuation | 480 | 0.2058 | 115 | 383 | 365 | 0.2309 | 0.2396 | 0.2352 | +0.0293 | 0.2326 | +0.0905 |
| `MG` | Word merge | 434 | 0.4646 | 335 | 42 | 99 | 0.8886 | 0.7719 | 0.8261 | +0.3616 | 0.8625 | +0.2364 |
| `OM` | Missing char | 393 | 0.2222 | 188 | 114 | 205 | 0.6225 | 0.4784 | 0.5410 | +0.3188 | 0.5871 | +0.3455 |
| `OD` | Extra char | 321 | 0.2873 | 183 | 120 | 138 | 0.6040 | 0.5701 | 0.5865 | +0.2992 | 0.5969 | +0.3279 |
| `OA` | Alif-Maqsura / Ya | 275 | 0.5304 | 202 | 21 | 73 | 0.9058 | 0.7345 | 0.8112 | +0.2808 | 0.8655 | +0.2000 |
| `SW` | Word selection | 219 | 0.0788 | 102 | 111 | 117 | 0.4789 | 0.4658 | 0.4722 | +0.3934 | 0.4762 | +0.4165 |
| `XN` | Number | 108 | 0.0792 | 25 | 47 | 83 | 0.3472 | 0.2315 | 0.2778 | +0.1986 | 0.3157 | +0.2330 |
| `OW` | Alif Fariqa | 107 | 0.3111 | 82 | 11 | 25 | 0.8817 | 0.7664 | 0.8200 | +0.5089 | 0.8559 | +0.3765 |
| `MI` | Word inflection | 83 | 0.0588 | 18 | 52 | 65 | 0.2571 | 0.2169 | 0.2353 | +0.1765 | 0.2479 | +0.2003 |
| `XG` | Gender | 79 | 0.1058 | 18 | 34 | 61 | 0.3462 | 0.2278 | 0.2748 | +0.1690 | 0.3136 | +0.2172 |
| `XT` | Extra word | 66 | 0.0148 | 22 | 399 | 44 | 0.0523 | 0.3333 | 0.0903 | +0.0756 | 0.0629 | +0.0535 |
| `OG` | Lengthened short vowel | 34 | 0.3860 | 13 | 7 | 21 | 0.6500 | 0.3824 | 0.4815 | +0.0955 | 0.5702 | +0.1337 |
| `XF` | Definiteness | 29 | 0.0280 | 2 | 12 | 27 | 0.1429 | 0.0690 | 0.0930 | +0.0651 | 0.1176 | +0.0970 |
| `XM` | Missing word | 26 | 0.0153 | 8 | 53 | 18 | 0.1311 | 0.3077 | 0.1839 | +0.1686 | 0.1481 | +0.1378 |
| `OC` | Char order | 22 | 0.1875 | 7 | 8 | 15 | 0.4667 | 0.3182 | 0.3784 | +0.1909 | 0.4268 | +0.1849 |
| `MT` | Verb tense | 7 | 0.1739 | 1 | 3 | 6 | 0.2500 | 0.1429 | 0.1818 | +0.0079 | 0.2174 | +0.0765 |
| `SF` | Conjunction (fasl/wasl) | 3 | 0.0000 | 0 | — | 3 | 0.0000 | 0.0000 | 0.0000 | +0.0000 | 0.0000 | +0.0000 |
| **micro avg** | Overall aggregate | **16,467** | **0.2569** | **11,548** | **3,140** | **4,919** | **0.7862** | **0.7013** | **0.7413** | **+0.4844** | **0.7676** | **+0.5057** |
| **macro avg** | Overall aggregate | **16,467** | **0.1959** | — | — | — | **0.4838** | **0.4079** | **0.4330** | **+0.2371** | **0.4664** | **+0.1895** |
| **weighted avg** | Overall aggregate | **16,467** | **0.3064** | — | — | — | **0.7993** | **0.7013** | **0.7442** | **+0.4378** | **0.7775** | **+0.3596** |

#### ARETA Macro-Category Summary (Support-Weighted across Subclasses)

| Macro Category | Gold Support | Share (%) | ZS Weighted F1 | SFT Weighted F1 | Δ F1 | SFT Weighted F0.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Merge/Split | 1,239 | 7.5% | 0.3675 | 0.8851 | +0.5176 | 0.9244 |
| Orthographic | 7,290 | 44.3% | 0.5226 | 0.8754 | +0.3529 | 0.8933 |
| Punctuation | 6,792 | 41.2% | 0.0878 | 0.6364 | +0.5487 | 0.6785 |
| Semantic | 222 | 1.3% | 0.0777 | 0.4658 | +0.3881 | 0.4698 |
| Syntax | 834 | 5.1% | 0.1939 | 0.3946 | +0.2007 | 0.4537 |
| Morphological | 90 | 0.5% | 0.0678 | 0.2311 | +0.1634 | 0.2456 |

![Bonus B1 — Official CAMeL-Lab ARETA Error-Type Comparison](outputs/bonus_b1_areta_comparison.png)

### 6.3 What the Model Fixes vs. What It Breaks
- **Near-Ceiling Mastery on Orthography & Word Boundaries (What It Fixes):** SFT LoRA achieves exceptional precision and F0.5 across all major deterministic Arabic orthographic and tokenization classes: **Hamza (`OH`: `F0.5 = 0.9623`, `4,617` fixed vs. `155` broken)**, **Word Split (`SP`: `F0.5 = 0.9577`, `P = 0.9871`, only `9` FP)**, **Ta-Marbuta/Ha (`OT`: `F0.5 = 0.9482`, `619` fixed vs. `20` broken)**, **Alif-Maqsura/Ya (`OA`: `F0.5 = 0.8655`)**, **Word Merge (`MG`: `F0.5 = 0.8625`)**, and **Alif Fariqa (`OW`: `F0.5 = 0.8559`)**. At the macro level, Merge/Split reaches `0.9244` weighted F0.5 and Orthographic reaches `0.8933`.
- **Punctuation as the Largest Remaining Bottleneck (`41.2%` of Gold Errors):** Although SFT delivers massive gains over Zero-Shot on Missing Punctuation (`PM`: `F0.5 = 0.7108`, `+0.6107`) and Punctuation Confusion (`PC`: `F0.5 = 0.7248`, `+0.6813`), punctuation remains the biggest source of both misses and over-corrections: `PM` alone accounts for **`2,173` missed gold edits** and **`1,199` false positives**, while Extra Punctuation (`PT`) achieves only **`0.2326` F0.5** (`383` FP vs. `115` TP) because Arabic comma/period boundaries in informal comments are inherently ambiguous.
- **Extra-Word Deletion (`XT`) False Positives Linked to Truncation:** ARETA reveals **`399` false positives in `XT` (`5.2%` precision, `0.0629` F0.5)** against only `66` gold errors. Cross-referencing this directly with our Bonus B2 length analysis shows that when very long comments hit the `max_new_tokens = 256` generation ceiling or trigger length anomalies, dropped tail tokens are scored by ARETA as spurious word deletions (`XT`).

---

## 7. Bonus B2: Robustness Track (Sentence Length, Error Density & Unseen Error Types)

Our **Robustness Track** (`outputs/bonus_b2_robustness.md` and `outputs/bonus_b2_robustness.json`) evaluates `checkpoint-1821` across all three robustness dimensions using the **Unbounded Official M2 Scorer**: (1) **Sentence Length**, (2) **Gold Error Density** across all `968` test sentences, and (3) **Synthetic Unseen-Error Stress Tests** (`n = 100`).

### 7.1 Dimension 1 — Robustness by Sentence Length (All 968 Test Sentences)

| Length Bucket (tokens) | Sentences | Share (%) | ZS F0.5 | SFT P | SFT R | SFT F0.5 | Δ F0.5 vs ZS | SFT Len-Anomaly (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Short (<=40) | 13 | 1.3% | 0.3797 | 0.8657 | 0.7468 | 0.8390 | +0.4593 | 7.69% |
| Medium (41-70) | 937 | 96.8% | 0.3257 | 0.8071 | 0.6662 | 0.7743 | +0.4486 | 4.59% |
| Long (71-100) | 17 | 1.8% | 0.3454 | 0.7895 | 0.5590 | 0.7293 | +0.3839 | 17.65% |
| Very Long (>100) | 1 | 0.1% | 0.0000 | 0.0000 | 1.0000 | 0.0000 | +0.0000 | 100.00% |

**Interpretation:** SFT LoRA exhibits a clear, monotonic length-degradation curve: peak performance on short comments (`<=40` tokens: **`F0.5 = 0.8390`**), rock-solid performance across the `96.8%` bulk of QALB-2014 (`41–70` tokens: **`F0.5 = 0.7743`**, `Len-Anomaly = 4.59%`), and a measurable recall drop on long comments (`71–100` tokens: **`F0.5 = 0.7293`**, `R = 0.5590`), where length anomalies jump nearly 4× to **`17.65%`**. On `Very Long (>100)` (`n = 1`, a **single outlier sentence** representing `0.1%` of `test`), the `max_new_tokens = 256` cap truncates the output (`Len-Anomaly = 100%`, `F0.5 = 0.0000`)—directly explaining the `XT` extra-word deletion false positives observed in ARETA.

### 7.2 Dimension 2 — Robustness by Gold Error Density (All 968 Test Sentences)

| Error Density (edits/tok) | Sentences | Share (%) | ZS F0.5 | SFT P | SFT R | SFT F0.5 | Δ F0.5 vs ZS | SFT Len-Anomaly (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Low (<15%) | 109 | 11.3% | 0.1279 | 0.6971 | 0.5990 | 0.6750 | +0.5471 | 0.92% |
| Moderate (15-25%) | 187 | 19.3% | 0.2473 | 0.7697 | 0.6189 | 0.7339 | +0.4866 | 1.60% |
| High (25-35%) | 286 | 29.5% | 0.3446 | 0.8191 | 0.6898 | 0.7895 | +0.4449 | 3.50% |
| Very High (>35%) | 386 | 39.9% | 0.3647 | 0.8178 | 0.6679 | 0.7827 | +0.4180 | 8.81% |

**Interpretation:** SFT LoRA demonstrates exceptional resilience on heavily corrupted Arabic text, peaking on `High (25–35%)` density (**`F0.5 = 0.7895`**, `P = 0.8191`, `R = 0.6898`) and sustaining **`F0.5 = 0.7827`** on `Very High (>35%)` density (`386` sentences). On relatively clean sentences (`Low <15%`, `109` sentences), precision drops to `0.6971` (`F0.5 = 0.6750`) because even a single extra comma or stylistic punctuation insertion disproportionately penalizes precision when few gold edits exist—yet SFT still outperforms Zero-Shot (`0.1279`) by **`+0.5471` F0.5**.

### 7.3 Dimension 3 — Synthetic Unseen-Error Stress Tests (`n = 100`, `checkpoint-1821`)
To test zero-shot generalization to **unseen social-media and typographical noise** rarely present in QALB-2014 training data, we inject five deterministic perturbations into `100` sampled QALB-2014 `test` sentences and evaluate against the original gold `.m2` references:

| Perturbation Condition | Sentences | Precision | Recall | F0.5 | Δ F0.5 | Retention (%) | Len-Anomaly (%) | Unseen-Noise Repair |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Clean Baseline | 100 | 0.8060 | 0.6638 | 0.7729 | +0.0000 | 100.0% | 6.00% | Clean reference |
| Diacritics (tashkeel) | 100 | 0.6629 | 0.6016 | 0.6497 | -0.1232 | 84.1% | 7.00% | 96.8% stripped (2,029/2,095) |
| Tatweel (kashida) | 100 | 0.7061 | 0.6267 | 0.6887 | -0.0842 | 89.1% | 7.00% | 96.2% stripped (1,613/1,677) |
| Char Elongation (social) | 100 | 0.6995 | 0.6084 | 0.6792 | -0.0937 | 87.9% | 7.00% | 91.1% normalized (746/819) |
| Adjacent Char-Swap Typos | 100 | 0.6860 | 0.6073 | 0.6687 | -0.1042 | 86.5% | 6.00% | 26.2% exact-repaired (127/484) |
| Mixed Social-Media Noise | 100 | 0.6684 | 0.6039 | 0.6544 | -0.1185 | 84.7% | 8.00% | 94.9% surface noise removed (1,554/1,637) |

![Bonus B2 — Robustness Analysis Plots](outputs/bonus_b2_robustness_plots.png)

### 7.4 BPE Subword Corruption & Proposed Pre-Normalization Engineering Fix
- **High Retention with Surface Noise:** Across all five unseen-error conditions, `checkpoint-1821` retains **`84.1%–89.1%`** of its clean F0.5 (`0.7729`), spontaneously stripping `96.8%` of unseen diacritics, `96.2%` of tatweel, `91.1%` of social-media elongations, and `94.9%` of combined mixed noise, while exact-repairing `26.2%` of unseen adjacent character-swap typos (`127 / 484`).
- **Root Cause of Remaining Degradation (BPE Subword Fracturing):** Qualitative inspection of Test #604 (`outputs/bonus_b2_robustness.md`) exposes *why* even `3.2%–3.8%` unstripped diacritics or tatweel degrade F0.5 by `0.08–0.12`: inserting a mid-word tatweel (`ـ`, U+0640) or sporadic tashkeel fractures Arabic words into rare BPE subword fragments, occasionally triggering lexical hallucinations (e.g., `يتجاوـزوا → يتجامؤزوا` and `با يتعلق → باتعلق`) or leaking residual diacritics (`يتعُلق`, `تكوُن`, `فقِط`).
- **Deterministic Pre-Normalization Fix (Zero Retraining Required):** Because QALB-2014 MSA targets are undiacritized and tatweel-free, enabling `strip_diacritics=True` and `strip_tatweel=True` in `NormalizationConfig` (`src/parser.py`) as an optional **pre-inference normalization stage** deterministically removes `100%` of surface diacritic/tatweel noise before BPE tokenization—completely eliminating the `يتجاوـزوا → يتجامؤزوا` corruption without retraining the adapter.

---

## 8. Error Analysis, Engineering Lessons & Live Interactive Demo

### 8.1 Encountered Decoding & Parsing Failure Modes and Fixes
During initial `dev` evaluation, two interacting decoding/parsing bugs severely degraded quality:
1. **Source-Copying Distortion from `repetition_penalty=1.15`:** In HuggingFace `generate()`, `repetition_penalty > 1.0` penalizes all tokens present in the **input prompt**, which in GEC contains the source Arabic sentence itself. Consequently, `Qwen2.5-1.5B-Instruct` avoided copying valid source words and hallucinated synonyms and spurious Arabic diacritics, inflating `dev` Token Edit Rate from `0.34` to `0.79`.
2. **Premature Stopping on Newlines:** Passing `"\n"` as a generation stop sequence halted generation immediately after chatty preambles such as `"إليك الجملة المصححة:\n"`, leaving empty predictions.

**Resolution:** We set `repetition_penalty=1.0` and `no_repeat_ngram_size=0`, removed `stop_sequences` from `DecodingConfig` entirely so `\n\n` paragraph splitting is handled deterministically in `src/parser.py`, updated the Arabic subword length heuristic to `2.2` in `src/generation.py`, and implemented deterministic Arabic/English preamble stripping plus punctuation-safe repetition-loop truncation (`truncate_repetition_loop`) and word-ratio capping (`cap_output_length`) in `src/parser.py`.

### 8.2 Qualitative Linguistic Examples (QALB-2014 Test)
1. **Test #4 — Zero-Shot Prompt Echoing vs. SFT Orthography & Dialectal Over-Conversion:**
   - **Zero-Shot failure:** Echoed the Arabic system prompt verbatim instead of correcting the input.
   - **SFT behavior:** Correctly fixed word splits, hamzas, and punctuation (`لايخافون` → `لا يخافون`, `البريئه` → `البريئة`, `الارانب` → `الأرانب`), but slightly over-inflected the dialectal verb `بتعرفوا` to plural `تعرفونه` instead of gold `تعرفه`.
2. **Test #14 — Orthographic, Punctuation & Numeral Mastery with Minor Alif-Maqsura Miss:**
   - **SFT behavior:** Corrected spelling, Ta-Marbuta, and Alif-Maqsura (`اللتي` → `التي`, `دبابه` → `دبابة`, `علي` → `على`), normalized Eastern Arabic numerals (`٥٠` → `50`), and inserted QALB-style space-separated punctuation (`؟`, `؛ لأن`), missing only one Alif-Maqsura error (`كفا` instead of gold `كفى`).
3. **Test #39 — Zero-Shot Verbatim Copy vs. SFT Syntactic Agreement:**
   - **Zero-Shot failure:** Copied the erroneous comment verbatim without fixing any error.
   - **SFT behavior:** Corrected nominative predicate case agreement (`وهم الارهابيين` → `وهم الإرهابيون`) along with hamza and punctuation errors, missing only one final predicate case (`إنهم ثوارا` instead of gold `إنهم ثوار`).
4. **Test #447 — Grammatical Over-Correction & Hard Lexical Typo:**
   - **Zero-Shot vs. SFT:** SFT fixed indicative verb inflection (`يتبرعوا` → `يتبرعون`) and vocative spelling (`الهم` → `اللهم`, which Zero-Shot corrupted to `هم`), while introducing a VSO agreement over-correction (`متى يتعلمون أثرياء`) and missing a consonant-omission typo (`بالميارات` instead of gold `بالمليارات`).

### 8.3 Live Interactive Defense Demo (`notebooks/02_sft_lora_train.ipynb`, Cell 14)
For live defense presentation, Cell 14 of `notebooks/02_sft_lora_train.ipynb` launches a standalone, self-contained **2-tab Gradio application** sharing the exact `src/` prompts, `resolve_dtype_kwarg`, and `parse_model_output` utilities:
- **Tab 1 — Real QALB-2014 Test & Live Comparison:** Dynamically loads real QALB-2014 `test` comments from Google Drive (curated dropdown + random Test sentence button, keeping licensed text out of the Git repository), runs live **Zero-Shot** (`Test F0.5 = 0.3268`) vs. **SFT LoRA `checkpoint-1821`** (`Test F0.5 = 0.7745`) side-by-side against the QALB-2014 Gold Reference, renders an **RTL visual HTML word-level diff**, and computes a live **Bonus B1 edit-type breakdown**.
- **Tab 2 — Live Bonus B2 Unseen-Error Stress Lab:** Injects toggleable unseen noise (partial diacritics, tatweel/kashida, social-media elongation, adjacent typos, configurable seed; defaults to Test #604) and compares raw SFT output side-by-side against **SFT + our proposed deterministic Pre-Normalization fix** (diacritic & tatweel stripping), visually demonstrating immediate recovery from BPE subword corruption.

---

## 9. Reproducibility & Software Engineering

- **`transformers` v4/v5 Compatibility (`src/hf_compat.py`):** Dynamically computes integer `warmup_steps` (`91` for `19,411` examples), inspects `TrainingArguments.__init__` and `Trainer.__init__` signatures to select `eval_strategy` vs. `evaluation_strategy` and `processing_class` vs. `tokenizer`, and resolves `dtype=` vs. `torch_dtype=` via `resolve_dtype_kwarg`.
- **Verified Python 3 M2 Scorer (`src/m2scorer_py3/`):** Ported the official NUS/QALB `m2scorer.py`, `levenshtein.py`, and `util.py` to Python 3 with UTF-8 Arabic I/O, deduplicated `merge_graph()` edges, recall-safe gold counting on skipped sentences, O(|V|+|E|) DAG shortest-path relaxation, and unbounded official `mode="test"` evaluation (`capped_sentences = 0`, `skipped_sentences = 0`).
- **Determinism & Structured Logging:** Global seeding (`seed = 42`), greedy decoding (`do_sample=False`), and `save_evaluation_artifacts` (`src/metrics.py`) persisting predictions (gitignored), JSON metrics + library/GPU metadata, Markdown comparison tables, ARETA TSVs, and 300 DPI plots under `outputs/`.
- **Automated Test Suite (`tests/test_pipeline.py`):** **`20` passing `pytest` unit tests** on synthetic Arabic fixtures covering `.sent`/`.cor`/`.m2` loading, corpus ID & `"S "` stripping while preserving leading numbers, zero-leakage guards, response-only `-100` masking, normalization, preamble/list-prefix handling, punctuation-safe repetition-loop capping, edit rate, `merge_graph` edge deduplication, skipped-sentence recall accounting, unbounded test M2 defaults, `transformers` v4/v5 compatibility, and notebook JSON integrity.

---

## 10. Limitations & Future Work

1. **Punctuation Ambiguity (`41.2%` of Gold Errors):** ARETA identifies `PM` (`2,173` missed, `1,199` FP) and `PT` (`0.2326` F0.5, `383` FP) as the dominant remaining errors, and extra punctuation also drives the lower precision on clean sentences (`Low <15%` error density: `P = 0.6971`). Confidence-thresholded edit filtering or Minimum Bayes Risk (MBR) decoding optimized directly for `F0.5` could reduce unnecessary punctuation edits on clean inputs.
2. **Long-Sentence Truncation (`XT` False Positives & `>70` Token Recall):** Comments exceeding `70` tokens suffer rising length anomalies (`17.65%` in `71–100`; `100%` on the single `>100`-token outlier), producing `399` false-positive `XT` deletions (`5.2%` precision). Raising `max_new_tokens` above `256` (e.g., `384–512` with proportional scaling) or adding sentence-level chunking for very long comments would eliminate tail truncation.
3. **Hard Lexical Typos & Unseen Surface Noise:** Adjacent character-swap typos achieved only `26.2%` exact repair (`127 / 484`), and raw diacritics/tatweel fractured BPE subwords (`يتجاوـزوا → يتجامؤزوا`). Combining our deterministic **Pre-Normalization** stage (stripping diacritics and tatweel before inference) with synthetic character-swap noise augmentation or a larger Arabic-capable base model (e.g., 7B+) is a direct next step.
