"""Unit tests for QALB-2014 Arabic GEC pipeline using synthetic Arabic fixtures."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from src.config import DecodingConfig, NormalizationConfig, ProjectConfig, set_global_seed
from src.data_utils import (
    GECExample,
    ResponseOnlyDataCollator,
    build_chat_messages,
    build_response_only_features,
    check_and_filter_context_length,
    load_m2_pairs,
    load_m2_sources,
    load_qalb_split,
    load_sent_cor_pair,
    strip_leading_id,
    verify_split_count,
)
from src.generation import build_generation_kwargs, compute_bounded_max_new_tokens
from src.hf_compat import (
    build_trainer_kwargs,
    build_training_args_kwargs,
    compute_warmup_steps,
    resolve_dtype_kwarg,
)
from src.metrics import (
    DEV_MAX_SECONDS_PER_SENTENCE,
    DEV_SUBPROCESS_TIMEOUT_SECONDS,
    TEST_MAX_SECONDS_PER_SENTENCE,
    check_m2_scorer_compatibility,
    compute_edit_rate,
    format_results_markdown,
    parse_m2_stdout,
    run_m2_scorer,
    run_no_correction_baseline,
)
from src.parser import (
    cap_output_length,
    detect_degenerate_outputs,
    normalize_text,
    parse_model_output,
    sanitize_generation_output,
    truncate_repetition_loop,
)


def test_strip_leading_id_variants() -> None:
    assert strip_leading_id("1001\tذهب الولد الى المدرسة") == (
        "1001",
        "ذهب الولد الى المدرسة",
    )
    assert strip_leading_id("DOC_42 العلم نور والجهل ظلام") == (
        "DOC_42",
        "العلم نور والجهل ظلام",
    )
    assert strip_leading_id("12345 الطقس جميل اليوم") == (
        None,
        "12345 الطقس جميل اليوم",
    )
    assert strip_leading_id("ذهب الولد إلى المدرسة") == (
        None,
        "ذهب الولد إلى المدرسة",
    )
    assert strip_leading_id("ID99\tمرحبا بكم", force_strip=False) == (
        None,
        "ID99\tمرحبا بكم",
    )
    assert strip_leading_id("abc_1 نص عربي", force_strip=True) == (
        "abc_1",
        "نص عربي",
    )
    assert strip_leading_id("aj_0002821_0000004.ar سبحان الله") == (
        "aj_0002821_0000004.ar",
        "سبحان الله",
    )
    assert strip_leading_id("aj_0001412_0000017 نص تجريبي") == (
        "aj_0001412_0000017",
        "نص تجريبي",
    )
    assert strip_leading_id("S سبحان الله ، الحكام العرب") == (
        None,
        "سبحان الله ، الحكام العرب",
    )


def test_sent_cor_loading_and_id_stripping(tmp_path: Path) -> None:
    sent_file = tmp_path / "sample.sent"
    cor_file = tmp_path / "sample.cor"
    sent_file.write_text(
        "101\tانا بعزى اهالى الاشخاص\n"
        "aj_0002821_0000004.ar سبحان الله الحكام العرب\n"
        "الكتاب مفيد للقارئ\n",
        encoding="utf-8",
    )
    cor_file.write_text(
        "101\tأنا أعزي أهالي الأشخاص\n"
        "S سبحان الله ، الحكام العرب\n"
        "الكتاب مفيد للقارئ .\n",
        encoding="utf-8",
    )

    examples = load_sent_cor_pair(sent_file, cor_file)
    assert len(examples) == 3
    assert examples[0].doc_id == "101"
    assert examples[0].source == "انا بعزى اهالى الاشخاص"
    assert examples[0].target == "أنا أعزي أهالي الأشخاص"
    assert examples[1].doc_id == "aj_0002821_0000004.ar"
    assert examples[1].source == "سبحان الله الحكام العرب"
    assert examples[1].target == "سبحان الله ، الحكام العرب"
    assert examples[2].doc_id is None
    assert examples[2].source == "الكتاب مفيد للقارئ"


def test_m2_loading_sources_and_edits(tmp_path: Path) -> None:
    m2_file = tmp_path / "sample.m2"
    m2_file.write_text(
        "S انا ذاهب الى المدرسة\n"
        "I some header metadata\n"
        "A 0 1|||edit|||أنا|||REQUIRED|||-NONE-|||0\n"
        "A 2 3|||edit|||إلى|||REQUIRED|||-NONE-|||0\n"
        "A 4 4|||add_token_before|||.|||REQUIRED|||-NONE-|||0\n"
        "\n"
        "S الجملة الصحيحة هنا زائدة\n"
        "A 3 4|||delete|||-NONE-|||REQUIRED|||-NONE-|||0\n"
        "\n"
        "S لا أخطاء هنا\n"
        "A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0\n"
        "\n"
        "S aj_0002821_0000004.ar 100 % صحيح\n"
        "A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0\n",
        encoding="utf-8",
    )

    sources = load_m2_sources(m2_file)
    assert sources == [
        "انا ذاهب الى المدرسة",
        "الجملة الصحيحة هنا زائدة",
        "لا أخطاء هنا",
        "100 % صحيح",
    ]

    pairs = load_m2_pairs(m2_file)
    assert len(pairs) == 4
    assert pairs[0].target == "أنا ذاهب إلى المدرسة ."
    assert pairs[1].target == "الجملة الصحيحة هنا"
    assert pairs[2].target == "لا أخطاء هنا"
    assert pairs[3].source == "100 % صحيح"
    assert pairs[3].target == "100 % صحيح"


def test_split_counts_and_zero_leakage_guard(tmp_path: Path) -> None:
    verify_split_count("train", 19411, strict=True)
    verify_split_count("dev", 1017, strict=True)
    verify_split_count("test", 968, strict=True)

    with pytest.raises(ValueError, match="count mismatch"):
        verify_split_count("dev", 42, strict=True)

    test_dir = tmp_path / "test"
    test_dir.mkdir(parents=True)
    (test_dir / "QALB-2014-L1-Test.sent").write_text("جملة اختبار\n", encoding="utf-8")
    (test_dir / "QALB-2014-L1-Test.cor").write_text("جملة اختبار .\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Zero-leakage guard"):
        load_qalb_split("test", tmp_path, verify_counts=False, allow_test=False)

    loaded_test = load_qalb_split(
        "test", tmp_path, verify_counts=False, allow_test=True
    )
    assert len(loaded_test) == 1
    assert loaded_test[0].source == "جملة اختبار"


def test_prompts_context_filtering_and_response_only_masking() -> None:
    msgs = build_chat_messages("انا طالب", target="أنا طالب .")
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    assert msgs[2]["content"] == "أنا طالب ."

    short_ex = GECExample(source="الطقس جميل", target="الطقس جميل .")
    long_ex = GECExample(source=" ".join(["كلمة"] * 400), target=" ".join(["كلمة"] * 400))

    kept, stats = check_and_filter_context_length(
        [short_ex, long_ex], max_seq_length=256, policy="filter"
    )
    assert stats["total"] == 2
    assert stats["kept"] == 1
    assert stats["dropped"] == 1
    assert len(kept) == 1

    trunc_kept, trunc_stats = check_and_filter_context_length(
        [long_ex], max_seq_length=256, policy="truncate"
    )
    assert trunc_stats["truncated"] == 1
    assert len(trunc_kept) == 1
    assert len(trunc_kept[0].source.split()) < 400

    f1 = build_response_only_features([10, 11, 12], [20, 21], max_seq_length=16)
    f2 = build_response_only_features([10, 11], [20], max_seq_length=16)
    assert f1["labels"] == [-100, -100, -100, 20, 21]
    assert f1["input_ids"] == [10, 11, 12, 20, 21]

    collator = ResponseOnlyDataCollator(pad_token_id=0, label_pad_token_id=-100)
    batch = collator([f1, f2])
    labels_row_1 = (
        batch["labels"][1].tolist()
        if hasattr(batch["labels"][1], "tolist")
        else batch["labels"][1]
    )
    assert labels_row_1 == [-100, -100, 20, -100, -100]


def test_normalization_parser_and_degeneracy_detection() -> None:
    norm_cfg = NormalizationConfig(normalize_alef=True, normalize_punctuation=True)
    assert (
        normalize_text("  أحمد\u200b   وإبراهيم ,  هل؟ ", norm_cfg)
        == "احمد وابراهيم ، هل؟"
    )

    raw_samples = [
        "ذهب الولد إلى المدرسة .",
        "   ",
        "<think>سأصحح الجملة</think>\nالجملة المصححة:\n```text\n\"ذهب الولد إلى المدرسة .\"\n```\nشرح إضافي هنا",
        "ذهب ذهب ذهب ذهب الولد",
        "This is purely an English sentence.",
    ]
    parsed = [parse_model_output(raw) for raw in raw_samples]
    assert parsed[0] == "ذهب الولد إلى المدرسة ."
    assert parsed[1] == ""
    assert parsed[2] == "ذهب الولد إلى المدرسة ."

    deg = detect_degenerate_outputs(raw_samples, parsed_outputs=parsed)
    assert deg["total"] == 5
    assert deg["empty_count"] == 1
    assert deg["malformed_multiline_count"] == 1
    assert deg["repetitive_count"] == 1
    assert deg["non_arabic_count"] == 1
    assert deg["any_degenerate_count"] == 4
    assert deg["empty_rate"] == pytest.approx(0.2)
    assert deg["non_arabic_rate"] == pytest.approx(0.2)

    clean_deg = detect_degenerate_outputs(["الطقس معتدل اليوم ."])
    assert clean_deg["any_degenerate_rate"] == 0.0


def test_edit_rate_calculation() -> None:
    sources = ["ذهب الولد الى المدرسة", "الطقس جميل اليوم"]
    identical = compute_edit_rate(sources, sources)
    assert identical["token_edit_rate"] == 0.0
    assert identical["modified_sentence_pct"] == 0.0
    assert identical["total_edits"] == 0

    preds = ["ذهب الولد إلى المدرسة .", "الطقس جميل اليوم"]
    edited = compute_edit_rate(sources, preds)
    assert edited["total_edits"] == 2
    assert edited["total_source_tokens"] == 7
    assert edited["token_edit_rate"] == pytest.approx(2 / 7)
    assert edited["modified_sentences"] == 1
    assert edited["modified_sentence_pct"] == pytest.approx(50.0)


def test_m2_stdout_parsing_and_compatibility(tmp_path: Path) -> None:
    stdout = (
        "Precision   : 0.7200\n"
        "Recall      : 0.4800\n"
        "F_0.5       : 0.6545\n"
    )
    parsed = parse_m2_stdout(stdout)
    assert parsed["precision"] == pytest.approx(0.72)
    assert parsed["recall"] == pytest.approx(0.48)
    assert parsed["f0_5"] == pytest.approx(0.6545)
    assert parsed["f1"] == pytest.approx(2 * 0.72 * 0.48 / (0.72 + 0.48))

    py2_script = tmp_path / "m2_py2.py"
    py2_script.write_text(
        'import sys\nprint >> sys.stderr, "legacy"\nprint "Precision : %.4f" % 0.5\n',
        encoding="utf-8",
    )
    py2_info = check_m2_scorer_compatibility(py2_script)
    assert py2_info["is_python3_compatible"] is False

    py3_script = tmp_path / "m2_py3.py"
    py3_script.write_text('import sys\nprint("modern", file=sys.stderr)\n', encoding="utf-8")
    py3_info = check_m2_scorer_compatibility(py3_script)
    assert py3_info["is_python3_compatible"] is True
    assert py3_info["recommended_interpreter"] is not None


def test_m2_scorer_py3_end_to_end_arabic(tmp_path: Path) -> None:
    gold_m2 = tmp_path / "synthetic_arabic.m2"
    gold_m2.write_text(
        "S انا ذاهب الى المدرسة\n"
        "A 0 1|||edit|||أنا|||REQUIRED|||-NONE-|||0\n"
        "A 2 3|||edit|||إلى|||REQUIRED|||-NONE-|||0\n"
        "A 4 4|||add_token_before|||.|||REQUIRED|||-NONE-|||0\n"
        "\n"
        "S الجملة بها خطا\n"
        "A 2 3|||edit|||خطأ|||REQUIRED|||-NONE-|||0\n",
        encoding="utf-8",
    )
    hyp_file = tmp_path / "synthetic_arabic.hyp"
    hyp_file.write_text(
        "أنا ذاهب الى المدرسة !\n"
        "الجملة بها خطأ\n",
        encoding="utf-8",
    )

    scores = run_m2_scorer(
        hyp_path=hyp_file,
        gold_m2_path=gold_m2,
        m2_script_path=None,
        mode="dev",
        beta=0.5,
    )
    assert scores["used_py3_port"] is True
    assert scores["precision"] == pytest.approx(0.6667, abs=1e-3)
    assert scores["recall"] == pytest.approx(0.5000, abs=1e-3)
    assert scores["f0_5"] == pytest.approx(0.6250, abs=1e-3)
    assert scores["f1"] == pytest.approx(4.0 / 7.0, abs=1e-3)

    # Verify fallback when a Python 2-only script is passed and python2 is absent
    py2_stub = tmp_path / "legacy_py2_m2.py"
    py2_stub.write_text('print "Precision : 0.0"\n', encoding="utf-8")
    compat = check_m2_scorer_compatibility(py2_stub)
    if compat["python2_path"] is None:
        fallback_scores = run_m2_scorer(
            hyp_path=hyp_file,
            gold_m2_path=gold_m2,
            m2_script_path=py2_stub,
            mode="test",
            beta=0.5,
            allow_py3_fallback=True,
        )
        assert fallback_scores["used_py3_port"] is True
        assert fallback_scores["fallback_note"] is not None
        assert fallback_scores["f0_5"] == pytest.approx(0.6250, abs=1e-3)


def test_no_correction_baseline_and_artifacts(tmp_path: Path) -> None:
    set_global_seed(42)
    cfg = ProjectConfig()
    assert cfg.seed == 42
    assert cfg.decoding.do_sample is False

    sources = ["انا طالب مجتهد", "احب القراءة والكتابة"]
    result = run_no_correction_baseline(
        sources=sources,
        split="dev",
        output_dir=tmp_path,
        seed=cfg.seed,
    )
    assert result["predictions"] == sources
    assert result["edit_rate"]["token_edit_rate"] == 0.0
    assert result["edit_rate"]["modified_sentence_pct"] == 0.0
    assert result["metadata"]["seed"] == 42

    pred_path = Path(result["artifacts"]["predictions_path"])
    json_path = Path(result["artifacts"]["metrics_json_path"])
    md_path = Path(result["artifacts"]["summary_md_path"])
    assert pred_path.exists()
    assert json_path.exists()
    assert md_path.exists()
    assert pred_path.read_text(encoding="utf-8").splitlines() == sources

    md = format_results_markdown([result])
    assert "no_correction_baseline" in md
    assert "0.0000" in md


def test_anti_repetition_and_generation_guardrails() -> None:
    decoding = DecodingConfig()
    assert decoding.do_sample is False
    assert decoding.repetition_penalty == 1.0
    assert decoding.no_repeat_ngram_size == 0
    assert not hasattr(decoding, "stop_sequences")

    short_cap = compute_bounded_max_new_tokens([10], decoding)
    long_cap = compute_bounded_max_new_tokens([400], decoding)
    assert decoding.min_new_tokens_cap <= short_cap < decoding.max_new_tokens
    assert long_cap == decoding.max_new_tokens

    kwargs = build_generation_kwargs(decoding, max_new_tokens=short_cap, pad_token_id=0, eos_token_id=1)
    assert kwargs["do_sample"] is False
    assert kwargs["repetition_penalty"] == 1.0
    assert kwargs["no_repeat_ngram_size"] == 0
    assert "temperature" not in kwargs
    assert "top_p" not in kwargs

    clean_sent = "ذهب الولد إلى المدرسة في الصباح الباكر ."
    untouched, rep_flag = truncate_repetition_loop(clean_sent)
    assert untouched == clean_sent
    assert rep_flag is False

    spam = "ذهب الولد إلى المدرسة " + " ".join(["في الصباح الباكر جدا"] * 40)
    capped_rep, rep_flag2 = truncate_repetition_loop(spam)
    assert rep_flag2 is True
    assert len(capped_rep.split()) < 20

    capped_len, len_flag = cap_output_length(" ".join(["كلمة"] * 100), "جملة قصيرة")
    assert len_flag is True
    assert len(capped_len.split()) < 100

    sanitized, flags = sanitize_generation_output(spam, source_text="ذهب الولد الى المدرسة")
    assert flags["repetition_capped"] is True
    assert len(sanitized.split()) < 20


def test_m2_scorer_handles_pathological_repetition_fast(tmp_path: Path) -> None:
    gold_m2 = tmp_path / "pathological.m2"
    gold_m2.write_text(
        "S انا ذاهب الى المدرسة\n"
        "A 0 1|||edit|||أنا|||REQUIRED|||-NONE-|||0\n"
        "A 2 3|||edit|||إلى|||REQUIRED|||-NONE-|||0\n"
        "\n"
        "S هذا نص قصير جدا\n"
        "A 3 3|||add_token_before|||.|||REQUIRED|||-NONE-|||0\n",
        encoding="utf-8",
    )
    spam_line = " ".join(["كلمة مكررة جدا"] * 85)
    hyp_file = tmp_path / "pathological.hyp"
    hyp_file.write_text(
        "أنا ذاهب إلى المدرسة\n"
        f"{spam_line}\n",
        encoding="utf-8",
    )

    t0 = time.perf_counter()
    scores = run_m2_scorer(
        hyp_path=hyp_file,
        gold_m2_path=gold_m2,
        m2_script_path=None,
        mode="dev",
        beta=0.5,
        max_seconds_per_sentence=2.0,
        max_graph_vertices=800,
        max_token_product=10000,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0
    assert 0.0 <= scores["precision"] <= 1.0
    assert 0.0 <= scores["recall"] <= 1.0
    assert 0.0 <= scores["f1"] <= 1.0
    assert 0.0 <= scores["f0_5"] <= 1.0
    assert "capped_sentences" in scores
    assert "skipped_sentences" in scores


def test_arabic_english_preamble_stripping() -> None:
    assert parse_model_output("إليك جملة مصححة:\nالنص الصحيح.") == "النص الصحيح."
    assert parse_model_output("إليك الجملة المصححة:\n\nالنص الصحيح.") == "النص الصحيح."
    assert parse_model_output("إليك جملة مصححة: النص الصحيح.") == "النص الصحيح."
    assert parse_model_output("إليك جملة مصححة:") == ""
    assert parse_model_output("Corrected: النص الصحيح.") == "النص الصحيح."
    assert (
        parse_model_output("التصحيح:\nالنص الصحيح.\n\nملاحظة: تم تعديل الهمزة.")
        == "النص الصحيح."
    )


def test_m2_scorer_timeout_defaults(tmp_path: Path) -> None:
    assert DEV_SUBPROCESS_TIMEOUT_SECONDS == 600
    assert DEV_MAX_SECONDS_PER_SENTENCE == 1.0
    assert TEST_MAX_SECONDS_PER_SENTENCE is None

    gold_m2 = tmp_path / "defaults.m2"
    gold_m2.write_text(
        "S انا طالب\nA 0 1|||edit|||أنا|||REQUIRED|||-NONE-|||0\n",
        encoding="utf-8",
    )
    hyp_file = tmp_path / "defaults.hyp"
    hyp_file.write_text("أنا طالب\n", encoding="utf-8")

    dev_res = run_m2_scorer(hyp_path=hyp_file, gold_m2_path=gold_m2, mode="dev")
    assert dev_res["timeout_seconds"] == 600
    assert dev_res["max_seconds_per_sentence"] == 1.0
    assert dev_res["max_graph_vertices"] == 1500
    assert dev_res["max_token_product"] == 120000
    assert "capped_sentences" in dev_res
    assert "skipped_sentences" in dev_res

    test_res = run_m2_scorer(hyp_path=hyp_file, gold_m2_path=gold_m2, mode="test")
    assert test_res["timeout_seconds"] is None
    assert test_res["max_seconds_per_sentence"] is None
    assert test_res["max_graph_vertices"] is None
    assert test_res["max_token_product"] is None
    assert "capped_sentences" in test_res
    assert "skipped_sentences" in test_res


def test_transformers_v4_v5_compat_helpers() -> None:
    assert compute_warmup_steps(19411, 8, 4, 3, 0.05) == 91
    assert compute_warmup_steps(0, 8, 4, 3, 0.05) == 0

    assert resolve_dtype_kwarg("5.0.0") == "dtype"
    assert resolve_dtype_kwarg("4.56.1") == "dtype"
    assert resolve_dtype_kwarg("4.44.0") == "torch_dtype"

    class MockArgsV5:
        def __init__(self, output_dir, eval_strategy="no", warmup_steps=0, num_train_epochs=3):
            pass

    class MockArgsLegacyV4:
        def __init__(self, output_dir, evaluation_strategy="no", warmup_steps=0, num_train_epochs=3):
            pass

    base = {
        "output_dir": "/tmp/out",
        "per_device_train_batch_size": 8,
        "gradient_accumulation_steps": 4,
        "num_train_epochs": 3,
        "eval_strategy": "epoch",
        "warmup_ratio": 0.05,
    }
    v5_kwargs = build_training_args_kwargs(base, MockArgsV5, num_train_examples=19411)
    assert "warmup_ratio" not in v5_kwargs
    assert v5_kwargs["warmup_steps"] == 91
    assert v5_kwargs["eval_strategy"] == "epoch"

    v4_kwargs = build_training_args_kwargs(base, MockArgsLegacyV4, num_train_examples=19411)
    assert "warmup_ratio" not in v4_kwargs
    assert v4_kwargs["warmup_steps"] == 91
    assert "eval_strategy" not in v4_kwargs
    assert v4_kwargs["evaluation_strategy"] == "epoch"

    class MockTrainerV5:
        def __init__(self, model=None, args=None, processing_class=None):
            pass

    class MockTrainerLegacyV4:
        def __init__(self, model=None, args=None, tokenizer=None):
            pass

    tok = object()
    t_v5 = build_trainer_kwargs({"model": "m"}, MockTrainerV5, tokenizer=tok)
    assert t_v5["processing_class"] is tok
    assert "tokenizer" not in t_v5

    t_v4 = build_trainer_kwargs({"model": "m"}, MockTrainerLegacyV4, tokenizer=tok)
    assert t_v4["tokenizer"] is tok
    assert "processing_class" not in t_v4


def test_notebooks_are_valid_json() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    for nb_name in (
        "01_data_check_and_baselines.ipynb",
        "02_sft_lora_train.ipynb",
    ):
        nb_path = repo_root / "notebooks" / nb_name
        assert nb_path.exists(), f"Missing notebook: {nb_path}"
        raw_text = nb_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
        assert data["nbformat"] == 4
        assert len(data["cells"]) >= 6
        assert any(cell["cell_type"] == "code" for cell in data["cells"])

        joined_sources = "\n".join(
            "".join(cell.get("source", [])) for cell in data["cells"]
        )
        assert 'getpass("Enter GitHub PAT (press Enter to skip clone/pull): ")' in joined_sources
        assert "https://github.com/sukuinopain/arabic-gec-qalb2014.git" in joined_sources
        assert '"remote", "set-url", "origin", REPO_URL' in joined_sources
        assert "m2scorer_py3" in joined_sources
        assert "generate_gec_predictions" in joined_sources
        assert "resolve_m2_scorer" not in joined_sources
        assert "resolve_dtype_kwarg" in joined_sources
        assert "torch_dtype=" not in joined_sources
        if nb_name == "02_sft_lora_train.ipynb":
            assert "build_training_args_kwargs" in joined_sources
            assert "build_trainer_kwargs" in joined_sources
            assert "TrainingArguments(**training_args_dict)" in joined_sources
            assert "Trainer(**trainer_kwargs)" in joined_sources
            assert "eval_strategy" in joined_sources
            assert "evaluation_strategy" not in joined_sources


def test_merge_graph_no_duplicate_edges() -> None:
    from src.m2scorer_py3 import levenshtein as m2_lev

    e1 = [((0, 0), (1, 1)), ((1, 1), (2, 2))]
    e2 = [((0, 0), (1, 1)), ((1, 1), (2, 2)), ((0, 0), (0, 1))]
    V, E, _, _ = m2_lev.merge_graph(
        [(0, 0), (1, 1), (2, 2)],
        [(0, 0), (0, 1), (1, 1), (2, 2)],
        e1,
        e2,
        {e: 1 for e in e1},
        {e: 1 for e in e2},
        {e: ("noop", 0, 0, "", "", 0) for e in e1},
        {e: ("noop", 0, 0, "", "", 0) for e in e2},
    )
    assert len(E) == len(set(E))
    assert len(E) == 3

    src = ["انا", "ذاهب", "الى", "المدرسة"]
    hyp = ["أنا", "ذاهب", "إلى", "المدرسة"]
    lm1, bp1 = m2_lev.levenshtein_matrix(src, hyp, 1, 1, 1)
    lm2, bp2 = m2_lev.levenshtein_matrix(src, hyp, 1, 1, 2)
    V1, E1, d1, ed1 = m2_lev.edit_graph(lm1, bp1)
    V2, E2, d2, ed2 = m2_lev.edit_graph(lm2, bp2)
    _, merged_E, _, _ = m2_lev.merge_graph(V1, V2, E1, E2, d1, d2, ed1, ed2)
    assert len(merged_E) == len(set(merged_E))


def test_batch_multi_skipped_sentence_counts_gold_edits() -> None:
    from src.m2scorer_py3 import levenshtein as m2_lev

    sources = [" ".join(["كلمة"] * 10)]
    candidates = [" ".join(["اخرى"] * 10)]
    gold_edits = [
        {
            0: [(0, 1, "كلمة", ["أخرى"]), (1, 2, "كلمة", ["ثانية"])],
            1: [(0, 1, "كلمة", ["أخرى"]), (1, 2, "كلمة", ["ثانية"]), (2, 3, "كلمة", ["ثالثة"])],
        }
    ]
    p, r, f05, stats = m2_lev.batch_multi_pre_rec_f1(
        candidates,
        sources,
        gold_edits,
        max_unchanged_words=2,
        beta=0.5,
        max_token_product=50,
        return_stats=True,
    )
    assert stats["skipped_sentences"] == 1
    assert p == pytest.approx(1.0)
    assert r == pytest.approx(0.0)
    assert f05 == pytest.approx(0.0)


def test_strip_leading_id_preserves_leading_numbers() -> None:
    assert strip_leading_id("2011 كان عام التغيير") == (None, "2011 كان عام التغيير")
    assert strip_leading_id("100% صحيح") == (None, "100% صحيح")
    assert strip_leading_id("1001\t2011 كان عام التغيير") == ("1001", "2011 كان عام التغيير")
    assert strip_leading_id("aj_0002821_0000004.ar 2011 كان عام التغيير") == (
        "aj_0002821_0000004.ar",
        "2011 كان عام التغيير",
    )
    assert strip_leading_id("S 2011 كان عام التغيير") == (None, "2011 كان عام التغيير")
    assert strip_leading_id("DOC_7 نص تجريبي") == ("DOC_7", "نص تجريبي")


def test_truncate_repetition_loop_preserves_arabic_ellipses_and_list_prefix() -> None:
    ellipsis_spaced = "قال . . . . ثم ذهب إلى البيت"
    out1, flag1 = truncate_repetition_loop(ellipsis_spaced)
    assert out1 == ellipsis_spaced
    assert flag1 is False

    ellipsis_dots = "انتظر ... ... ... ... قليلا"
    out2, flag2 = truncate_repetition_loop(ellipsis_dots)
    assert out2 == ellipsis_dots
    assert flag2 is False

    exclaim = "هذا رائع ! ! ! ! حقا"
    out3, flag3 = truncate_repetition_loop(exclaim)
    assert out3 == exclaim
    assert flag3 is False

    assert parse_model_output("1. النص الصحيح .", source_text="1. النص الخطا") == "1. النص الصحيح ."
    assert parse_model_output("- النص الصحيح .", source_text="- النص الخطا") == "- النص الصحيح ."
    assert parse_model_output("1. النص الصحيح .", source_text="النص الخطا") == "النص الصحيح ."
    assert parse_model_output("- النص الصحيح .") == "النص الصحيح ."
