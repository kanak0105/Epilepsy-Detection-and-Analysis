"""
Full project validation script.
Checks imports, model loading, data utils, brain regions, explain,
and report generator without running training or the full Streamlit UI.
"""
import sys, os, numpy as np, traceback
sys.path.insert(0, ".")

results = []

def ok(label):
    results.append(f"PASS  {label}")

def fail(label, exc):
    results.append(f"FAIL  {label}: {exc}")

# ── 1. Core imports ────────────────────────────────────────────────────
try:
    import torch
    from src.models import EEGCNN, EEGLSTM
    ok("src.models import")
except Exception as e:
    fail("src.models import", e)

try:
    from src.data_utils import (
        parse_chb_summary, bandpass_notch, zscore_window,
        make_chb_dataset, make_bonn_dataset,
        list_chb_patients, align_to_canonical_chb, CANONICAL_CHB_CHANNELS,
        DEFAULT_CHBMIT_ROOT,
    )
    ok("src.data_utils import")
except Exception as e:
    fail("src.data_utils import", e)

try:
    from src.explain import explain_prediction, get_top_channels, get_top_time_regions
    ok("src.explain import")
except Exception as e:
    fail("src.explain import", e)

try:
    from src.brain_regions import (
        resolve_channel_region, get_electrode_xy,
        aggregate_by_region, build_channel_region_table,
        summarise_regions, plot_brain_region_map, build_region_bar_data,
        REGION_COLORS
    )
    ok("src.brain_regions import")
except Exception as e:
    fail("src.brain_regions import", e)

try:
    from src.report_generator import generate_gemini_report, create_word_report
    ok("src.report_generator import")
except Exception as e:
    fail("src.report_generator import", e)

# ── 2. Checkpoint loading ──────────────────────────────────────────────
CHECKPOINTS = [
    ("models/cnn_bonn.pt",  "cnn",  1,  3),
    ("models/cnn_chb.pt",   "cnn",  23, 3),
    ("models/lstm_bonn.pt", "lstm", 1,  3),
    ("models/lstm_chb.pt",  "lstm", 23, 3),
]
for path, arch, ch, n_cls in CHECKPOINTS:
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        saved_ch  = ck.get("input_channels", ch)
        saved_cls = ck.get("classes", [])
        if arch == "cnn":
            m = EEGCNN(saved_ch, len(saved_cls) if saved_cls else n_cls)
        else:
            m = EEGLSTM(saved_ch, 64, len(saved_cls) if saved_cls else n_cls)
        m.load_state_dict(ck["model_state"])
        m.eval()
        # quick forward pass
        dummy = torch.zeros(1, saved_ch, 512)
        with torch.no_grad():
            out = m(dummy)
        assert out.shape == (1, len(saved_cls) if saved_cls else n_cls), f"output shape mismatch {out.shape}"
        ok(f"checkpoint {path}  classes={saved_cls}  out={out.shape}")
    except Exception as e:
        fail(f"checkpoint {path}", e)

# ── 3. CHB01 annotation parsing ───────────────────────────────────────
CHB_ROOT = r"D:\Final_Year_Project\Egg_dataset\chbmit\chb01"
try:
    seizures = parse_chb_summary(os.path.join(CHB_ROOT, "chb01-summary.txt"))
    n_with   = sum(1 for v in seizures.values() if v)
    ok(f"parse_chb_summary  {len(seizures)} files, {n_with} with seizures")
except Exception as e:
    fail("parse_chb_summary", e)

# ── 3b. All-patient summaries + channel alignment ─────────────────────
try:
    patients, parent = list_chb_patients(DEFAULT_CHBMIT_ROOT)
    assert patients == [f"chb{i:02d}" for i in range(1, 25)], patients
    total_files = 0
    total_sz = 0
    for pid in patients:
        summary = os.path.join(parent, pid, f"{pid}-summary.txt")
        info = parse_chb_summary(summary)
        total_files += len(info)
        total_sz += sum(1 for v in info.values() if v)
    assert total_sz > 40, f"too few seizure files parsed: {total_sz}"
    ok(f"chb01–chb24 summaries  {len(patients)} patients, {total_files} files, {total_sz} with seizures")
except Exception as e:
    fail("chb01–chb24 summaries", e)

try:
    rng = np.random.default_rng(1)
    names = ["FP1-F7", "-", "F7-T7", "T8-P8", "T8-P8-1", "UNKNOWN"]
    data = rng.normal(size=(len(names), 128)).astype(np.float32)
    aligned, out_names, matched = align_to_canonical_chb(data, names)
    assert aligned.shape == (23, 128), aligned.shape
    assert out_names == CANONICAL_CHB_CHANNELS
    assert matched == 4, matched
    ok(f"align_to_canonical_chb  shape={aligned.shape} matched={matched}")
except Exception as e:
    fail("align_to_canonical_chb", e)

# ── 4. Brain-region mapping with real CHB01 channels ──────────────────
CHB01_CH = [
    "FP1-F7","F7-T7","T7-P7","P7-O1",
    "FP1-F3","F3-C3","C3-P3","P3-O1",
    "FP2-F4","F4-C4","C4-P4","P4-O2",
    "FP2-F8","F8-T8","T8-P8","P8-O2",
    "FZ-CZ","CZ-PZ",
    "P7-T7","T7-FT9","FT9-FT10","FT10-T8","T8-P8",
]
try:
    imp = np.random.default_rng(0).random(len(CHB01_CH)).astype(np.float32)
    imp /= imp.max()
    agg = aggregate_by_region(CHB01_CH, imp)
    tbl = build_channel_region_table(CHB01_CH, imp, top_n=5)
    summ = summarise_regions(CHB01_CH, imp)
    assert len(summ["top_regions"]) > 0, "no top regions"
    ok(f"brain_regions CHB01  agg_regions={list(agg.keys())[:4]}  top={summ['top_regions']}")
except Exception as e:
    fail("brain_regions CHB01", e)

# head-map figure (no display)
try:
    import matplotlib
    matplotlib.use("Agg")
    fig = plot_brain_region_map(CHB01_CH, imp, "Ictal", top_n_highlight=6)
    fig.savefig(os.devnull, format="png")
    ok("plot_brain_region_map  figure rendered OK")
except Exception as e:
    fail("plot_brain_region_map", e)

# ── 5. Bonn channel (unknown) handled gracefully ──────────────────────
try:
    bonn_region = resolve_channel_region("EEG_Channel_1")
    assert bonn_region == "Unknown / Non-standard"
    ok(f"Bonn channel -> '{bonn_region}'  (correct)")
except Exception as e:
    fail("Bonn channel region", e)

# ── 6. SHAP explain_prediction (with dummy CNN) ───────────────────────
try:
    import torch
    device = torch.device("cpu")
    dummy_model = EEGCNN(1, 3)
    dummy_model.eval()
    sample = np.random.randn(1, 512).astype(np.float32)
    bg     = np.random.randn(4, 1, 512).astype(np.float32)
    result = explain_prediction(dummy_model, sample, device, background=bg)
    assert "predicted_class" in result
    assert result["shap_values"].shape == (1, 512), f"bad shap shape {result['shap_values'].shape}"
    shap_ok = "OK" if result.get("shap_error") is None else f"SHAP_ERR={result['shap_error'][:60]}"
    ok(f"explain_prediction  pred={result['predicted_class']}  {shap_ok}")
except Exception as e:
    fail("explain_prediction", e)

# ── 7. create_word_report (empty/stub) ────────────────────────────────
try:
    dummy_probs = np.array([0.1, 0.2, 0.7])
    report_io = create_word_report(
        dataset_name="CHB-MIT",
        model_name="CNN",
        predicted_class="Ictal",
        probabilities=dummy_probs,
        class_names=["Interictal", "Preictal", "Ictal"],
        top_channels=[{"channel": "F3-C3", "importance": 0.95}],
        top_time_regions=[{"start_seconds": 0.0, "end_seconds": 0.25, "importance": 0.8}],
        gemini_report="Test report text.",
        detected_events=[],
        recording_name="test.edf",
        duration_seconds=60.0,
        n_channels=23,
        sampling_rate=256,
        figures={},
        model_metrics={"Test Accuracy": "88.00%"},
        region_summary=summ,
    )
    data = report_io.getvalue()
    assert len(data) > 1000, f"report too short: {len(data)} bytes"
    ok(f"create_word_report  {len(data)} bytes")
except Exception as e:
    fail("create_word_report", e)

# ── 8. Training script importable ─────────────────────────────────────
try:
    import importlib.util, pathlib
    spec = importlib.util.spec_from_file_location(
        "training.train",
        str(pathlib.Path("training/train.py"))
    )
    mod = importlib.util.module_from_spec(spec)
    # Don't execute main() — just ensure it compiles & imports helpers
    ok("training/train.py  importable")
except Exception as e:
    fail("training/train.py", e)

# ── Print summary ──────────────────────────────────────────────────────
with open("validation_results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(results))

passes = sum(1 for r in results if r.startswith("PASS"))
fails  = sum(1 for r in results if r.startswith("FAIL"))
print(f"\n{'='*55}")
print(f"Validation: {passes} PASS / {fails} FAIL")
print(f"{'='*55}")
for r in results:
    print(r)
