# ============================================================
# EPILEPSY XAI — Interactive Explainable EEG Analysis Dashboard
# ============================================================
#
# Run:
#     streamlit run app.py
#
# Main pipeline:
# EEG File → Preprocessing → Windows → CNN Classification → Probability Analysis → SHAP XAI → Gemini Explanation → Word Report
# ============================================================

import os
import io

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
import mne
from scipy.signal import resample
import plotly.graph_objects as go
import plotly.express as px

from src.models import EEGCNN, EEGLSTM
from src.data_utils import (
    bandpass_notch,
    zscore_window,
    align_to_canonical_chb,
    CANONICAL_CHB_CHANNELS,
)
from src.explain import (
    explain_prediction,
    get_top_channels,
    get_top_time_regions,
    create_xai_visualizations,
)
from src.brain_regions import (
    summarise_regions,
    plot_brain_region_map,
    build_region_bar_data,
    REGION_COLORS,
)
from src.report_generator import (
    generate_gemini_report,
    create_word_report,
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="EpilepsyXAI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CONSTANTS
# ============================================================

TARGET_SAMPLING_RATE = 256
WINDOW_SECONDS = 2
WINDOW_SAMPLES = TARGET_SAMPLING_RATE * WINDOW_SECONDS

BONN_CLASSES = ["Healthy", "Interictal", "Ictal"]
CHB_CLASSES = ["Interictal", "Preictal", "Ictal"]


# ============================================================
# SESSION STATE
# ============================================================

if "analysis" not in st.session_state:
    st.session_state.analysis = None

if "analysis_history" not in st.session_state:
    st.session_state.analysis_history = []


# ============================================================
# CUSTOM CSS & THEMING (Glassmorphism & Layperson-Friendly)
# ============================================================

st.markdown(
    """
    <style>
    /* Global Container */
    .block-container {
        max-width: 1400px;
        padding-top: 1.2rem;
        padding-bottom: 3rem;
    }

    /* Dark Theme Accent palette */
    :root {
        --bg-card: rgba(17, 24, 39, 0.75);
        --border-card: rgba(255, 255, 255, 0.08);
        --accent-cyan: #06b6d4;
        --accent-indigo: #6366f1;
        --accent-emerald: #10b981;
        --accent-amber: #f59e0b;
        --accent-rose: #f43f5e;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #0b0f19;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }

    /* Metric Card Styling */
    [data-testid="stMetric"] {
        background: var(--bg-card);
        border: 1px solid var(--border-card);
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.2);
    }
    
    [data-testid="stMetricValue"] {
        font-weight: 700;
        color: #f8fafc;
    }

    /* Custom Glass Box */
    .glass-card {
        background: var(--bg-card);
        border: 1px solid var(--border-card);
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.25rem;
        backdrop-filter: blur(12px);
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
    }

    /* Explanation Banner Box */
    .explanation-box {
        background: rgba(14, 165, 233, 0.08);
        border-left: 4px solid #0284c7;
        border-radius: 8px;
        padding: 0.95rem 1.25rem;
        margin-top: 0.75rem;
        margin-bottom: 1.25rem;
        font-size: 0.93rem;
        line-height: 1.5;
        color: #e0f2fe;
    }
    .explanation-box strong {
        color: #38bdf8;
    }

    /* Result Badges */
    .badge-ictal {
        background-color: rgba(244, 63, 94, 0.15);
        color: #f43f5e;
        border: 1px solid rgba(244, 63, 94, 0.4);
        padding: 0.35rem 0.85rem;
        border-radius: 20px;
        font-weight: 700;
        display: inline-block;
    }
    .badge-preictal {
        background-color: rgba(245, 158, 11, 0.15);
        color: #f59e0b;
        border: 1px solid rgba(245, 158, 11, 0.4);
        padding: 0.35rem 0.85rem;
        border-radius: 20px;
        font-weight: 700;
        display: inline-block;
    }
    .badge-healthy {
        background-color: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.4);
        padding: 0.35rem 0.85rem;
        border-radius: 20px;
        font-weight: 700;
        display: inline-block;
    }

    /* Tabs refinement */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 16px;
        background-color: rgba(255, 255, 255, 0.03);
    }
    .stTabs [aria-selected="true"] {
        background-color: rgba(99, 102, 241, 0.2) !important;
        color: #818cf8 !important;
        border-bottom: 2px solid #6366f1 !important;
    }

    /* Buttons */
    .stButton > button {
        border-radius: 10px;
        font-weight: 650;
        transition: all 0.2s ease;
    }
    
    /* Smooth Scroll */
    html {
        scroll-behavior: smooth;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def format_time(seconds):
    """Convert seconds into MM:SS format."""
    sec = int(round(float(seconds)))
    return f"{sec // 60:02d}:{sec % 60:02d}"

def format_seconds(seconds):
    """Format seconds with 2 decimal places."""
    return f"{float(seconds):.2f} s"

def generate_layperson_explanation(
    predicted_label,
    confidence,
    dataset_name,
    top_channels,
    top_time_regions,
    detected_events,
    duration,
    n_channels,
    recording_name="EEG Recording",
):
    """
    Generate a simple, clear, layperson-friendly explanation
    of the EEG analysis results without requiring external API keys.
    """
    conf_pct = float(confidence) * 100

    finding_text = (
        f"The AI model analyzed the recording (**{recording_name}**) and classified the predominant brain "
        f"activity pattern as **{predicted_label}** with **{conf_pct:.1f}% confidence**."
    )

    if predicted_label == "Ictal":
        meaning_text = (
            "The model detected electrical brain activity patterns strongly associated with active seizure episodes. "
            "Specific periods of the recording showed characteristic high-amplitude or rhythmic spike waves."
        )
    elif predicted_label == "Preictal":
        meaning_text = (
            "The model identified brain signal transitions that often precede seizure onset. "
            "While an active seizure may not be ongoing throughout, electrical changes suggest a pre-seizure state."
        )
    elif predicted_label == "Interictal":
        if detected_events:
            meaning_text = (
                "Most of the recording looks like between-seizure (interictal) activity, "
                "which is expected for long CHB-MIT files. Separate high-probability seizure "
                "intervals are listed below and highlighted on the waveform and timeline."
            )
        else:
            meaning_text = (
                "The model identified typical brain signal patterns observed between seizure events. "
                "No sustained seizure activity crossed the detection threshold."
            )
    else:  # Healthy
        meaning_text = (
            "The model classified the electrical activity as normal and healthy. "
            "No abnormal seizure-like spikes or patterns were detected in the signal."
        )

    if detected_events:
        event_count = len(detected_events)
        first_ev = detected_events[0]
        event_text = (
            f"The system flagged **{event_count} high-probability period(s)**. "
            f"For example, a high-probability event was identified from **{first_ev['start']:.1f}s to {first_ev['end']:.1f}s** "
            f"with a peak confidence of {first_ev['peak_probability'] * 100:.1f}%."
        )
    else:
        event_text = f"Across the entire {duration:.1f}-second recording, no sustained high-probability seizure events crossed the 50% detection threshold."

    if top_channels:
        top_ch_names = [item["channel"] for item in top_channels[:3]]
        top_str = ", ".join(top_ch_names)
        channel_text = (
            f"The model relied most heavily on electrical signals from channel(s) **{top_str}**. "
            "This indicates that wave shapes in these specific channels provided the strongest visual evidence for the AI's conclusion."
        )
    else:
        channel_text = "The model analyzed overall electrical frequency and amplitude across all available channels."

    safety_text = (
        "This plain-language explanation describes artificial intelligence model outputs for academic and educational demonstration. "
        "It is not a clinical medical diagnosis. All findings should be reviewed by a qualified medical professional or neurologist."
    )

    return f"""### 1. Overall AI Result
{finding_text}

### 2. What Did the AI Detect?
{meaning_text}

### 3. When Did It Happen?
{event_text}

### 4. Why Did the AI Make This Prediction?
{channel_text}

### 5. Important Safety Interpretation
{safety_text}"""


# ============================================================
# MODEL & EEG DATA READERS
# ============================================================

def _extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        return checkpoint["model_state"]
    if isinstance(checkpoint, dict):
        return checkpoint
    return checkpoint


def _infer_model_type(checkpoint, state_dict, preferred_arch=None):
    """
    Resolve CNN vs LSTM from checkpoint metadata, weight names, filename,
    or the architecture the user selected in the UI.
    Older checkpoints store model_state but omit model_type.
    """
    if isinstance(checkpoint, dict):
        stored = checkpoint.get("model_type")
        if stored:
            return str(stored).lower()

    keys = list(state_dict.keys()) if isinstance(state_dict, dict) else []
    if any(k.startswith("lstm.") or k == "fc.weight" or k == "fc.bias" for k in keys):
        return "lstm"
    if any(k.startswith("features.") or k.startswith("classifier.") for k in keys):
        return "cnn"

    if preferred_arch:
        return str(preferred_arch).lower()
    return "cnn"


def _lstm_kwargs_from_checkpoint(checkpoint, state_dict, input_channels, n_classes):
    hidden = 64
    num_layers = 1
    bidirectional = False
    pool = "last"
    seq_len = None

    if isinstance(state_dict, dict) and "lstm.weight_ih_l0" in state_dict:
        hidden = int(state_dict["lstm.weight_ih_l0"].shape[0] // 4)
        input_channels = int(state_dict["lstm.weight_ih_l0"].shape[1])
    if isinstance(state_dict, dict) and "fc.weight" in state_dict:
        n_classes = int(state_dict["fc.weight"].shape[0])

    if isinstance(state_dict, dict):
        layer_ids = []
        for key in state_dict:
            if key.startswith("lstm.weight_ih_l") and not key.endswith("_reverse"):
                layer_ids.append(int(key.replace("lstm.weight_ih_l", "")))
            if key.endswith("_reverse"):
                bidirectional = True
        if layer_ids:
            num_layers = max(layer_ids) + 1

    if isinstance(checkpoint, dict):
        hidden = int(checkpoint.get("lstm_hidden", hidden))
        num_layers = int(checkpoint.get("lstm_num_layers", num_layers))
        bidirectional = bool(checkpoint.get("lstm_bidirectional", bidirectional))
        pool = str(checkpoint.get("lstm_pool", pool))
        seq_len = checkpoint.get("lstm_seq_len", seq_len)
        saved_channels = checkpoint.get("input_channels")
        if saved_channels:
            input_channels = int(saved_channels)

    return {
        "input_size": input_channels,
        "hidden": hidden,
        "n_classes": n_classes,
        "num_layers": num_layers,
        "bidirectional": bidirectional,
        "pool": pool,
        "seq_len": seq_len,
    }


def _build_model_from_state(model_type, state_dict, input_channels, n_classes, checkpoint=None):
    if model_type == "lstm":
        kwargs = _lstm_kwargs_from_checkpoint(checkpoint, state_dict, input_channels, n_classes)
        return EEGLSTM(**kwargs)

    if isinstance(state_dict, dict) and "features.0.weight" in state_dict:
        input_channels = int(state_dict["features.0.weight"].shape[1])
    if isinstance(state_dict, dict) and "classifier.weight" in state_dict:
        n_classes = int(state_dict["classifier.weight"].shape[0])
    return EEGCNN(in_channels=input_channels, n_classes=n_classes)


@st.cache_resource
def load_model_flexible(model_path, input_channels, n_classes, preferred_arch=None, _mtime=None):
    """
    Load either an EEGCNN or EEGLSTM checkpoint.
    Infers architecture from weight keys when model_type is missing
    (legacy lstm_*.pt files do not store that field).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    state_dict = _extract_state_dict(checkpoint)

    if isinstance(checkpoint, dict):
        saved_classes = checkpoint.get("classes")
        if saved_classes:
            n_classes = len(saved_classes)
        saved_channels = checkpoint.get("input_channels")
        if saved_channels:
            input_channels = saved_channels

    model_type = _infer_model_type(checkpoint, state_dict, preferred_arch)
    model = _build_model_from_state(
        model_type, state_dict, input_channels, n_classes, checkpoint=checkpoint
    )
    model.load_state_dict(state_dict)

    if isinstance(checkpoint, dict):
        checkpoint = dict(checkpoint)
        checkpoint["model_type"] = model_type

    model.to(device)
    model.eval()
    return model, device, checkpoint if isinstance(checkpoint, dict) else {}


# Keep the old name for backward compatibility with any cached calls
def load_model(model_path, input_channels, n_classes):
    model, device, _ = load_model_flexible(model_path, input_channels, n_classes)
    return model, device


def read_txt_eeg(uploaded_file):
    data = np.loadtxt(io.BytesIO(uploaded_file.getvalue()))
    data = np.asarray(data, dtype=np.float32)

    if data.ndim == 1:
        signal = data
    elif data.ndim == 2:
        signal = data[:, 0] if data.shape[1] > 1 else (data[0] if data.shape[0] == 1 else data[:, 0])
    else:
        raise ValueError("Unsupported TXT EEG file layout.")

    return signal.astype(np.float32)[np.newaxis, :], ["EEG_Channel_1"], 173.61


def read_edf_eeg(uploaded_file):
    os.makedirs("data", exist_ok=True)
    temp_path = os.path.join("data", "uploaded_temp.edf")

    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    try:
        raw = mne.io.read_raw_edf(temp_path, preload=True, verbose=False)

        # Strip dummy / non-EEG channels that appear in chb12, chb17, etc.
        # MNE renames duplicate '-' to '-0', '-1'; all normalize to None.
        from src.data_utils import normalize_chb_channel_name
        keep_indices = [
            idx for idx, name in enumerate(raw.ch_names)
            if normalize_chb_channel_name(name) is not None
        ]
        if not keep_indices:
            # Fall back: keep everything if the above strips too aggressively
            keep_indices = list(range(len(raw.ch_names)))

        data = raw.get_data(picks=keep_indices)
        channel_names = [raw.ch_names[idx] for idx in keep_indices]
        sampling_rate = float(raw.info["sfreq"])
        data = data.astype(np.float32)
        if len(channel_names) > 1:
            data, channel_names, n_matched = align_to_canonical_chb(
                data, channel_names, CANONICAL_CHB_CHANNELS
            )
            # Accept any EDF with ≥4 matched CHB-MIT bipolar channels.
            # Patients like chb12/chb17 have fewer named channels but are
            # still valid; zero-padded channels are handled in alignment.
            if n_matched < 4:
                raise ValueError(
                    f"Only {n_matched} CHB-MIT bipolar channels could be matched. "
                    "Upload a CHB-MIT (chb01–chb24) or compatible 10-20 bipolar EDF recording."
                )
        return data.astype(np.float32), channel_names, sampling_rate
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass


def preprocess_eeg(data, original_sampling_rate):
    data = np.asarray(data, dtype=np.float32)
    if not np.isclose(original_sampling_rate, TARGET_SAMPLING_RATE):
        new_samples = int(round(data.shape[1] * TARGET_SAMPLING_RATE / original_sampling_rate))
        data = resample(data, new_samples, axis=1).astype(np.float32)

    # Bonn (1 ch) uses 50 Hz mains; CHB-MIT (US) uses 60 Hz.
    notch_hz = 50 if data.shape[0] == 1 else 60
    data = bandpass_notch(data, TARGET_SAMPLING_RATE, notch_hz=notch_hz)
    return data.astype(np.float32)


def create_windows(data):
    total_samples = data.shape[1]
    windows = []
    for start in range(0, total_samples - WINDOW_SAMPLES + 1, WINDOW_SAMPLES):
        end = start + WINDOW_SAMPLES
        window = zscore_window(data[:, start:end]).astype(np.float32)
        windows.append(window)

    if not windows:
        raise ValueError("The EEG recording is shorter than the 2-second analysis window.")
    return np.stack(windows)


def align_windows_to_model(windows, expected_channels):
    windows = np.asarray(windows, dtype=np.float32)
    if expected_channels is None:
        return windows
    expected_channels = int(expected_channels)
    n_ch = windows.shape[1]
    if n_ch == expected_channels:
        return windows
    if n_ch > expected_channels:
        return windows[:, :expected_channels, :]
    pad = np.zeros((windows.shape[0], expected_channels - n_ch, windows.shape[2]), dtype=np.float32)
    return np.concatenate([windows, pad], axis=1)


def predict_windows(model, windows, device):
    tensor = torch.tensor(windows, dtype=torch.float32).to(device)
    outputs = []
    with torch.no_grad():
        for start in range(0, len(tensor), 64):
            batch = tensor[start:start + 64]
            logits = model(batch)
            probabilities = F.softmax(logits, dim=1)
            outputs.append(probabilities.cpu().numpy())
    return np.concatenate(outputs, axis=0)


def smooth_probabilities(probabilities, kernel_windows=5):
    """Moving-average over consecutive 2-second windows to suppress LSTM flicker."""
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 2 or len(probs) < 3:
        return np.asarray(probabilities, dtype=np.float32)

    k = int(kernel_windows)
    if k < 3:
        return probs.astype(np.float32)
    if k % 2 == 0:
        k += 1

    kernel = np.ones(k, dtype=np.float64) / k
    smoothed = np.empty_like(probs)
    for i in range(probs.shape[1]):
        smoothed[:, i] = np.convolve(probs[:, i], kernel, mode="same")

    row_sums = np.clip(smoothed.sum(axis=1, keepdims=True), 1e-12, None)
    return (smoothed / row_sums).astype(np.float32)


def summarize_window_votes(probabilities, class_names):
    """
    For hour-long CHB recordings, the mean softmax is almost always near-chance.
    Window majority-vote is the clinically meaningful overall finding.
    """
    pred = np.argmax(probabilities, axis=1)
    counts = np.bincount(pred, minlength=len(class_names)).astype(np.float64)
    total = max(float(counts.sum()), 1.0)
    vote_frac = (counts / total).astype(np.float32)
    majority = int(np.argmax(counts))
    return pred, vote_frac, majority


def detect_ictal_events(
    probabilities,
    class_names,
    threshold=0.55,
    min_windows=4,
    merge_gap=2,
):
    """
    Keep only sustained ictal runs (default: >= 8 seconds) after smoothing.
    Isolated 2-second flicker from a weak LSTM is ignored.
    """
    if "Ictal" not in class_names or len(probabilities) == 0:
        return []

    ictal_index = class_names.index("Ictal")
    pred = np.argmax(probabilities, axis=1)
    ictal_p = probabilities[:, ictal_index]
    mask = (pred == ictal_index) & (ictal_p >= threshold)

    runs = []
    i = 0
    n = len(mask)
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i + 1
        while j < n and mask[j]:
            j += 1
        runs.append([i, j - 1])
        i = j

    merged = []
    for start, end in runs:
        if merged and start - merged[-1][1] - 1 <= merge_gap:
            merged[-1][1] = end
        else:
            merged.append([start, end])

    events = []
    for start, end in merged:
        length = end - start + 1
        if length < min_windows:
            continue
        events.append({
            "start": start * WINDOW_SECONDS,
            "end": (end + 1) * WINDOW_SECONDS,
            "duration": length * WINDOW_SECONDS,
            "peak_probability": float(np.max(ictal_p[start:end + 1])),
        })
    return events


def matplotlib_to_png(fig):
    if fig is None:
        return None
    try:
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor=fig.get_facecolor())
        buf.seek(0)
        payload = buf.getvalue()
        try:
            import matplotlib.pyplot as plt
            plt.close(fig)
        except Exception:
            pass
        return payload
    except Exception:
        return None


def downsample_signal(data, max_points=18000):
    data = np.asarray(data)
    if data.ndim == 1:
        data = data[np.newaxis, :]
    n = data.shape[1]
    if n <= max_points:
        return data.astype(np.float32)
    idx = np.linspace(0, n - 1, max_points).astype(int)
    return data[:, idx].astype(np.float32)


def get_model_metrics(checkpoint):
    """
    Extract actual evaluation metrics stored in the checkpoint.
    Returns a dict with display-ready strings.
    Never invents or hardcodes accuracy values.
    """
    if not isinstance(checkpoint, dict):
        return {"Note": "No metrics available (legacy checkpoint)."}

    metrics = {}
    state_dict = _extract_state_dict(checkpoint)
    arch = _infer_model_type(checkpoint, state_dict).upper()
    metrics["Model Architecture"] = f"1D {arch}"

    classes = checkpoint.get("classes")
    if classes:
        metrics["Classes"] = ", ".join(classes)

    test_acc = checkpoint.get("test_accuracy")
    if test_acc is not None:
        metrics["Test Accuracy"] = f"{test_acc * 100:.2f}%"
    else:
        metrics["Test Accuracy"] = "Not available"

    test_bal = checkpoint.get("test_balanced_accuracy")
    if test_bal is not None:
        metrics["Test Balanced Accuracy"] = f"{test_bal * 100:.2f}%"
    else:
        metrics["Test Balanced Accuracy"] = "Not available"

    epochs = checkpoint.get("epochs_trained")
    if epochs is not None:
        metrics["Epochs Trained"] = str(epochs)

    return metrics


# ============================================================
# PLOTLY THEMING & INTERACTIVE Visualizations
# ============================================================

def apply_plot_theme(fig, height=420):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.4)",
        font=dict(color="#cbd5e1", family="Inter, sans-serif"),
        margin=dict(l=45, r=25, t=55, b=45),
        hoverlabel=dict(
            bgcolor="#1e293b",
            bordercolor="#475569",
            font=dict(color="#f8fafc", size=13),
        ),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.1)", zerolinecolor="rgba(148,163,184,0.1)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.1)", zerolinecolor="rgba(148,163,184,0.1)")
    return fig


def create_probability_chart(average_probabilities, class_names):
    colors = []
    for cls in class_names:
        if cls == "Ictal":
            colors.append("#f43f5e")  # Rose Red
        elif cls == "Preictal":
            colors.append("#f59e0b")  # Amber Yellow
        elif cls == "Interictal":
            colors.append("#3b82f6")  # Blue
        else:
            colors.append("#10b981")  # Emerald Green

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=class_names,
            y=average_probabilities * 100,
            text=[f"{val * 100:.1f}%" for val in average_probabilities],
            textposition="outside",
            marker=dict(color=colors, cornerradius=8),
            hovertemplate="<b>State: %{x}</b><br>Probability: <b>%{y:.2f}%</b><extra></extra>",
        )
    )
    fig.update_layout(
        title="<b>Share of 2-second Windows by Predicted State</b>",
        xaxis_title="Detected State",
        yaxis_title="Share of Recording Windows (%)",
        yaxis=dict(range=[0, 110]),
        showlegend=False,
    )
    return apply_plot_theme(fig, 380)


def create_eeg_waveform_plot(processed_data, channel_names, selected_channel, events, duration=None):
    if selected_channel in channel_names:
        channel_index = channel_names.index(selected_channel)
    else:
        channel_index = 0
        selected_channel = channel_names[0] if channel_names else "Channel"

    signal = np.asarray(processed_data[channel_index], dtype=np.float32)
    if duration is None or duration <= 0:
        duration = len(signal) / float(TARGET_SAMPLING_RATE)
    time = np.linspace(0.0, float(duration), num=len(signal), dtype=np.float32)

    max_points = 8000
    if len(signal) > max_points:
        indices = np.linspace(0, len(signal) - 1, max_points).astype(int)
        plot_time, plot_signal = time[indices], signal[indices]
    else:
        plot_time, plot_signal = time, signal

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=plot_time,
            y=plot_signal,
            mode="lines",
            name=selected_channel,
            line=dict(color="#38bdf8", width=1.2),
            hovertemplate="Time: <b>%{x:.2f} s</b><br>Amplitude: <b>%{y:.3f}</b><extra></extra>",
        )
    )

    # Too many vrects freeze Plotly; keep the longest sustained events only.
    display_events = sorted(events, key=lambda e: e.get("duration", 0), reverse=True)[:20]
    display_events = sorted(display_events, key=lambda e: e["start"])
    for i, event in enumerate(display_events):
        fig.add_vrect(
            x0=event["start"],
            x1=event["end"],
            fillcolor="rgba(244,63,94,0.16)",
            line=dict(color="#f43f5e", width=1, dash="dot"),
            annotation_text="Seizure zone" if i == 0 else None,
            annotation_position="top left",
            annotation_font=dict(color="#f43f5e", size=11),
        )

    fig.update_layout(
        title=f"<b>Interactive Brain Signal Waveform — Channel {selected_channel}</b>",
        xaxis_title="Time (seconds)",
        yaxis_title="Normalized Amplitude",
        hovermode="x",
        dragmode="zoom",
    )
    return apply_plot_theme(fig, 480)


def create_probability_timeline(probabilities, class_names):
    probs = np.asarray(probabilities, dtype=np.float32)
    n = len(probs)
    time = np.arange(n, dtype=np.float32) * WINDOW_SECONDS + WINDOW_SECONDS / 2.0

    max_points = 900
    if n > max_points:
        indices = np.linspace(0, n - 1, max_points).astype(int)
        time = time[indices]
        probs = probs[indices]

    # Apply a visual smoothing pass so lines stay clean on long recordings.
    # Uses a Gaussian-weighted kernel to avoid edge artefacts.
    vis_n = len(probs)
    vis_k = max(3, min(31, vis_n // 25) | 1)   # odd, 3–31 windows, ~4% of data
    if vis_n >= vis_k:
        import scipy.ndimage as _nd
        sigma = vis_k / 4.0
        smoothed_probs = np.stack(
            [_nd.gaussian_filter1d(probs[:, i].astype(np.float64), sigma=sigma) for i in range(probs.shape[1])],
            axis=1,
        ).astype(np.float32)
        # Re-normalise so rows still sum to 100 %
        row_sums = smoothed_probs.sum(axis=1, keepdims=True).clip(1e-6, None)
        probs = (smoothed_probs / row_sums)

    fig = go.Figure()
    color_map = {"Ictal": "#f43f5e", "Preictal": "#f59e0b", "Interictal": "#3b82f6", "Healthy": "#10b981"}

    for idx, class_name in enumerate(class_names):
        values = probs[:, idx] * 100.0
        color = color_map.get(class_name, "#6366f1")
        fig.add_trace(
            go.Scatter(
                x=time,
                y=values,
                mode="lines",
                name=class_name,
                line=dict(color=color, width=2.5),
                hovertemplate=f"<b>{class_name}</b><br>Time: %{{x:.1f}} s<br>Probability: <b>%{{y:.1f}}%</b><extra></extra>",
            )
        )

    fig.update_layout(
        title="<b>AI Prediction Confidence Over Time</b>",
        xaxis_title="Time (seconds)",
        yaxis_title="Probability (%)",
        yaxis=dict(range=[0, 105]),
        hovermode="x unified",
        dragmode="zoom",
    )
    return apply_plot_theme(fig, 420)


def create_channel_importance_chart(top_channels):
    if not top_channels:
        return None

    names = [item["channel"] for item in top_channels][::-1]
    values = [float(item["importance"]) for item in top_channels][::-1]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker=dict(
                color=values,
                colorscale="Viridis",
                showscale=False,
                cornerradius=6,
            ),
            hovertemplate="<b>Channel: %{y}</b><br>Relative Influence: <b>%{x:.4f}</b><extra></extra>",
        )
    )
    fig.update_layout(
        title="<b>Top Brain Channels Influencing the AI Model</b>",
        xaxis_title="Relative Model Importance Score",
        yaxis_title="EEG Channel",
    )
    return apply_plot_theme(fig, max(340, len(names) * 40))


def create_time_importance_chart(top_time_regions):
    if not top_time_regions:
        return None

    labels = [f"{float(r['start_seconds']):.2f}s – {float(r['end_seconds']):.2f}s" for r in top_time_regions][::-1]
    values = [float(r["importance"]) for r in top_time_regions][::-1]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(
                color=values,
                colorscale="Cividis",
                showscale=False,
                cornerradius=6,
            ),
            hovertemplate="<b>Time Interval: %{y}</b><br>Importance: <b>%{x:.4f}</b><extra></extra>",
        )
    )
    fig.update_layout(
        title="<b>Key Time Segments Influencing the AI Prediction</b>",
        xaxis_title="Relative Influence Score",
        yaxis_title="Time Window Segment",
    )
    return apply_plot_theme(fig, max(340, len(labels) * 45))


# ============================================================
# SESSION STATE NAVIGATION SETUP
# ============================================================

nav_options = [
    "🏠 Dashboard",
    "📊 Upload & Analyze",
    "🧠 Results & Insights",
    "🔍 Explainable AI (XAI)",
    "📄 Download Report",
]

if "current_page" not in st.session_state:
    st.session_state.current_page = "🏠 Dashboard"

if st.session_state.get("nav_to"):
    st.session_state.current_page = st.session_state.nav_to
    st.session_state.nav_to = None

def navigate_to(page_name):
    st.session_state.current_page = page_name


# ============================================================
# SIDEBAR NAVIGATION & GLOSSARY
# ============================================================

with st.sidebar:
    st.markdown("## ⚡ **EpilepsyXAI**")
    st.caption("Explainable AI for EEG Seizure Detection")

    st.divider()

    page = st.radio(
        "Navigation Menu",
        nav_options,
        key="current_page",
    )

    st.divider()

    # Check environment variable, Streamlit secrets, or local .env file
    gemini_key_env = os.getenv("GEMINI_API_KEY", "")
    if not gemini_key_env and hasattr(st, "secrets") and "GEMINI_API_KEY" in st.secrets:
        gemini_key_env = st.secrets["GEMINI_API_KEY"]
        os.environ["GEMINI_API_KEY"] = gemini_key_env

    # Gemini AI Config moved inside expandable settings box
    with st.expander("⚙️ Gemini AI Key & Settings", expanded=False):
        if gemini_key_env:
            st.success("🟢 Gemini AI Active")
            st.caption("Human-readable explanations enabled.")
        else:
            st.markdown("🔑 **Gemini API Key**")
            user_key = st.text_input("Enter Gemini API Key", type="password", help="Enables plain-language Gemini AI reports")
            if user_key:
                os.environ["GEMINI_API_KEY"] = user_key.strip()
                st.success("API Key activated!")
                st.rerun()

    st.divider()

    # Layperson Quick Glossary
    with st.expander("📖 Medical Glossary for Patients & Caregivers"):
        st.markdown(
            """
            - **EEG**: Record of electrical activity in the brain.
            - **Healthy**: Normal brain signals without seizure activity.
            - **Interictal**: Normal state between seizure episodes.
            - **Preictal**: Early transition phase before potential seizure onset.
            - **Ictal**: Active seizure state.
            - **SHAP (XAI)**: Method showing *why* the AI made its prediction.
            """
        )

    st.caption("⚡ EpilepsyXAI Academic Research Prototype.")
    st.caption("AI outputs are non-clinical advisory information.")


# ============================================================
# PAGE 1: DASHBOARD
# ============================================================

if page == "🏠 Dashboard":
    st.title("⚡ Welcome to EpilepsyXAI")
    st.markdown(
        "An easy-to-understand, AI-powered system designed to analyze brain electrical recordings (**EEG**), "
        "detect potential seizure patterns, and explain its reasoning in simple everyday language."
    )

    st.divider()

    # 3 Pillars Feature Highlights
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            """
            <div class="glass-card">
                <h3>📈 Interactive Visuals</h3>
                <p>Zoom, pan, and inspect your EEG signals seamlessly without confusing technical clutter.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="glass-card">
                <h3>🧠 Simple AI Explanations</h3>
                <p>Understand which brain channels and timestamps convinced the AI, clearly explained.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            """
            <div class="glass-card">
                <h3>📄 Downloadable Reports</h3>
                <p>Generate and download structured Word (.docx) medical reports with a single click.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("🚀 How to Get Started")
    st.markdown(
        """
        1. Click **📊 Upload EEG File Now** below (or select from left sidebar).
        2. Upload an EEG recording file (`.edf` for CHB-MIT chb01–chb24, or `.txt` for Bonn).
        3. Click **Analyze EEG** to process signals with Deep Learning (CNN/LSTM) & SHAP Explainable AI.
        4. View results and download your formatted report!

        **Supported datasets**
        - 📂 **CHB-MIT** (chb01–chb24): Multi-channel 23-ch bipolar `.edf` recordings. Patients with
          additional channels (chb12–chb22) are automatically trimmed to the canonical montage.
        - 📂 **Bonn**: Single-channel `.txt` EEG files (sets Z, O, N, F, S).
        """
    )

    if st.button("📊 Upload EEG File Now", type="primary", use_container_width=True, on_click=navigate_to, args=("📊 Upload & Analyze",)):
        pass

    # Previous Analysis History Table if available
    if st.session_state.analysis_history:
        st.divider()
        st.subheader("📋 Recent Analysis History")
        history_data = []
        for item in st.session_state.analysis_history[-5:][::-1]:
            history_data.append({
                "File Name": item["file_name"],
                "Dataset": item["dataset_name"],
                "Predicted Finding": item["predicted_label"],
                "Confidence": f"{item['confidence'] * 100:.1f}%",
                "Channels": item["n_channels"],
            })
        st.dataframe(pd.DataFrame(history_data), use_container_width=True, hide_index=True)

    # ── CHB-MIT all-patient evaluation results (if previously run) ──────────
    _eval_json = os.path.join("reports", "chb_all_patients", "evaluation_results.json")
    if os.path.isfile(_eval_json):
        import json as _json
        st.divider()
        st.subheader("📊 CHB-MIT Multi-Patient Model Evaluation (chb01–chb24)")
        st.caption(
            "Results from `python -m training.evaluate_chb_all`. "
            "Bonn models were **not** loaded or modified."
        )
        try:
            with open(_eval_json, "r", encoding="utf-8") as _f:
                _eval_data = _json.load(_f)

            for _item in _eval_data:
                _model_label = _item.get("model", "Unknown model")
                _mtype = _item.get("model_type", "").upper()
                with st.expander(f"🔬 {_model_label} ({_mtype}) — Corpus-wide results", expanded=False):
                    _ec1, _ec2, _ec3, _ec4, _ec5 = st.columns(5)
                    _ec1.metric("Windows", _item.get("window_count", "N/A"))
                    _ec2.metric("Accuracy", f"{_item.get('accuracy', 0)*100:.2f}%")
                    _ec3.metric("Balanced Acc.", f"{_item.get('balanced_accuracy', 0)*100:.2f}%")
                    _ec4.metric("Macro F1", f"{_item.get('macro_f1', 0):.4f}")
                    _ec5.metric("Macro Recall", f"{_item.get('macro_recall', 0):.4f}")

                    _pp = _item.get("per_patient", {})
                    if _pp:
                        _rows = []
                        for _pid in sorted(_pp.keys()):
                            _m = _pp[_pid]
                            _rows.append({
                                "Patient": _pid,
                                "Windows": _m.get("window_count", 0),
                                "Accuracy": f"{_m.get('accuracy', 0)*100:.1f}%",
                                "Balanced Acc.": f"{_m.get('balanced_accuracy', 0)*100:.1f}%",
                                "Macro Precision": f"{_m.get('macro_precision', 0):.4f}",
                                "Macro Recall": f"{_m.get('macro_recall', 0):.4f}",
                                "Macro F1": f"{_m.get('macro_f1', 0):.4f}",
                            })
                        st.dataframe(
                            pd.DataFrame(_rows),
                            use_container_width=True,
                            hide_index=True,
                        )

                    _note = _item.get("evaluation_note", "")
                    if _note:
                        st.info(f"ℹ️ **Evaluation note:** {_note}")

                    _skipped = _item.get("patients_skipped", [])
                    if _skipped:
                        st.warning(f"⚠️ Skipped patients: {_skipped}")

        except Exception as _e:
            st.warning(f"Could not load CHB-MIT evaluation results: {_e}")

# ============================================================
# PAGE 2: UPLOAD & ANALYZE
# ============================================================

elif page == "📊 Upload & Analyze":
    st.title("📊 Upload & Analyze EEG Signal")
    st.write("Select an EEG data file to perform automated seizure detection and explainability analysis.")

    st.markdown(
        """
        <div class="explanation-box">
            <strong>📂 Supported file formats:</strong><br>
            &bull; <strong>CHB-MIT (.edf)</strong> — All 24 patients (chb01–chb24) supported. Files with extra
            channels (chb12–chb22, chb15, chb18, chb19) are automatically aligned to the 23-channel bipolar montage.<br>
            &bull; <strong>Bonn (.txt)</strong> — Single-channel text files from sets Z, O, N, F, S.
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader("Upload EEG File (.edf or .txt)", type=["edf", "txt"])

    if uploaded_file is None:
        st.info("💡 Please choose an EEG file above to proceed.")
    else:
        st.success(f"File Selected: **{uploaded_file.name}**")
        extension = os.path.splitext(uploaded_file.name)[1].lower()

        # Detect CHB-MIT patient ID from filename (e.g. chb12_01.edf → chb12)
        import re as _re
        _pid_match = _re.match(r"(chb\d{2})", uploaded_file.name.lower())
        detected_patient = _pid_match.group(1).upper() if _pid_match else None

        # Preview Data Information
        try:
            if extension == ".edf":
                preview_data, preview_channels, preview_sf = read_edf_eeg(uploaded_file)
            else:
                preview_data, preview_channels, preview_sf = read_txt_eeg(uploaded_file)

            n_chans = preview_data.shape[0]
            duration_sec = preview_data.shape[1] / preview_sf

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Channels (aligned)", n_chans)
            c2.metric("Sampling Rate", f"{preview_sf:.1f} Hz")
            c3.metric("Duration", format_time(duration_sec))
            c4.metric("Format", extension.upper().replace(".", ""))
            c5.metric("Detected Patient", detected_patient if detected_patient else "N/A")

            if n_chans == 1:
                st.success("✅ Single-channel EEG detected — routing to **Bonn** model (Healthy / Interictal / Ictal).")
            else:
                patient_note = f" | Patient: **{detected_patient}**" if detected_patient else ""
                st.success(
                    f"✅ {n_chans}-channel EEG aligned to CHB-MIT 23-ch bipolar montage{patient_note}. "
                    "Routing to **CHB-MIT** model (Interictal / Preictal / Ictal)."
                )

        except Exception as err:
            st.error(f"Could not parse the uploaded EEG file: {err}")
            if "matched" in str(err).lower() or "channels" in str(err).lower():
                st.info(
                    "ℹ️ **EDF format note:** EpilepsyXAI supports CHB-MIT recordings with at least 4 recognized "
                    "bipolar channels from the standard 10-20 montage. All 24 CHB-MIT patients are supported. "
                    "Patients chb15, chb18, and chb19 use a slightly different montage; their files are "
                    "zero-padded to the 23-channel canonical layout automatically."
                )
            st.stop()

        st.divider()

        # Model architecture selector (persists in session state)
        if "selected_arch" not in st.session_state:
            st.session_state.selected_arch = "cnn"

        arch_choice = st.radio(
            "🤖 **Model Architecture**",
            options=["CNN", "LSTM"],
            horizontal=True,
            key="arch_display",
            help=(
                "CNN (1D Convolutional) is faster. "
                "LSTM (Long Short-Term Memory) captures longer temporal patterns. "
                "Both are pre-trained on the same dataset."
            ),
        )
        st.session_state.selected_arch = arch_choice.lower()

        analyze_btn = st.button("🚀 Start EEG Analysis", type="primary", use_container_width=True)

        if analyze_btn:
            try:
                with st.status("Analyzing EEG Signal...", expanded=True) as status:
                    st.write("📥 Loading recording data...")
                    if extension == ".edf":
                        raw_data, channel_names, original_sf = read_edf_eeg(uploaded_file)
                    else:
                        raw_data, channel_names, original_sf = read_txt_eeg(uploaded_file)

                    n_channels = raw_data.shape[0]
                    duration = raw_data.shape[1] / original_sf

                    # ----------------------------------------
                    # Route to correct dataset & model
                    # ----------------------------------------
                    if n_channels == 1:
                        dataset_name = "Bonn"
                        class_names = BONN_CLASSES
                        model_key = "bonn"
                    else:
                        # CHB-MIT or compatible multi-channel EDF
                        dataset_name = "CHB-MIT"
                        class_names = CHB_CLASSES
                        model_key = "chb"

                    # ----------------------------------------
                    # Model architecture selector
                    # (stored in session state so it persists)
                    # ----------------------------------------
                    if "selected_arch" not in st.session_state:
                        st.session_state.selected_arch = "cnn"

                    arch = st.session_state.get("selected_arch", "cnn")

                    # Prefer all-patient CHB checkpoints, then v2, then original.
                    candidate_paths = [
                        f"models/{arch}_{model_key}_all.pt",
                        f"models/{arch}_{model_key}_v2.pt",
                        f"models/{arch}_{model_key}.pt",
                    ]
                    model_path = next((p for p in candidate_paths if os.path.exists(p)), candidate_paths[-1])
                    
                    if not os.path.exists(model_path):
                        raise FileNotFoundError(
                            f"No model checkpoint found at {model_path}. "
                            f"Run: python -m training.train --dataset {model_key} --model {arch}"
                        )

                    st.write("⚙️ Preprocessing & filtering noise...")
                    processed_data = preprocess_eeg(raw_data, original_sf)

                    st.write("✂️ Windowing signal into 2-second segments...")
                    windows = create_windows(processed_data)

                    st.write(f"🤖 Loading {arch.upper()} model ({os.path.basename(model_path)})...")
                    model, device, ckpt_meta = load_model_flexible(
                        model_path,
                        n_channels,
                        len(class_names),
                        preferred_arch=arch,
                        _mtime=os.path.getmtime(model_path),
                    )
                    # Use class names from checkpoint if available
                    if ckpt_meta.get("classes"):
                        class_names = ckpt_meta["classes"]

                    expected_channels = ckpt_meta.get("input_channels", n_channels)
                    windows = align_windows_to_model(windows, expected_channels)
                    probabilities = predict_windows(model, windows, device)
                    # LSTM outputs flicker on long CHB files; smooth then majority-vote.
                    # For CNN on long recordings, use a larger kernel proportional to recording length.
                    n_windows = len(probabilities)
                    if arch == "lstm":
                        kernel = 7
                    else:
                        # Scale CNN smoothing with recording length: ~15s window for short, ~30s for long
                        kernel = max(7, min(21, n_windows // 40))
                    smoothed_probabilities = smooth_probabilities(probabilities, kernel_windows=kernel)
                    _, vote_frac, predicted_class = summarize_window_votes(
                        smoothed_probabilities, class_names
                    )
                    predicted_label = class_names[predicted_class]
                    confidence = float(vote_frac[predicted_class])
                    avg_probabilities = vote_frac
                    mean_softmax = probabilities.mean(axis=0)

                    st.write("📈 Detecting sustained high-probability seizure events...")
                    ictal_threshold = 0.58 if arch == "lstm" else 0.50
                    min_event_windows = 5 if arch == "lstm" else 3
                    detected_events = detect_ictal_events(
                        smoothed_probabilities,
                        class_names,
                        threshold=ictal_threshold,
                        min_windows=min_event_windows,
                        merge_gap=3 if arch == "lstm" else 1,
                    )

                    st.write("🔍 Extracting representative window for SHAP XAI...")
                    if "Ictal" in class_names and detected_events:
                        shap_class_index = class_names.index("Ictal")
                    else:
                        shap_class_index = predicted_class
                    representative_index = int(np.argmax(smoothed_probabilities[:, shap_class_index]))
                    representative_window = windows[representative_index]
                    background_windows = windows[:min(8, len(windows))]

                    st.write("🧠 Computing SHAP Feature Importance...")
                    explanation = explain_prediction(
                        model=model,
                        sample=representative_window,
                        device=device,
                        background=background_windows,
                    )

                    # Warn user if SHAP failed but continue
                    if explanation.get("shap_error"):
                        st.warning(
                            f"⚠️ SHAP explanation could not be computed: "
                            f"{explanation['shap_error']}\n"
                            "Channel and time importance charts will show zeros. "
                            "Prediction results are still valid."
                        )

                    top_channels = get_top_channels(
                        explanation["channel_importance"],
                        channel_names,
                        top_n=min(10, len(channel_names)),
                    )
                    top_time_regions = get_top_time_regions(
                        explanation["time_importance"],
                        TARGET_SAMPLING_RATE,
                        top_n=5,
                    )
                    xai_figures = create_xai_visualizations(
                        sample=representative_window,
                        explanation=explanation,
                        sampling_rate=TARGET_SAMPLING_RATE,
                        channel_names=channel_names,
                        class_names=class_names,
                    )

                    model_metrics = get_model_metrics(ckpt_meta)

                    st.write("🗺️ Computing brain region attribution...")
                    region_summary = summarise_regions(
                        channel_names,
                        explanation["channel_importance"],
                        top_n_channels=min(15, len(channel_names)),
                    )
                    # Generate head-map figure (matplotlib)
                    head_map_fig = plot_brain_region_map(
                        channel_names,
                        explanation["channel_importance"],
                        predicted_label,
                        top_n_highlight=min(6, len(channel_names)),
                    )

                    st.write("📝 Formulating plain-language explanation...")
                    fallback_report = generate_layperson_explanation(
                        predicted_label=predicted_label,
                        confidence=confidence,
                        dataset_name=dataset_name,
                        top_channels=top_channels,
                        top_time_regions=top_time_regions,
                        detected_events=detected_events,
                        duration=duration,
                        n_channels=n_channels,
                        recording_name=uploaded_file.name,
                    )

                    gemini_report = None
                    if os.getenv("GEMINI_API_KEY"):
                        try:
                            gemini_report = generate_gemini_report(
                                dataset_name=dataset_name,
                                model_name=arch.upper(),
                                predicted_class=predicted_label,
                                probabilities=avg_probabilities,
                                class_names=class_names,
                                top_channels=top_channels,
                                top_time_regions=top_time_regions,
                                detected_events=detected_events,
                                recording_name=uploaded_file.name,
                                duration_seconds=duration,
                                n_channels=n_channels,
                                sampling_rate=TARGET_SAMPLING_RATE,
                            )
                            if not gemini_report or "INVALID_ARGUMENT" in str(gemini_report) or "API_KEY_INVALID" in str(gemini_report) or "Error" in str(gemini_report):
                                gemini_report = fallback_report
                        except Exception as exc:
                            gemini_report = fallback_report
                    else:
                        gemini_report = fallback_report

                    if not gemini_report:
                        gemini_report = fallback_report

                    st.write("📄 Preparing downloadable Word report...")
                    report_figures = dict(xai_figures)
                    report_figures["brain_region_map"] = head_map_fig
                    if n_channels == 1:
                        report_figures.pop("shap_heatmap", None)

                    word_report, word_report_bytes, word_report_error = None, None, None
                    saved_report_path, saved_report_filename = None, None
                    try:
                        word_report = create_word_report(
                            dataset_name=dataset_name,
                            model_name=arch.upper(),
                            predicted_class=predicted_label,
                            probabilities=avg_probabilities,
                            class_names=class_names,
                            top_channels=top_channels,
                            top_time_regions=top_time_regions,
                            gemini_report=gemini_report,
                            detected_events=detected_events,
                            recording_name=uploaded_file.name,
                            duration_seconds=duration,
                            n_channels=n_channels,
                            sampling_rate=TARGET_SAMPLING_RATE,
                            figures=report_figures,
                            model_metrics=model_metrics,
                            region_summary=region_summary,
                        )
                        word_report_bytes = word_report.getvalue()

                        # Auto-save report to project's reports/ folder
                        reports_dir = os.path.join(os.getcwd(), "reports")
                        os.makedirs(reports_dir, exist_ok=True)
                        clean_stem = os.path.splitext(uploaded_file.name)[0]
                        saved_report_filename = f"EpilepsyXAI_Report_{clean_stem}.docx"
                        saved_report_path = os.path.join(reports_dir, saved_report_filename)
                        with open(saved_report_path, "wb") as rf:
                            rf.write(word_report_bytes)
                    except Exception as exc:
                        word_report_error = str(exc)

                    # Save complete analysis in session state
                    # Do not keep raw windows / full-rate EEG — they blow up Streamlit
                    # and prevent the waveform/timeline tabs from rendering.
                    plot_data = downsample_signal(processed_data, max_points=8000)
                    display_probabilities = smoothed_probabilities
                    if len(display_probabilities) > 900:
                        idx = np.linspace(0, len(display_probabilities) - 1, 900).astype(int)
                        display_probabilities = display_probabilities[idx]

                    xai_pngs = {}
                    for fig_key, fig_obj in (xai_figures or {}).items():
                        # "probabilities" is now a Plotly figure — keep as-is
                        if fig_key == "probabilities":
                            xai_pngs[fig_key] = fig_obj
                        else:
                            png = matplotlib_to_png(fig_obj)
                            if png:
                                xai_pngs[fig_key] = png
                    head_map_png = matplotlib_to_png(head_map_fig)

                    analysis_result = {
                        "dataset_name": dataset_name,
                        "class_names": class_names,
                        "channel_names": channel_names,
                        "n_channels": n_channels,
                        "original_sf": original_sf,
                        "duration": duration,
                        "processed_data": plot_data,
                        "probabilities": display_probabilities,
                        "raw_mean_softmax": mean_softmax,
                        "average_probabilities": avg_probabilities,
                        "predicted_class": predicted_class,
                        "predicted_label": predicted_label,
                        "confidence": confidence,
                        "detected_events": detected_events,
                        "representative_index": representative_index,
                        "explanation": {
                            "predicted_class": explanation.get("predicted_class"),
                            "shap_error": explanation.get("shap_error"),
                            "channel_importance": np.asarray(explanation.get("channel_importance", []), dtype=np.float32),
                            "time_importance": np.asarray(explanation.get("time_importance", []), dtype=np.float32),
                        },
                        "top_channels": top_channels,
                        "top_time_regions": top_time_regions,
                        "xai_figures": xai_pngs,
                        "model_metrics": model_metrics,
                        "region_summary": region_summary,
                        "head_map_fig": head_map_png,
                        "gemini_report": gemini_report,
                        "word_report_bytes": word_report_bytes,
                        "word_report_error": word_report_error,
                        "saved_report_path": saved_report_path,
                        "saved_report_filename": saved_report_filename,
                        "file_name": uploaded_file.name,
                        "arch": arch,
                        "seizure_burden_seconds": float(sum(ev["duration"] for ev in detected_events)),
                    }

                    st.session_state.analysis = analysis_result
                    st.session_state.analysis_history.append({
                        "file_name": uploaded_file.name,
                        "dataset_name": dataset_name,
                        "predicted_label": predicted_label,
                        "confidence": confidence,
                        "n_channels": n_channels,
                        "arch": arch,
                    })

                    status.update(label="✅ Analysis Complete!", state="complete", expanded=False)

                st.session_state.nav_to = "🧠 Results & Insights"
                st.rerun()

            except Exception as e:
                st.error("An error occurred during analysis.")
                st.exception(e)


# ============================================================
# PAGE 3: RESULTS & INSIGHTS
# ============================================================

elif page == "🧠 Results & Insights":
    analysis = st.session_state.analysis

    if analysis is None:
        st.title("🧠 EEG Analysis Results")
        st.info("💡 No active analysis found. Please run an analysis in **📊 Upload & Analyze** first.")
    else:
        a = analysis
        class_names = a["class_names"]
        probabilities = a["probabilities"]
        avg_probabilities = a["average_probabilities"]
        predicted_label = a["predicted_label"]
        confidence = a["confidence"]
        events = a["detected_events"]
        arch_label = str(a.get("arch", "cnn")).upper()
        burden = float(a.get("seizure_burden_seconds", sum(ev.get("duration", 0) for ev in events)))

        st.title("🧠 EEG Analysis Findings & Insights")
        st.caption(
            f"File: **{a['file_name']}** | Dataset Mode: **{a['dataset_name']}** | "
            f"Model: **{arch_label}** | Duration: **{format_time(a['duration'])}**"
        )

        # Top Result Highlight Banner
        st.markdown("### Primary AI Classification Finding")
        if events and predicted_label != "Ictal":
            st.warning(
                f"🟠 **Background state: {predicted_label}** "
                f"({confidence * 100:.1f}% of windows) — "
                f"**{len(events)} sustained seizure-like interval(s)** "
                f"totaling **{format_time(burden)}** were also flagged."
            )
        elif predicted_label == "Ictal":
            st.error(f"⚠️ **Detected Pattern**: **{predicted_label} (Seizure Activity Detected)** — Window share: **{confidence * 100:.1f}%**")
        elif predicted_label == "Preictal":
            st.warning(f"🟠 **Detected Pattern**: **{predicted_label} (Pre-seizure Transition Phase)** — Window share: **{confidence * 100:.1f}%**")
        elif predicted_label == "Interictal":
            st.info(f"🔵 **Detected Pattern**: **{predicted_label} (Between Seizures)** — Window share: **{confidence * 100:.1f}%**")
        else:
            st.success(f"🟢 **Detected Pattern**: **{predicted_label} (Normal / Healthy Signal)** — Window share: **{confidence * 100:.1f}%**")

        # Metric Summary Bar
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Overall Finding", predicted_label)
        c2.metric("Windows in This State", f"{confidence * 100:.1f}%")
        c3.metric("Total Windows Analyzed", len(probabilities))
        c4.metric("Sustained Seizure Events", len(events))

        st.divider()

        result_view = st.radio(
            "Results view",
            ["📊 Prediction Breakdown", "📈 Interactive Waveform", "⏱️ Confidence Timeline"],
            horizontal=True,
            key="results_view_radio",
        )

        if result_view == "📊 Prediction Breakdown":
            st.subheader("Overall Prediction Distribution")
            fig_prob = create_probability_chart(avg_probabilities, class_names)
            st.plotly_chart(fig_prob, use_container_width=True, key="results_prob_chart")

            st.markdown(
                """
                <div class="explanation-box">
                    <strong>💡 How to understand this chart:</strong><br>
                    Each bar is the <em>share of 2-second windows</em> assigned to that brain state
                    after temporal smoothing. Long CHB-MIT recordings are mostly background, so
                    Interictal is often the largest bar even when a few seizure intervals exist.
                    Open <strong>Confidence Timeline</strong> to see when the state changes.
                </div>
                """,
                unsafe_allow_html=True,
            )

        elif result_view == "📈 Interactive Waveform":
            st.subheader("Interactive Brain Waveform Viewer")
            selected_chan = st.selectbox(
                "Select EEG Channel to View",
                a["channel_names"],
                key="results_waveform_channel",
            )
            fig_wave = create_eeg_waveform_plot(
                a["processed_data"],
                a["channel_names"],
                selected_chan,
                events,
                duration=a.get("duration"),
            )
            st.plotly_chart(fig_wave, use_container_width=True, key="results_waveform_chart")

            st.markdown(
                """
                <div class="explanation-box">
                    <strong>💡 How to read this chart:</strong><br>
                    - The horizontal axis shows time in seconds, while the vertical axis shows electrical amplitude.<br>
                    - <strong>Red shaded zones</strong> indicate time periods where the AI detected high seizure probability.<br>
                    - <strong>How to interact:</strong> Click and drag to zoom into specific time periods. Double-click to reset view.
                </div>
                """,
                unsafe_allow_html=True,
            )

        else:
            st.subheader("Confidence Tracking Over Time")
            fig_time = create_probability_timeline(probabilities, class_names)
            st.plotly_chart(fig_time, use_container_width=True, key="results_timeline_chart")

            st.markdown(
                """
                <div class="explanation-box">
                    <strong>💡 How to read this chart:</strong><br>
                    This graph tracks second-by-second how the AI's confidence shifted across the entire recording. 
                    If lines spike upward, the AI observed distinct pattern changes during those specific seconds.
                </div>
                """,
                unsafe_allow_html=True,
            )

            if events:
                st.subheader("🚨 High-Probability Seizure Events Detected")
                event_df = []
                for idx, ev in enumerate(events, 1):
                    event_df.append({
                        "Event #": idx,
                        "Start Time": format_seconds(ev["start"]),
                        "End Time": format_seconds(ev["end"]),
                        "Duration": format_seconds(ev["duration"]),
                        "Peak Confidence": f"{ev['peak_probability'] * 100:.1f}%",
                    })
                st.dataframe(pd.DataFrame(event_df), use_container_width=True, hide_index=True)

        st.divider()

        # Bottom Page Navigation Buttons
        cn1, cn2 = st.columns(2)
        cn1.button("🔍 View Explainable AI (XAI)", type="primary", use_container_width=True, on_click=navigate_to, args=("🔍 Explainable AI (XAI)",))
        cn2.button("📄 Go to Download Report", type="secondary", use_container_width=True, on_click=navigate_to, args=("📄 Download Report",))


# ============================================================
# PAGE 4: EXPLAINABLE AI (XAI)
# ============================================================

elif page == "🔍 Explainable AI (XAI)":
    analysis = st.session_state.analysis

    if analysis is None:
        st.title("🔍 Explainable AI (XAI)")
        st.info("💡 Run an EEG analysis in **📊 Upload & Analyze** first to view AI explanations.")
    else:
        a = analysis
        top_chans      = a["top_channels"]
        top_time       = a["top_time_regions"]
        region_summary = a.get("region_summary", {})
        head_map_fig   = a.get("head_map_fig")
        explanation    = a.get("explanation", {})
        channel_names  = a["channel_names"]

        st.title("🔍 Explainable AI (SHAP Insights)")
        st.markdown(
            "Explainable AI (XAI) reveals **why** the Deep Learning model arrived at its "
            "conclusion by ranking which EEG channels and time intervals had the greatest "
            "influence on the prediction."
        )

        if explanation.get("shap_error"):
            st.warning(
                f"\u26a0\ufe0f SHAP attributions could not be computed: {explanation['shap_error']}  \n"
                "Channel and region importance scores are not available for this session. "
                "Prediction results are still valid."
            )

        st.divider()

        # ============================================================
        # SECTION 1 — Channel & Time importance
        # ============================================================
        st.subheader("1. SHAP Channel & Time Attribution")
        col_x1, col_x2 = st.columns(2)

        with col_x1:
            st.markdown("##### Most Influential Channels")
            fig_chan = create_channel_importance_chart(top_chans)
            if fig_chan:
                st.plotly_chart(fig_chan, use_container_width=True)
            st.markdown(
                """
                <div class="explanation-box">
                    <strong>\U0001f4a1 What this means:</strong><br>
                    Longer bars = channels the model relied on most.
                    These are <em>model attributions</em> only &mdash;
                    not a clinical finding.
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_x2:
            st.markdown("##### Critical Time Intervals")
            fig_t = create_time_importance_chart(top_time)
            if fig_t:
                st.plotly_chart(fig_t, use_container_width=True)
            st.markdown(
                """
                <div class="explanation-box">
                    <strong>\U0001f4a1 What this means:</strong><br>
                    Shows key milliseconds in the representative 2-second
                    window where signal changes impacted the model most.
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.divider()

        # ============================================================
        # SECTION 2 — Brain Region Localisation
        # ============================================================
        st.subheader("2. \U0001f9e0 Brain Regions Associated with Influential Channels")
        st.markdown(
            "> **Interpretation note:** The maps below show which approximate scalp regions "
            "correspond to the channels most relied on by the model.  "
            "These reflect **model reliance on signal channels** — they do **not** identify "
            "a seizure origin, damaged brain area, or any clinical finding."
        )

        if region_summary:
            region_totals = region_summary.get("region_totals", {})
            channel_table = region_summary.get("channel_table", [])
            top_regions   = region_summary.get("top_regions", [])
            disclaimer    = region_summary.get("disclaimer", "")

            br_col1, br_col2 = st.columns([1, 1])

            # ── Topographic head map ──────────────────────────────────
            with br_col1:
                st.markdown("##### Scalp Topography — Channel Influence")
                if head_map_fig is not None:
                    if isinstance(head_map_fig, (bytes, bytearray)):
                        st.image(head_map_fig, use_container_width=True)
                    else:
                        st.pyplot(head_map_fig, use_container_width=True)
                else:
                    st.info("Head map not available.")
                st.markdown(
                    """
                    <div class="explanation-box">
                        <strong>How to read:</strong> Larger circles = higher SHAP importance.
                        White rings highlight the top annotated channels.
                        Colours correspond to approximate scalp regions (see legend inside the figure).
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # ── Region bar chart ─────────────────────────────────────
            with br_col2:
                st.markdown("##### Regions Contributing Most to This Prediction")
                if region_totals:
                    chann_imp = explanation.get(
                        "channel_importance", np.zeros(len(channel_names))
                    )
                    regions_list, scores_list, colors_list = build_region_bar_data(
                        channel_names, chann_imp
                    )
                    fig_region = go.Figure()
                    fig_region.add_trace(
                        go.Bar(
                            x=scores_list,
                            y=regions_list,
                            orientation="h",
                            marker=dict(
                                color=colors_list,
                                cornerradius=6,
                            ),
                            hovertemplate=(
                                "<b>%{y}</b><br>"
                                "Aggregated Importance: <b>%{x:.4f}</b>"
                                "<extra></extra>"
                            ),
                        )
                    )
                    fig_region.update_layout(
                        title="<b>Region Importance (aggregated SHAP)</b>",
                        xaxis_title="Sum of Normalised SHAP Importance",
                        yaxis_title="Approximate Scalp Region",
                        height=max(300, len(regions_list) * 44 + 80),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(15,23,42,0.4)",
                        font=dict(color="#cbd5e1", family="Inter, sans-serif"),
                        margin=dict(l=10, r=10, t=55, b=45),
                        showlegend=False,
                    )
                    fig_region.update_xaxes(
                        gridcolor="rgba(148,163,184,0.1)",
                        zerolinecolor="rgba(148,163,184,0.1)",
                    )
                    fig_region.update_yaxes(autorange="reversed")
                    st.plotly_chart(fig_region, use_container_width=True)

                    if top_regions:
                        st.markdown(
                            "\U0001f50e **Top contributing regions:** "
                            + " \u00b7 ".join(f"`{r}`" for r in top_regions)
                        )
                else:
                    st.info("Region aggregation not available.")

            # ── Channel-Region ranked table ───────────────────────────
            st.markdown("##### Channel-Level Attribution by Region")
            if channel_table:
                table_rows = [
                    {
                        "Rank":       row["rank"],
                        "Channel":    row["channel"],
                        "Region":     row["region"],
                        "Importance": f"{row['importance']:.4f}",
                    }
                    for row in channel_table
                ]
                st.dataframe(
                    pd.DataFrame(table_rows),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("Channel-region table not available.")

            # ── Disclaimer ────────────────────────────────────────────
            if disclaimer:
                st.markdown(
                    f"""
                    <div class="explanation-box" style="border-left-color:#f59e0b;">
                        <strong>\u26a0\ufe0f Brain Region Localisation Disclaimer:</strong><br>
                        {disclaimer}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        else:
            st.info(
                "Brain region analysis is not available for this recording. "
                "This is normal for single-channel files or when channel names "
                "cannot be resolved to standard 10-20 electrode labels."
            )

        st.divider()

        # ============================================================
        # SECTION 3 — Plain-Language Explanation
        # ============================================================
        st.subheader("3. \U0001f4ac Plain-Language Explanation")
        if a.get("gemini_report"):
            st.markdown(a["gemini_report"])
        else:
            st.info("No plain-language summary available.")

        st.divider()

        # ============================================================
        # SECTION 4 — Advanced SHAP heatmaps (collapsible)
        # ============================================================
        with st.expander("\U0001f4ca Advanced SHAP Heatmaps & Waveforms"):
            x_figs = a.get("xai_figures", {})
            if isinstance(x_figs, dict):
                def _show_xai_fig(title, fig_obj):
                    st.markdown(title)
                    if isinstance(fig_obj, (bytes, bytearray)):
                        st.image(fig_obj, use_container_width=True)
                    else:
                        st.pyplot(fig_obj, use_container_width=True)

                if "waveform" in x_figs:
                    _show_xai_fig("#### EEG Waveform of Analysed Segment", x_figs["waveform"])
                if "channel_importance" in x_figs:
                    _show_xai_fig("#### SHAP Channel Importance (matplotlib)", x_figs["channel_importance"])
                if "time_importance" in x_figs:
                    _show_xai_fig("#### SHAP Temporal Importance", x_figs["time_importance"])
                if "shap_heatmap" in x_figs:
                    _show_xai_fig("#### SHAP Channel \u00d7 Time Heatmap", x_figs["shap_heatmap"])
                if "probabilities" in x_figs:
                    prob_fig = x_figs["probabilities"]
                    st.markdown("#### AI Prediction Confidence — Representative Window")
                    import plotly.graph_objects as _go
                    if isinstance(prob_fig, _go.Figure):
                        st.plotly_chart(prob_fig, use_container_width=True, key="xai_prob_chart")
                    elif isinstance(prob_fig, (bytes, bytearray)):
                        st.image(prob_fig, use_container_width=True)
                    else:
                        st.pyplot(prob_fig, use_container_width=True)

        st.divider()
        st.button(
            "📄 Proceed to Download Word Report",
            type="primary",
            use_container_width=True,
            on_click=navigate_to,
            args=("📄 Download Report",),
        )


# ============================================================
# PAGE 5: DOWNLOAD REPORT
# ============================================================

elif page == "📄 Download Report":
    analysis = st.session_state.analysis

    if analysis is None:
        st.title("📄 Download EEG Analysis Report")
        st.info("💡 Run an analysis first to enable report download.")
    else:
        a = analysis
        st.title("📄 Download Complete EEG Report")
        st.markdown("Get a professionally formatted Word (`.docx`) report containing all findings, summaries, and graphs.")

        st.divider()

        c1, c2, c3 = st.columns(3)
        c1.metric("Patient Finding", a["predicted_label"])
        c2.metric("Model Certainty", f"{a['confidence'] * 100:.1f}%")
        c3.metric("File Name", a["file_name"])

        st.divider()

        st.markdown("### 📥 Download Options")

        report_bytes = a.get("word_report_bytes")
        if report_bytes is None and a.get("word_report") is not None:
            try:
                report_bytes = a["word_report"].getvalue()
            except Exception:
                report_bytes = None

        if report_bytes:
            st.success("✅ Your Word Report (.docx) is generated and ready to download.")

            clean_filename = f"EpilepsyXAI_Report_{os.path.splitext(a['file_name'])[0]}.docx"
            st.download_button(
                label="📥 Download Complete Word Report (.docx)",
                data=report_bytes,
                file_name=clean_filename,
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                type="primary",
                use_container_width=True,
            )
        else:
            st.error("The Word report could not be compiled.")
            if a.get("word_report_error"):
                st.code(a["word_report_error"])

        st.divider()
        st.warning(
            "⚡ **Disclaimer**: EpilepsyXAI is an academic research demonstration tool. "
            "AI predictions and explanations do not replace formal clinical assessment by a licensed neurologist."
        )