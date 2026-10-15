import os
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
import mne

from scipy.signal import resample

from src.models import EEGCNN
from src.data_utils import bandpass_notch, zscore_window

from src.explain import (
    explain_prediction,
    get_top_channels,
    get_top_time_regions,
    create_xai_visualizations,
)

from src.report_generator import (
    generate_gemini_report,
    create_word_report,
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="EEG Epilepsy AI",
    page_icon="🧠",
    layout="wide",
)


# ============================================================
# CONSTANTS
# ============================================================

TARGET_SAMPLING_RATE = 256
WINDOW_SECONDS = 2
WINDOW_SAMPLES = TARGET_SAMPLING_RATE * WINDOW_SECONDS

BONN_CLASSES = [
    "Healthy",
    "Interictal",
    "Ictal",
]

CHB_CLASSES = [
    "Interictal",
    "Preictal",
    "Ictal",
]


# ============================================================
# PAGE TITLE
# ============================================================

st.title("🧠 EEG Epilepsy AI")

st.markdown(
    """
### AI-based EEG Analysis with Explainable AI

Upload an EEG recording and the system will:

- Automatically detect single-channel or multi-channel EEG
- Preprocess the signal
- Classify EEG activity using a CNN
- Show prediction probabilities
- Identify high-probability seizure-related periods
- Explain the prediction using SHAP
- Display EEG and XAI visualizations
- Generate a simple human-readable report
- Allow the report to be downloaded as a Word document

> **Important:** This is an academic research prototype and is not a clinical diagnostic system.
"""
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("System Information")

st.sidebar.write(
    "**Single-channel:** Bonn EEG"
)

st.sidebar.write(
    "**Multi-channel:** CHB-MIT EEG"
)

st.sidebar.write(
    "**Final deployed model:** CNN"
)

st.sidebar.write(
    "**Analysis window:** 2 seconds"
)

st.sidebar.write(
    "**Target sampling rate:** 256 Hz"
)


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource
def load_model(
    model_path,
    input_channels,
    n_classes
):
    """
    Load trained CNN model.
    """

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = EEGCNN(
        in_channels=input_channels,
        n_classes=n_classes
    )

    checkpoint = torch.load(
        model_path,
        map_location=device
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state" in checkpoint
    ):

        model.load_state_dict(
            checkpoint["model_state"]
        )

    else:

        model.load_state_dict(
            checkpoint
        )

    model.to(device)
    model.eval()

    return model, device


# ============================================================
# READ TXT EEG
# ============================================================

def read_txt_eeg(uploaded_file):
    """
    Read single-channel EEG TXT file.

    Bonn EEG recordings use approximately
    173.61 Hz sampling rate.
    """

    data = np.loadtxt(
        uploaded_file
    )

    data = np.asarray(
        data,
        dtype=np.float32
    )

    if data.ndim == 1:

        signal = data

    elif data.ndim == 2:

        if data.shape[1] == 1:

            signal = data[:, 0]

        elif data.shape[0] == 1:

            signal = data[0]

        else:

            signal = data[:, 0]

    else:

        raise ValueError(
            "Unsupported TXT EEG format."
        )

    signal = signal.astype(
        np.float32
    )

    original_sampling_rate = 173.61

    return (
        signal[np.newaxis, :],
        ["EEG_Channel_1"],
        original_sampling_rate
    )


# ============================================================
# READ EDF EEG
# ============================================================

def read_edf_eeg(uploaded_file):
    """
    Read EEG channels from EDF file.
    """

    temp_path = os.path.join(
        "data",
        "uploaded_temp.edf"
    )

    os.makedirs(
        "data",
        exist_ok=True
    )

    with open(
        temp_path,
        "wb"
    ) as f:

        f.write(
            uploaded_file.getbuffer()
        )

    raw = mne.io.read_raw_edf(
        temp_path,
        preload=True,
        verbose=False
    )

    keep_indices = []

    for i, channel_name in enumerate(
        raw.ch_names
    ):

        if channel_name != "-":
            keep_indices.append(i)

    if not keep_indices:

        raise ValueError(
            "No usable EEG channels found."
        )

    data = raw.get_data(
        picks=keep_indices
    )

    channel_names = [
        raw.ch_names[i]
        for i in keep_indices
    ]

    sampling_rate = float(
        raw.info["sfreq"]
    )

    try:
        os.remove(
            temp_path
        )
    except Exception:
        pass

    return (
        data.astype(np.float32),
        channel_names,
        sampling_rate
    )


# ============================================================
# PREPROCESS EEG
# ============================================================

def preprocess_eeg(
    data,
    original_sampling_rate
):
    """
    EEG preprocessing:

    1. Resampling to 256 Hz
    2. Band-pass filtering
    3. 50 Hz notch filtering
    """

    data = np.asarray(
        data,
        dtype=np.float32
    )

    if not np.isclose(
        original_sampling_rate,
        TARGET_SAMPLING_RATE
    ):

        new_samples = int(
            round(
                data.shape[1]
                * TARGET_SAMPLING_RATE
                / original_sampling_rate
            )
        )

        data = resample(
            data,
            new_samples,
            axis=1
        ).astype(
            np.float32
        )

    data = bandpass_notch(
        data,
        TARGET_SAMPLING_RATE
    )

    return data.astype(
        np.float32
    )


# ============================================================
# CREATE 2-SECOND WINDOWS
# ============================================================

def create_windows(data):
    """
    Convert EEG into non-overlapping 2-second windows.

    Output:

        windows × channels × 512
    """

    total_samples = data.shape[1]

    windows = []

    for start in range(
        0,
        total_samples - WINDOW_SAMPLES + 1,
        WINDOW_SAMPLES
    ):

        end = (
            start
            + WINDOW_SAMPLES
        )

        window = data[
            :,
            start:end
        ]

        window = zscore_window(
            window
        ).astype(
            np.float32
        )

        windows.append(
            window
        )

    if not windows:

        raise ValueError(
            "The EEG recording is shorter than 2 seconds."
        )

    return np.stack(
        windows
    )


# ============================================================
# PREDICT EEG WINDOWS
# ============================================================

def predict_windows(
    model,
    windows,
    device
):
    """
    Predict every EEG window.
    """

    tensor = torch.tensor(
        windows,
        dtype=torch.float32
    ).to(device)

    all_probabilities = []

    batch_size = 64

    with torch.no_grad():

        for start in range(
            0,
            len(tensor),
            batch_size
        ):

            batch = tensor[
                start:start + batch_size
            ]

            logits = model(
                batch
            )

            probabilities = F.softmax(
                logits,
                dim=1
            )

            all_probabilities.append(
                probabilities
                .cpu()
                .numpy()
            )

    return np.concatenate(
        all_probabilities,
        axis=0
    )


# ============================================================
# PROBABILITY TIMELINE
# ============================================================

def plot_probability_timeline(
    probabilities,
    class_names
):
    """
    Plot prediction probabilities across
    the complete recording.
    """

    time = (
        np.arange(
            len(probabilities)
        )
        * WINDOW_SECONDS
    )

    fig, ax = plt.subplots(
        figsize=(12, 5)
    )

    for class_index, class_name in enumerate(
        class_names
    ):

        ax.plot(
            time,
            probabilities[:, class_index],
            label=class_name
        )

    ax.set_title(
        "EEG Prediction Probability Timeline"
    )

    ax.set_xlabel(
        "Time (seconds)"
    )

    ax.set_ylabel(
        "Probability"
    )

    ax.set_ylim(
        0,
        1
    )

    ax.grid(
        True,
        alpha=0.3
    )

    ax.legend()

    fig.tight_layout()

    return fig


# ============================================================
# DETECT HIGH-PROBABILITY ICTAL WINDOWS
# ============================================================

def detect_ictal_windows(
    probabilities,
    class_names,
    threshold=0.50
):
    """
    Find windows where Ictal probability
    is >= threshold.
    """

    if "Ictal" not in class_names:

        return []

    ictal_index = class_names.index(
        "Ictal"
    )

    ictal_probability = probabilities[
        :,
        ictal_index
    ]

    return np.where(
        ictal_probability >= threshold
    )[0]


# ============================================================
# MERGE CONSECUTIVE WINDOWS INTO EVENTS
# ============================================================

def create_events(
    detected_indices,
    probabilities,
    class_names
):
    """
    Merge consecutive high-probability windows
    into larger periods.
    """

    if len(detected_indices) == 0:

        return []

    ictal_index = class_names.index(
        "Ictal"
    )

    events = []

    start_index = detected_indices[0]
    previous_index = detected_indices[0]

    for index in detected_indices[1:]:

        if index == previous_index + 1:

            previous_index = index

        else:

            start_time = (
                start_index
                * WINDOW_SECONDS
            )

            end_time = (
                (previous_index + 1)
                * WINDOW_SECONDS
            )

            peak_probability = float(
                np.max(
                    probabilities[
                        start_index:
                        previous_index + 1,
                        ictal_index
                    ]
                )
            )

            events.append(
                {
                    "start": start_time,
                    "end": end_time,
                    "duration": (
                        end_time
                        - start_time
                    ),
                    "peak_probability":
                        peak_probability,
                }
            )

            start_index = index
            previous_index = index

    # Final event

    start_time = (
        start_index
        * WINDOW_SECONDS
    )

    end_time = (
        (previous_index + 1)
        * WINDOW_SECONDS
    )

    peak_probability = float(
        np.max(
            probabilities[
                start_index:
                previous_index + 1,
                ictal_index
            ]
        )
    )

    events.append(
        {
            "start": start_time,
            "end": end_time,
            "duration": (
                end_time
                - start_time
            ),
            "peak_probability":
                peak_probability,
        }
    )

    return events


# ============================================================
# FORMAT TIME
# ============================================================

def format_time(seconds):
    """
    Convert seconds to MM:SS.
    """

    seconds = int(
        round(seconds)
    )

    minutes = seconds // 60
    remaining_seconds = seconds % 60

    return (
        f"{minutes:02d}:{remaining_seconds:02d}"
    )


# ============================================================
# MODEL PERFORMANCE INFORMATION
# ============================================================

def get_model_metrics(
    dataset_name
):
    """
    Training/test performance obtained from
    the project's CNN experiments.
    """

    if dataset_name == "Bonn":

        return {
            "Test Accuracy": "92.00%",
            "Macro F1 Score": "0.92",
            "Ictal Recall": "98.00%",
            "Model Used": "CNN",
        }

    if dataset_name == "CHB-MIT":

        return {
            "Test Accuracy": "78.99%",
            "Macro F1 Score": "0.81",
            "Ictal Recall": "100.00%",
            "Model Used": "CNN",
        }

    return {
        "Model Used": "CNN"
    }


# ============================================================
# MAIN APPLICATION
# ============================================================

uploaded_file = st.file_uploader(
    "Upload an EEG recording",
    type=[
        "edf",
        "txt"
    ]
)


if uploaded_file is not None:

    st.success(
        f"Uploaded: {uploaded_file.name}"
    )

    try:

        # ====================================================
        # LOAD EEG FILE
        # ====================================================

        file_extension = (
            os.path.splitext(
                uploaded_file.name
            )[1]
            .lower()
        )

        if file_extension == ".edf":

            raw_data, channel_names, original_sf = (
                read_edf_eeg(
                    uploaded_file
                )
            )

        elif file_extension == ".txt":

            raw_data, channel_names, original_sf = (
                read_txt_eeg(
                    uploaded_file
                )
            )

        else:

            st.error(
                "Unsupported file type."
            )

            st.stop()

        # ====================================================
        # RECORDING INFORMATION
        # ====================================================

        n_channels = raw_data.shape[0]

        original_duration_seconds = (
            raw_data.shape[1]
            / original_sf
        )

        # ====================================================
        # DETECT DATASET
        # ====================================================

        if n_channels == 1:

            dataset_name = "Bonn"

            class_names = BONN_CLASSES

            model_path = (
                "models/cnn_bonn.pt"
            )

        elif n_channels == 23:

            dataset_name = "CHB-MIT"

            class_names = CHB_CLASSES

            model_path = (
                "models/cnn_chb.pt"
            )

        else:

            st.error(
                f"""
Unsupported EEG channel count: {n_channels}

This prototype currently supports:

• 1 channel → Bonn
• 23 channels → CHB-MIT
"""
            )

            st.stop()

        # ====================================================
        # RECORDING INFORMATION DISPLAY
        # ====================================================

        st.subheader(
            "📋 Recording Information"
        )

        col1, col2, col3, col4 = st.columns(4)

        with col1:

            st.metric(
                "Dataset",
                dataset_name
            )

        with col2:

            st.metric(
                "EEG Channels",
                n_channels
            )

        with col3:

            st.metric(
                "Sampling Rate",
                f"{original_sf:.2f} Hz"
            )

        with col4:

            st.metric(
                "Duration",
                format_time(
                    original_duration_seconds
                )
            )

        with st.expander(
            "View EEG Channels"
        ):

            st.write(
                channel_names
            )

        # ====================================================
        # PREPROCESSING
        # ====================================================

        with st.spinner(
            "Preprocessing EEG..."
        ):

            processed_data = preprocess_eeg(
                raw_data,
                original_sf
            )

        st.success(
            "EEG preprocessing completed."
        )

        # ====================================================
        # CREATE WINDOWS
        # ====================================================

        windows = create_windows(
            processed_data
        )

        st.write(
            f"Created **{len(windows)}** "
            f"non-overlapping {WINDOW_SECONDS}-second "
            f"EEG windows."
        )

        # ====================================================
        # LOAD CNN
        # ====================================================

        with st.spinner(
            "Loading trained CNN..."
        ):

            model, device = load_model(
                model_path,
                n_channels,
                len(class_names)
            )

        st.info(
            f"Model running on: **{device}**"
        )

        # ====================================================
        # PREDICT
        # ====================================================

        with st.spinner(
            "Analyzing EEG..."
        ):

            probabilities = predict_windows(
                model,
                windows,
                device
            )

        # ====================================================
        # OVERALL PREDICTION
        # ====================================================

        average_probabilities = (
            probabilities.mean(
                axis=0
            )
        )

        predicted_class = int(
            np.argmax(
                average_probabilities
            )
        )

        predicted_label = class_names[
            predicted_class
        ]

        confidence = float(
            average_probabilities[
                predicted_class
            ]
        )

        # ====================================================
        # AI RESULT
        # ====================================================

        st.header(
            "🧠 Overall AI Result"
        )

        result_col1, result_col2 = (
            st.columns(2)
        )

        with result_col1:

            st.metric(
                "AI Prediction",
                predicted_label
            )

        with result_col2:

            st.metric(
                "Model Confidence",
                f"{confidence * 100:.2f}%"
            )

        st.info(
            f"""
The model classified the analyzed recording as
**{predicted_label}** based on the average prediction
probabilities across the EEG windows.

This is an AI/model prediction and is not a medical diagnosis.
"""
        )

        # ====================================================
        # PROBABILITY TABLE
        # ====================================================

        st.subheader(
            "Probability of Each EEG State"
        )

        probability_table = []

        for class_name, probability in zip(
            class_names,
            average_probabilities
        ):

            probability_table.append(
                {
                    "EEG State": class_name,
                    "Probability":
                        f"{probability * 100:.2f}%"
                }
            )

        st.table(
            probability_table
        )

        # ====================================================
        # OVERALL PROBABILITY GRAPH
        # ====================================================

        probability_fig, probability_ax = (
            plt.subplots(
                figsize=(8, 5)
            )
        )

        bars = probability_ax.bar(
            class_names,
            average_probabilities
        )

        probability_ax.set_title(
            "Overall Model Prediction"
        )

        probability_ax.set_ylabel(
            "Probability"
        )

        probability_ax.set_ylim(
            0,
            1
        )

        probability_ax.grid(
            axis="y",
            alpha=0.3
        )

        for bar, value in zip(
            bars,
            average_probabilities
        ):

            probability_ax.text(
                bar.get_x()
                + bar.get_width() / 2,
                value + 0.02,
                f"{value * 100:.1f}%",
                ha="center"
            )

        probability_fig.tight_layout()

        st.pyplot(
            probability_fig
        )

        # ====================================================
        # PROBABILITY TIMELINE
        # ====================================================

        st.subheader(
            "📈 EEG Prediction Probability Timeline"
        )

        timeline_fig = (
            plot_probability_timeline(
                probabilities,
                class_names
            )
        )

        st.pyplot(
            timeline_fig
        )

        # ====================================================
        # DETECT POSSIBLE ICTAL EVENTS
        # ====================================================

        st.subheader(
            "⚡ Detected High-Probability Periods"
        )

        detected_indices = (
            detect_ictal_windows(
                probabilities,
                class_names,
                threshold=0.50
            )
        )

        detected_events = create_events(
            detected_indices,
            probabilities,
            class_names
        )

        if detected_events:

            st.warning(
                f"{len(detected_events)} "
                "high-probability seizure-related "
                "period(s) detected."
            )

            for number, event in enumerate(
                detected_events,
                start=1
            ):

                st.write(
                    f"""
**Event {number}**

Start: **{format_time(event["start"])}**

End: **{format_time(event["end"])}**

Duration: **{event["duration"]:.1f} seconds**

Peak ictal probability:
**{event["peak_probability"] * 100:.2f}%**
"""
                )

        else:

            st.info(
                """
No EEG windows crossed the current
0.50 ictal-probability threshold.
"""
            )

        # ====================================================
        # REPRESENTATIVE WINDOW FOR XAI
        # ====================================================

        representative_index = int(
            np.argmax(
                probabilities[
                    :,
                    predicted_class
                ]
            )
        )

        representative_window = (
            windows[
                representative_index
            ]
        )

        # ====================================================
        # SHAP BACKGROUND
        # ====================================================

        background_count = min(
            8,
            len(windows)
        )

        background_windows = (
            windows[
                :background_count
            ]
        )

        # ====================================================
        # EXPLAINABLE AI
        # ====================================================

        st.header(
            "🔍 Explainable AI (XAI)"
        )

        st.write(
            """
SHAP explains which parts of the EEG signal influenced
the CNN prediction.

A higher SHAP importance means the model relied more
strongly on that signal for this particular prediction.

It does not establish the anatomical origin of a seizure.
"""
        )

        with st.spinner(
            """
Generating SHAP explanation...
This may take some time on CPU.
"""
        ):

            explanation = explain_prediction(
                model=model,
                sample=representative_window,
                device=device,
                background=background_windows
            )

        # ====================================================
        # TOP CHANNELS
        # ====================================================

        top_channels = get_top_channels(
            explanation[
                "channel_importance"
            ],
            channel_names,
            top_n=min(
                10,
                len(channel_names)
            )
        )

        # ====================================================
        # TOP TIME REGIONS
        # ====================================================

        top_time_regions = (
            get_top_time_regions(
                explanation[
                    "time_importance"
                ],
                TARGET_SAMPLING_RATE,
                top_n=5
            )
        )

        # ====================================================
        # CREATE XAI FIGURES
        # ====================================================

        xai_figures = (
            create_xai_visualizations(
                sample=representative_window,
                explanation=explanation,
                sampling_rate=TARGET_SAMPLING_RATE,
                channel_names=channel_names,
                class_names=class_names
            )
        )

        # ====================================================
        # XAI PREDICTION
        # ====================================================

        xai_predicted_class = (
            explanation[
                "predicted_class"
            ]
        )

        xai_predicted_label = (
            class_names[
                xai_predicted_class
            ]
        )

        st.write(
            f"""
**Explained representative window:**
{xai_predicted_label}

**Window position in recording:**
{format_time(
    representative_index * WINDOW_SECONDS
)}
"""
        )

        # ====================================================
        # XAI GRAPH 1
        # ====================================================

        st.subheader(
            "1️⃣ EEG Waveform"
        )

        st.pyplot(
            xai_figures["waveform"]
        )

        # ====================================================
        # XAI GRAPH 2
        # ====================================================

        st.subheader(
            "2️⃣ SHAP Importance Over Time"
        )

        st.pyplot(
            xai_figures[
                "time_importance"
            ]
        )

        # ====================================================
        # XAI GRAPH 3
        # ====================================================

        st.subheader(
            "3️⃣ Important EEG Channels"
        )

        st.pyplot(
            xai_figures[
                "channel_importance"
            ]
        )

        # ====================================================
        # CHANNEL EXPLANATION
        # ====================================================

        st.write(
            """
### What do the important channels mean?
"""
        )

        if top_channels:

            strongest_channel = (
                top_channels[0]["channel"]
            )

            st.write(
                f"""
The model relied strongly on information from
**{strongest_channel}** for this particular prediction.

This means the signal from this channel contained
information that was useful to the model.

It does **not** mean that a seizure originated
from this channel.
"""
            )

        # ====================================================
        # CHANNEL TABLE
        # ====================================================

        st.write(
            "**Top channels influencing the prediction:**"
        )

        for item in top_channels:

            st.write(
                f"- **{item['channel']}** — "
                f"{item['importance']:.4f} relative importance"
            )

        # ====================================================
        # XAI GRAPH 4 — HEATMAP
        # ====================================================

        if n_channels > 1:

            st.subheader(
                "4️⃣ SHAP Channel × Time Heatmap"
            )

            st.pyplot(
                xai_figures[
                    "shap_heatmap"
                ]
            )

        # ====================================================
        # XAI GRAPH 5
        # ====================================================

        st.subheader(
            "5️⃣ Explained Prediction Probabilities"
        )

        st.pyplot(
            xai_figures[
                "probabilities"
            ]
        )

        # ====================================================
        # IMPORTANT TIME REGIONS
        # ====================================================

        st.subheader(
            "⏱️ Most Important Time Regions"
        )

        for region in top_time_regions:

            st.write(
                f"""
**{format_time(region["start_seconds"])}**
→
**{format_time(region["end_seconds"])}**

Relative importance:
**{region["importance"]:.4f}**
"""
            )

        # ====================================================
        # PLAIN-LANGUAGE XAI MESSAGE
        # ====================================================

        st.info(
            """
### How to understand this explanation

The AI has identified EEG signals and time regions
that were particularly useful when making its prediction.

This tells us **what information the model relied on**.

It does not prove that a seizure occurred, nor does it
prove where a seizure originated in the brain.
"""
        )

        # ====================================================
        # MODEL PERFORMANCE
        # ====================================================

        model_metrics = get_model_metrics(
            dataset_name
        )

        st.header(
            "📊 Model Performance"
        )

        performance_columns = st.columns(
            len(model_metrics)
        )

        for column, (
            metric_name,
            metric_value
        ) in zip(
            performance_columns,
            model_metrics.items()
        ):

            with column:

                st.metric(
                    metric_name,
                    metric_value
                )

        # ====================================================
        # GEMINI REPORT
        # ====================================================

        st.header(
            "📝 AI-Generated Human-Readable Report"
        )

        gemini_report = None

        if not os.getenv(
            "GEMINI_API_KEY"
        ):

            st.warning(
                """
GEMINI_API_KEY is not configured.

The EEG prediction and XAI results are working,
but Gemini cannot generate the natural-language
report until the API key is configured.
"""
            )

        else:

            with st.spinner(
                "Generating plain-language report with Gemini..."
            ):

                try:

                    gemini_report = (
                        generate_gemini_report(
                            dataset_name=dataset_name,
                            model_name="CNN",
                            predicted_class=predicted_label,
                            probabilities=average_probabilities,
                            class_names=class_names,
                            top_channels=top_channels,
                            top_time_regions=top_time_regions,
                            detected_events=detected_events,
                            recording_name=uploaded_file.name,
                            duration_seconds=(
                                original_duration_seconds
                            ),
                            n_channels=n_channels,
                            sampling_rate=(
                                TARGET_SAMPLING_RATE
                            ),
                        )
                    )

                    st.markdown(
                        gemini_report
                    )

                except Exception as e:

                    st.error(
                        f"Gemini report error: {e}"
                    )

                    gemini_report = (
                        "Gemini report could not "
                        "be generated."
                    )

        # ====================================================
        # WORD REPORT
        # ====================================================

        st.header(
            "📄 Download Complete Word Report"
        )

        # Do not put the one-channel heatmap into
        # the Bonn report.
        report_figures = dict(
            xai_figures
        )

        if n_channels == 1:

            report_figures.pop(
                "shap_heatmap",
                None
            )

        try:

            word_report = create_word_report(
                dataset_name=dataset_name,
                model_name="CNN",
                predicted_class=predicted_label,
                probabilities=average_probabilities,
                class_names=class_names,
                top_channels=top_channels,
                top_time_regions=top_time_regions,
                gemini_report=(
                    gemini_report
                    if gemini_report
                    else
                    "Gemini report is unavailable because the API key has not been configured."
                ),
                detected_events=detected_events,
                recording_name=uploaded_file.name,
                duration_seconds=(
                    original_duration_seconds
                ),
                n_channels=n_channels,
                sampling_rate=(
                    TARGET_SAMPLING_RATE
                ),
                figures=report_figures,
                model_metrics=model_metrics,
            )

            st.success(
                "Word report generated successfully."
            )

            st.download_button(
                label="📥 Download EEG Analysis Report",
                data=word_report.getvalue(),
                file_name=(
                    "EEG_Analysis_Report.docx"
                ),
                mime=(
                    "application/vnd.openxmlformats-"
                    "officedocument.wordprocessingml.document"
                ),
            )

        except Exception as e:

            st.error(
                f"Word report generation error: {e}"
            )

            st.exception(e)

        # ====================================================
        # FINAL DISCLAIMER
        # ====================================================

        st.divider()

        st.caption(
            """
This system is an academic/research prototype.
AI predictions and XAI visualizations are not a
medical diagnosis and should not be used as a
substitute for professional clinical evaluation.
"""
        )

    except Exception as e:

        st.error(
            "An error occurred while processing the EEG file."
        )

        st.exception(e)