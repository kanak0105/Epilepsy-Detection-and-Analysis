import numpy as np
import torch
import shap
import matplotlib.pyplot as plt
import plotly.graph_objects as go


# ============================================================
# SHAP VALUE HANDLING
# ============================================================

def _convert_shap_values(shap_values, class_index):
    """
    Converts SHAP output into a simple shape:

        (channels, time)

    This handles different SHAP versions/output formats.
    """

    if isinstance(shap_values, list):
        # Old SHAP: list of arrays, one per class
        values = np.asarray(shap_values[class_index])
        # Shape may be (1, channels, time); squeeze batch dim
        if values.ndim == 3 and values.shape[0] == 1:
            values = values[0]

    else:
        values = np.asarray(shap_values)

        if values.ndim == 4:
            # (batch, channels, time, classes) — pick first sample & class
            values = values[0, :, :, class_index]

        elif values.ndim == 3:
            if values.shape[0] == 1:
                # (1, channels, time) — squeeze batch
                values = values[0]
            elif values.shape[-1] > 1:
                # (channels, time, classes) — pick class axis last
                values = values[:, :, class_index]
            # else: already (channels, time)

        # values.ndim == 2 is already (channels, time) — no action needed

    return np.asarray(values)


# ============================================================
# MAIN SHAP EXPLANATION
# ============================================================

def explain_prediction(model, sample, device, background=None):
    """
    Generate SHAP explanation for one EEG sample.

    Returns a dict with keys:
        predicted_class, probabilities, shap_values,
        channel_importance, time_importance, error (str or None)

    On any SHAP failure, returns a safe dummy result instead of
    crashing; the 'error' key will contain the exception message.
    """

    model.eval()

    # --------------------------------------------------------
    # Prepare input
    # --------------------------------------------------------

    sample = np.asarray(sample, dtype=np.float32)

    sample_tensor = (
        torch.tensor(sample, dtype=torch.float32)
        .unsqueeze(0)
        .to(device)
    )

    # --------------------------------------------------------
    # Model prediction (always runs — independent of SHAP)
    # --------------------------------------------------------

    with torch.no_grad():
        logits = model(sample_tensor)
        probabilities = torch.softmax(logits, dim=1)

    predicted_class = int(
        torch.argmax(probabilities, dim=1).item()
    )

    probability_values = (
        probabilities[0]
        .detach()
        .cpu()
        .numpy()
    )

    n_channels = sample.shape[0]
    n_time = sample.shape[1]

    # --------------------------------------------------------
    # SHAP computation (inside try — app never crashes on failure)
    # --------------------------------------------------------

    shap_error = None

    try:
        # Background for SHAP
        if background is None:
            background = sample[np.newaxis, ...]

        background = np.asarray(background, dtype=np.float32)

        # Keep SHAP lightweight (max 8 background samples)
        if background.shape[0] > 8:
            background = background[:8]

        background_tensor = (
            torch.tensor(background, dtype=torch.float32)
            .to(device)
        )

        explainer = shap.GradientExplainer(
            model,
            background_tensor
        )

        shap_values = explainer.shap_values(sample_tensor)

        shap_array = _convert_shap_values(
            shap_values,
            predicted_class
        )

        # Remove unnecessary batch dimensions
        if shap_array.ndim == 3 and shap_array.shape[0] == 1:
            shap_array = shap_array[0]

        shap_array = np.asarray(shap_array)

        if shap_array.ndim != 2:
            raise ValueError(
                f"Unexpected SHAP shape after conversion: {shap_array.shape}. "
                "Expected (channels, time)."
            )

    except Exception as exc:
        # Return zero-valued SHAP arrays so the app continues
        shap_error = str(exc)
        shap_array = np.zeros((n_channels, n_time), dtype=np.float32)

    # --------------------------------------------------------
    # Importance calculations
    # --------------------------------------------------------

    absolute_shap = np.abs(shap_array)

    # Importance of each EEG channel
    channel_importance = absolute_shap.mean(axis=1)

    # Importance at each time point
    time_importance = absolute_shap.mean(axis=0)

    # Normalize channel importance
    max_channel = channel_importance.max()

    if max_channel > 0:
        normalized_channel_importance = (
            channel_importance / max_channel
        )
    else:
        normalized_channel_importance = channel_importance

    # Normalize time importance
    max_time = time_importance.max()

    if max_time > 0:
        normalized_time_importance = (
            time_importance / max_time
        )
    else:
        normalized_time_importance = time_importance

    return {
        "predicted_class": predicted_class,
        "probabilities": probability_values,
        "shap_values": shap_array,
        "channel_importance": normalized_channel_importance,
        "time_importance": normalized_time_importance,
        "shap_error": shap_error,
    }


# ============================================================
# TOP CHANNELS
# ============================================================

def get_top_channels(
    channel_importance,
    channel_names,
    top_n=5
):
    """
    Return the most important EEG channels.
    """

    ranking = np.argsort(
        channel_importance
    )[::-1]

    results = []

    for index in ranking[:top_n]:

        results.append(
            {
                "channel": channel_names[index],
                "importance": float(
                    channel_importance[index]
                )
            }
        )

    return results


# ============================================================
# TOP TIME REGIONS
# ============================================================

def get_top_time_regions(
    time_importance,
    sampling_rate,
    top_n=5,
    region_seconds=0.25
):
    """
    Divide the EEG signal into small time regions
    and find the most important regions.
    """

    region_samples = max(
        1,
        int(region_seconds * sampling_rate)
    )

    regions = []

    for start in range(
        0,
        len(time_importance),
        region_samples
    ):

        end = min(
            start + region_samples,
            len(time_importance)
        )

        score = float(
            np.mean(
                time_importance[start:end]
            )
        )

        regions.append(
            {
                "start_seconds": start / sampling_rate,
                "end_seconds": end / sampling_rate,
                "importance": score
            }
        )

    regions.sort(
        key=lambda x: x["importance"],
        reverse=True
    )

    return regions[:top_n]


# ============================================================
# GRAPH 1: EEG WAVEFORM
# ============================================================

def plot_eeg_waveform(
    sample,
    sampling_rate,
    channel_names=None,
    max_channels=6
):
    """
    Plot EEG waveform.

    For Bonn:
        one channel is displayed.

    For CHB-MIT:
        up to 6 channels are displayed.
    """

    sample = np.asarray(sample)

    if sample.ndim == 1:
        sample = sample[np.newaxis, :]

    channels = sample.shape[0]
    samples = sample.shape[1]

    time = np.arange(samples) / sampling_rate

    display_channels = min(
        channels,
        max_channels
    )

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    for i in range(display_channels):

        name = (
            channel_names[i]
            if channel_names is not None
            and i < len(channel_names)
            else f"Channel {i + 1}"
        )

        ax.plot(
            time,
            sample[i],
            label=name
        )

    ax.set_title(
        "EEG Waveform of Analyzed Segment"
    )

    ax.set_xlabel(
        "Time (seconds)"
    )

    ax.set_ylabel(
        "Normalized EEG Amplitude"
    )

    ax.grid(
        True,
        alpha=0.3
    )

    if display_channels <= 6:
        ax.legend(
            loc="upper right"
        )

    fig.tight_layout()

    return fig


# ============================================================
# GRAPH 2: SHAP IMPORTANCE OVER TIME
# ============================================================

def plot_shap_time_importance(
    time_importance,
    sampling_rate
):
    """
    Plot SHAP importance over time.
    """

    time = (
        np.arange(len(time_importance))
        / sampling_rate
    )

    fig, ax = plt.subplots(
        figsize=(12, 4)
    )

    ax.plot(
        time,
        time_importance
    )

    ax.fill_between(
        time,
        time_importance,
        alpha=0.3
    )

    ax.set_title(
        "SHAP Importance Over Time"
    )

    ax.set_xlabel(
        "Time (seconds)"
    )

    ax.set_ylabel(
        "Relative Importance"
    )

    ax.grid(
        True,
        alpha=0.3
    )

    fig.tight_layout()

    return fig


# ============================================================
# GRAPH 3: CHANNEL IMPORTANCE
# ============================================================

def plot_channel_importance(
    channel_importance,
    channel_names,
    top_n=10
):
    """
    Plot the most important EEG channels.
    """

    channel_importance = np.asarray(
        channel_importance
    )

    ranking = np.argsort(
        channel_importance
    )[::-1]

    ranking = ranking[:top_n]

    names = [
        channel_names[i]
        for i in ranking
    ]

    values = [
        channel_importance[i]
        for i in ranking
    ]

    # Reverse so highest appears at top
    names = names[::-1]
    values = values[::-1]

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.barh(
        names,
        values
    )

    ax.set_title(
        "Most Important EEG Channels"
    )

    ax.set_xlabel(
        "Relative SHAP Importance"
    )

    ax.grid(
        axis="x",
        alpha=0.3
    )

    fig.tight_layout()

    return fig


# ============================================================
# GRAPH 4: SHAP HEATMAP
# ============================================================

def plot_shap_heatmap(
    shap_values,
    channel_names,
    sampling_rate
):
    """
    Create channel × time SHAP heatmap.

    This is especially useful for CHB-MIT
    multi-channel EEG.
    """

    shap_values = np.asarray(
        shap_values
    )

    if shap_values.ndim != 2:
        raise ValueError(
            "SHAP values must have shape "
            "(channels, time)."
        )

    channels = shap_values.shape[0]
    samples = shap_values.shape[1]

    duration = samples / sampling_rate

    fig_height = max(
        5,
        channels * 0.35
    )

    fig, ax = plt.subplots(
        figsize=(12, fig_height)
    )

    image = ax.imshow(
        np.abs(shap_values),
        aspect="auto",
        interpolation="nearest",
        extent=[
            0,
            duration,
            channels,
            0
        ]
    )

    ax.set_title(
        "SHAP Channel × Time Importance"
    )

    ax.set_xlabel(
        "Time (seconds)"
    )

    ax.set_ylabel(
        "EEG Channel"
    )

    if channel_names is not None:

        ax.set_yticks(
            np.arange(channels) + 0.5
        )

        ax.set_yticklabels(
            channel_names
        )

    fig.colorbar(
        image,
        ax=ax,
        label="Absolute SHAP Importance"
    )

    fig.tight_layout()

    return fig


# ============================================================
# GRAPH 5: PREDICTION PROBABILITY
# ============================================================

def plot_prediction_probabilities(
    probabilities,
    class_names
):
    """
    Plot model prediction probabilities as a dark-themed Plotly
    bar chart matching the Confidence Timeline style.
    Returns a plotly.graph_objects.Figure.
    """

    probabilities = np.asarray(probabilities, dtype=np.float32)

    color_map = {
        "Ictal":      "#f43f5e",
        "Preictal":   "#f59e0b",
        "Interictal": "#3b82f6",
        "Healthy":    "#10b981",
    }
    colors = [color_map.get(cls, "#6366f1") for cls in class_names]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=list(class_names),
            y=(probabilities * 100).tolist(),
            text=[f"{v * 100:.1f}%" for v in probabilities],
            textposition="outside",
            marker=dict(color=colors, cornerradius=8),
            hovertemplate="<b>State: %{x}</b><br>Probability: <b>%{y:.2f}%</b><extra></extra>",
        )
    )

    fig.update_layout(
        title="<b>AI Prediction Confidence — Representative Window</b>",
        xaxis_title="Detected State",
        yaxis_title="Probability (%)",
        yaxis=dict(range=[0, 115]),
        showlegend=False,
        height=400,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.4)",
        font=dict(color="#cbd5e1", family="Inter, sans-serif"),
        margin=dict(l=45, r=25, t=55, b=45),
        hoverlabel=dict(
            bgcolor="#1e293b",
            bordercolor="#475569",
            font=dict(color="#f8fafc", size=13),
        ),
    )
    fig.update_xaxes(
        gridcolor="rgba(148,163,184,0.1)",
        zerolinecolor="rgba(148,163,184,0.1)",
    )
    fig.update_yaxes(
        gridcolor="rgba(148,163,184,0.1)",
        zerolinecolor="rgba(148,163,184,0.1)",
    )

    return fig


# ============================================================
# CREATE ALL XAI GRAPHS
# ============================================================

def create_xai_visualizations(
    sample,
    explanation,
    sampling_rate,
    channel_names,
    class_names
):
    """
    Create all XAI graphs for the Streamlit application
    and Word report.
    """

    figures = {}

    # EEG waveform
    figures["waveform"] = plot_eeg_waveform(
        sample=sample,
        sampling_rate=sampling_rate,
        channel_names=channel_names
    )

    # SHAP time importance
    figures["time_importance"] = (
        plot_shap_time_importance(
            time_importance=explanation[
                "time_importance"
            ],
            sampling_rate=sampling_rate
        )
    )

    # Channel importance
    figures["channel_importance"] = (
        plot_channel_importance(
            channel_importance=explanation[
                "channel_importance"
            ],
            channel_names=channel_names
        )
    )

    # CHB-MIT heatmap
    figures["shap_heatmap"] = (
        plot_shap_heatmap(
            shap_values=explanation[
                "shap_values"
            ],
            channel_names=channel_names,
            sampling_rate=sampling_rate
        )
    )

    # Prediction probabilities
    figures["probabilities"] = (
        plot_prediction_probabilities(
            probabilities=explanation[
                "probabilities"
            ],
            class_names=class_names
        )
    )

    return figures