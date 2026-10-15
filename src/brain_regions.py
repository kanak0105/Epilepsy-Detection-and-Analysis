"""
brain_regions.py
================
Maps EEG channel names to approximate scalp regions using the
standard 10-20 / 10-10 system, then groups SHAP channel-importance
scores by region for display.

Terminology note
----------------
"Brain regions" in this module refer to **approximate scalp
electrode locations** used in EEG research.  They do NOT indicate
seizure origin, damaged tissue, or clinical brain areas.  Scalp
EEG provides only a coarse spatial approximation of underlying
neural activity.

Supported channel-name formats
-------------------------------
- Standard 10-20 electrode labels            e.g. "FP1", "T7", "CZ"
- Bipolar pairs (electrode minus electrode)  e.g. "FP1-F7", "FZ-CZ"
- Mixed-case and hyphenated variants         e.g. "fp1-F7", "Fp1-F7"

Any name that does not resolve to a known electrode is labeled
"Unknown / Non-standard".
"""

import re
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for Streamlit
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch


# ============================================================
# 1.  STANDARD 10-20 ELECTRODE → REGION MAPPING
# ============================================================

#: Maps every recognised 10-20 / 10-10 electrode label (uppercase,
#: no hyphens) to a canonical brain-region string.
ELECTRODE_REGION: dict[str, str] = {
    # ── Frontal polar ──────────────────────────────────────
    "FP1": "Frontal",  "FP2": "Frontal",
    "FPZ": "Frontal",

    # ── Frontal ────────────────────────────────────────────
    "F1":  "Frontal",  "F2":  "Frontal",
    "F3":  "Frontal",  "F4":  "Frontal",
    "F5":  "Frontal",  "F6":  "Frontal",
    "F7":  "Frontal",  "F8":  "Frontal",
    "FZ":  "Frontal",

    # ── Fronto-temporal ────────────────────────────────────
    "AF3": "Frontal",  "AF4": "Frontal",
    "AF7": "Frontal",  "AF8": "Frontal",
    "AFZ": "Frontal",

    # ── Fronto-temporal special sites ─────────────────────
    "FT7": "Frontal-Temporal",  "FT8": "Frontal-Temporal",
    "FT9": "Frontal-Temporal",  "FT10":"Frontal-Temporal",
    "FCZ": "Frontal-Central",
    "FC1": "Frontal-Central",   "FC2": "Frontal-Central",
    "FC3": "Frontal-Central",   "FC4": "Frontal-Central",
    "FC5": "Frontal-Central",   "FC6": "Frontal-Central",

    # ── Central ────────────────────────────────────────────
    "C1":  "Central",  "C2":  "Central",
    "C3":  "Central",  "C4":  "Central",
    "C5":  "Central",  "C6":  "Central",
    "CZ":  "Central",

    # ── Centro-parietal ───────────────────────────────────
    "CP1": "Central-Parietal",  "CP2": "Central-Parietal",
    "CP3": "Central-Parietal",  "CP4": "Central-Parietal",
    "CP5": "Central-Parietal",  "CP6": "Central-Parietal",
    "CPZ": "Central-Parietal",

    # ── Temporal (standard and extended) ──────────────────
    "T3":  "Temporal",  "T4":  "Temporal",   # older 10-20 labels
    "T5":  "Temporal",  "T6":  "Temporal",   # older 10-20 labels
    "T7":  "Temporal",  "T8":  "Temporal",   # new 10-10 labels
    "T9":  "Temporal",  "T10": "Temporal",
    "TP7": "Temporal",  "TP8": "Temporal",
    "TP9": "Temporal",  "TP10":"Temporal",

    # ── Parietal ───────────────────────────────────────────
    "P1":  "Parietal",  "P2":  "Parietal",
    "P3":  "Parietal",  "P4":  "Parietal",
    "P5":  "Parietal",  "P6":  "Parietal",
    "P7":  "Parietal",  "P8":  "Parietal",
    "PZ":  "Parietal",

    # ── Parieto-occipital ─────────────────────────────────
    "PO3": "Parieto-Occipital", "PO4": "Parieto-Occipital",
    "PO7": "Parieto-Occipital", "PO8": "Parieto-Occipital",
    "POZ": "Parieto-Occipital",

    # ── Occipital ─────────────────────────────────────────
    "O1":  "Occipital",  "O2":  "Occipital",
    "OZ":  "Occipital",  "IZ":  "Occipital",

    # ── Mastoid / reference ───────────────────────────────
    "M1":  "Mastoid",  "M2":  "Mastoid",
    "A1":  "Mastoid",  "A2":  "Mastoid",
}

#: Colour palette for each region (filled scalp-head silhouette).
REGION_COLORS: dict[str, str] = {
    "Frontal":            "#6366f1",   # indigo
    "Frontal-Temporal":   "#8b5cf6",   # violet
    "Frontal-Central":    "#a78bfa",   # light violet
    "Central":            "#06b6d4",   # cyan
    "Central-Parietal":   "#22d3ee",   # light cyan
    "Temporal":           "#f59e0b",   # amber
    "Parietal":           "#10b981",   # emerald
    "Parieto-Occipital":  "#34d399",   # light emerald
    "Occipital":          "#f43f5e",   # rose
    "Mastoid":            "#94a3b8",   # slate
    "Unknown / Non-standard": "#64748b",   # muted
}

#: Approximate (x, y) scalp coordinates for every electrode in the
#: 10-20 / 10-10 system, normalised to a unit circle (nose at top).
#: Positive y → anterior;  positive x → right hemisphere.
ELECTRODE_XY: dict[str, tuple[float, float]] = {
    # Frontal polar
    "FP1": (-0.28, 0.88),  "FP2": (0.28, 0.88),  "FPZ": (0.0, 0.90),
    # Frontal
    "F7": (-0.70, 0.55),   "F3": (-0.40, 0.55),
    "FZ": ( 0.00, 0.58),
    "F4": ( 0.40, 0.55),   "F8": ( 0.70, 0.55),
    "F1": (-0.20, 0.58),   "F2": ( 0.20, 0.58),
    "F5": (-0.56, 0.55),   "F6": ( 0.56, 0.55),
    # Fronto-temporal
    "FT7":(-0.82, 0.38),   "FT8":( 0.82, 0.38),
    "FT9":(-0.92, 0.20),   "FT10":(0.92, 0.20),
    # Fronto-central
    "FC3":(-0.35, 0.32),   "FC4":( 0.35, 0.32),
    "FC1":(-0.18, 0.33),   "FC2":( 0.18, 0.33),
    "FCZ":( 0.00, 0.35),
    "FC5":(-0.56, 0.30),   "FC6":( 0.56, 0.30),
    # Central
    "T7": (-0.90, 0.00),   "C3": (-0.45, 0.00),
    "CZ": ( 0.00, 0.00),
    "C4": ( 0.45, 0.00),   "T8": ( 0.90, 0.00),
    "T3": (-0.90, 0.00),   "T4": ( 0.90, 0.00),  # aliases
    "C1": (-0.22, 0.00),   "C2": ( 0.22, 0.00),
    "C5": (-0.67, 0.00),   "C6": ( 0.67, 0.00),
    # Centro-parietal
    "CP5":(-0.56,-0.30),   "CP3":(-0.35,-0.32),
    "CP1":(-0.18,-0.33),   "CPZ":( 0.00,-0.35),
    "CP2":( 0.18,-0.33),   "CP4":( 0.35,-0.32),
    "CP6":( 0.56,-0.30),
    # Temporal–parietal
    "TP7":(-0.85,-0.20),   "TP8":( 0.85,-0.20),
    "TP9":(-0.92,-0.35),   "TP10":(0.92,-0.35),
    # Parietal
    "P7": (-0.70,-0.55),   "P3": (-0.40,-0.55),
    "PZ": ( 0.00,-0.58),
    "P4": ( 0.40,-0.55),   "P8": ( 0.70,-0.55),
    "T5": (-0.70,-0.55),   "T6": ( 0.70,-0.55),  # aliases
    "P1": (-0.20,-0.58),   "P2": ( 0.20,-0.58),
    "P5": (-0.56,-0.55),   "P6": ( 0.56,-0.55),
    # Parieto-occipital
    "PO7":(-0.50,-0.76),   "PO3":(-0.28,-0.80),
    "POZ":( 0.00,-0.82),
    "PO4":( 0.28,-0.80),   "PO8":( 0.50,-0.76),
    # Occipital
    "O1": (-0.28,-0.90),   "O2": ( 0.28,-0.90),
    "OZ": ( 0.00,-0.92),   "IZ": ( 0.00,-0.98),
    # Mastoid
    "M1": (-1.05,-0.10),   "M2": ( 1.05,-0.10),
    "A1": (-1.05,-0.10),   "A2": ( 1.05,-0.10),
}


# ============================================================
# 2.  CHANNEL-NAME PARSING UTILITIES
# ============================================================

def _normalise_electrode(name: str) -> str:
    """Strip whitespace, uppercase, remove trailing digits from aliases."""
    return name.strip().upper()


def _parse_bipolar(channel_name: str) -> list[str]:
    """
    Split a bipolar channel name into its two component electrode labels.

    Examples
    --------
    "FP1-F7"  → ["FP1", "F7"]
    "FZ-CZ"   → ["FZ", "CZ"]
    "EEG_Ch1" → ["EEG_CH1"]   (returned as single-item list)
    """
    # Ignore leading "EEG " prefix that some systems prepend
    cleaned = re.sub(r"^EEG\s*", "", channel_name.strip(), flags=re.IGNORECASE)

    # Split on hyphen, handling optional spaces
    parts = re.split(r"\s*-\s*", cleaned)
    return [_normalise_electrode(p) for p in parts if p.strip()]


def resolve_channel_region(channel_name: str) -> str:
    """
    Return the brain region for *channel_name*.

    - For bipolar channels (e.g. "FP1-F7") both electrodes are
      looked up; the *most anterior* region (highest y-coordinate)
      wins so that "FP1-F7 → Frontal" rather than splitting.
    - Returns ``"Unknown / Non-standard"`` when no electrode label
      resolves to a known region.
    """
    electrodes = _parse_bipolar(channel_name)
    regions: list[tuple[str, float]] = []

    for elec in electrodes:
        region = ELECTRODE_REGION.get(elec)
        if region and region != "Mastoid":
            # Use the mean y-coordinate of the electrode as priority
            xy = ELECTRODE_XY.get(elec, (0.0, 0.0))
            regions.append((region, xy[1]))

    if not regions:
        return "Unknown / Non-standard"

    # Pick the region whose electrode sits most anteriorly
    regions.sort(key=lambda t: t[1], reverse=True)
    return regions[0][0]


def get_electrode_xy(channel_name: str) -> tuple[float, float] | None:
    """
    Return the (x, y) scalp coordinate for *channel_name*, or None
    if no standard coordinate is available.

    For bipolar channels, returns the midpoint of the two electrodes.
    """
    electrodes = _parse_bipolar(channel_name)
    coords = [ELECTRODE_XY[e] for e in electrodes if e in ELECTRODE_XY]

    if not coords:
        return None
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    return (float(np.mean(xs)), float(np.mean(ys)))


# ============================================================
# 3.  REGION-LEVEL IMPORTANCE AGGREGATION
# ============================================================

def aggregate_by_region(
    channel_names: list[str],
    channel_importance: np.ndarray,
) -> dict[str, float]:
    """
    Sum normalised SHAP channel-importance scores by brain region.

    Parameters
    ----------
    channel_names : list[str]
        Ordered channel names matching *channel_importance*.
    channel_importance : np.ndarray
        Normalised importance per channel (values in [0, 1]).

    Returns
    -------
    dict mapping region → aggregated importance (sorted descending).
    """
    totals: dict[str, float] = {}
    for name, imp in zip(channel_names, channel_importance):
        region = resolve_channel_region(name)
        totals[region] = totals.get(region, 0.0) + float(imp)

    # Sort descending by total importance
    return dict(sorted(totals.items(), key=lambda t: t[1], reverse=True))


def build_channel_region_table(
    channel_names: list[str],
    channel_importance: np.ndarray,
    top_n: int = 15,
) -> list[dict]:
    """
    Build a ranked table of channels with their region and importance.

    Returns a list of dicts with keys:
        rank, channel, region, importance (0-1 normalised)
    """
    order = np.argsort(channel_importance)[::-1]
    table = []
    for rank, idx in enumerate(order[:top_n], start=1):
        name = channel_names[idx]
        table.append(
            {
                "rank": rank,
                "channel": name,
                "region": resolve_channel_region(name),
                "importance": float(channel_importance[idx]),
            }
        )
    return table


# ============================================================
# 4.  TOPOGRAPHIC SCALP-HEAD VISUALISATION
# ============================================================

# Head outline radius (slightly inside the circle edge)
_HEAD_R = 0.95


def _draw_head_outline(ax: plt.Axes) -> None:
    """Draw the standard EEG scalp/head cartoon (circle + nose + ears)."""

    # ── skull circle ────────────────────────────────────────────────
    circle = plt.Circle((0, 0), _HEAD_R, fill=False,
                         color="#475569", linewidth=2, zorder=3)
    ax.add_patch(circle)

    # ── nose (triangle at top) ──────────────────────────────────────
    nose = plt.Polygon(
        [(-0.09, _HEAD_R - 0.01),
         (0.00,  _HEAD_R + 0.12),
         ( 0.09, _HEAD_R - 0.01)],
        closed=True, fill=True,
        facecolor="#1e293b", edgecolor="#475569", linewidth=1.5, zorder=3,
    )
    ax.add_patch(nose)

    # ── left ear ────────────────────────────────────────────────────
    left_ear = mpatches.Arc(
        (-_HEAD_R, 0), 0.18, 0.35,
        angle=0, theta1=60, theta2=300,
        color="#475569", linewidth=2, zorder=3,
    )
    ax.add_patch(left_ear)

    # ── right ear ───────────────────────────────────────────────────
    right_ear = mpatches.Arc(
        (_HEAD_R, 0), 0.18, 0.35,
        angle=0, theta1=240, theta2=480,
        color="#475569", linewidth=2, zorder=3,
    )
    ax.add_patch(right_ear)


def plot_brain_region_map(
    channel_names: list[str],
    channel_importance: np.ndarray,
    predicted_label: str,
    top_n_highlight: int = 6,
) -> plt.Figure:
    """
    Create a 2-D scalp topography showing channel locations coloured
    by their brain region, with size ∝ SHAP importance.

    Parameters
    ----------
    channel_names : list[str]
        Channel names in the same order as *channel_importance*.
    channel_importance : np.ndarray
        Normalised SHAP importance per channel (values in [0, 1]).
    predicted_label : str
        The model's predicted class label (used in the title only).
    top_n_highlight : int
        Number of highest-importance channels annotated with labels.

    Returns
    -------
    matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=(7, 7))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    ax.set_aspect("equal")
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.20, 1.30)
    ax.axis("off")

    _draw_head_outline(ax)

    # ── subtle head fill ────────────────────────────────────────────
    head_fill = plt.Circle((0, 0), _HEAD_R, color="#1e293b", zorder=1)
    ax.add_patch(head_fill)

    # ── rank channels by importance ─────────────────────────────────
    order = np.argsort(channel_importance)[::-1]
    top_indices = set(order[:top_n_highlight])

    # ── draw all channels with known coordinates ─────────────────────
    drawn_regions: set[str] = set()
    patches_for_legend: list[mpatches.Patch] = []

    for idx, (name, imp) in enumerate(zip(channel_names, channel_importance)):
        xy = get_electrode_xy(name)
        if xy is None:
            continue

        region = resolve_channel_region(name)
        color = REGION_COLORS.get(region, REGION_COLORS["Unknown / Non-standard"])

        # Size: base 120, scaled by importance (capped for aesthetics)
        size = 120 + float(imp) * 480

        # Importance-driven alpha: dim low-importance channels
        alpha = max(0.30, float(imp) * 0.85 + 0.15)

        ax.scatter(
            xy[0], xy[1],
            s=size,
            c=color,
            alpha=alpha,
            edgecolors="white" if idx in top_indices else color,
            linewidths=2.0 if idx in top_indices else 0.5,
            zorder=5,
        )

        # Annotate the top-N most important channels
        if idx in top_indices:
            ax.annotate(
                name,
                xy=(xy[0], xy[1]),
                xytext=(xy[0] + 0.15 * np.sign(xy[0] + 0.01),
                        xy[1] + 0.13),
                fontsize=6.5,
                color="white",
                ha="center",
                arrowprops=dict(
                    arrowstyle="-",
                    color="#94a3b8",
                    lw=0.8,
                ),
                zorder=7,
            )

        if region not in drawn_regions:
            drawn_regions.add(region)
            patches_for_legend.append(
                mpatches.Patch(color=color, label=region, alpha=0.85)
            )

    # ── title ────────────────────────────────────────────────────────
    ax.set_title(
        f"Brain Regions — Influential EEG Channels\n"
        f"(Prediction: {predicted_label})",
        color="#f1f5f9",
        fontsize=12,
        fontweight="bold",
        pad=6,
    )

    # ── direction labels ─────────────────────────────────────────────
    for txt, pos, ha in [
        ("Frontal (Nose)", (0, 1.18), "center"),
        ("Occipital",      (0, -1.14), "center"),
        ("Left",          (-1.18, 0), "right"),
        ("Right",         ( 1.18, 0), "left"),
    ]:
        ax.text(pos[0], pos[1], txt, color="#64748b",
                fontsize=8, ha=ha, va="center", style="italic", zorder=2)

    # ── legend (sort by importance of region) ────────────────────────
    if patches_for_legend:
        region_importance = aggregate_by_region(channel_names, channel_importance)
        patches_for_legend.sort(
            key=lambda p: region_importance.get(p.get_label(), 0.0),
            reverse=True,
        )
        legend = ax.legend(
            handles=patches_for_legend[:10],
            loc="lower right",
            fontsize=7.5,
            framealpha=0.18,
            edgecolor="#475569",
            labelcolor="#e2e8f0",
            title="Approximate Region",
            title_fontsize=8,
            facecolor="#0f172a",
        )

    fig.tight_layout()
    return fig


# ============================================================
# 5.  PLOTLY INTERACTIVE REGION BAR CHART
# ============================================================

def build_region_bar_data(
    channel_names: list[str],
    channel_importance: np.ndarray,
) -> tuple[list[str], list[float], list[str]]:
    """
    Aggregate importance by region and return (regions, scores, colors)
    ready for a Plotly or matplotlib bar chart.
    """
    agg = aggregate_by_region(channel_names, channel_importance)

    # Exclude unknown from bar chart (still shown on head map)
    filtered = {
        k: v for k, v in agg.items()
        if k != "Unknown / Non-standard"
    }

    if not filtered:
        filtered = agg

    regions = list(filtered.keys())
    scores = list(filtered.values())
    colors = [
        REGION_COLORS.get(r, REGION_COLORS["Unknown / Non-standard"])
        for r in regions
    ]
    return regions, scores, colors


# ============================================================
# 6.  PUBLIC SUMMARY HELPER
# ============================================================

def summarise_regions(
    channel_names: list[str],
    channel_importance: np.ndarray,
    top_n_channels: int = 10,
) -> dict:
    """
    Return a structured summary dict suitable for display and reporting.

    Keys
    ----
    channel_table : list[dict]   — top channels with region + importance
    region_totals : dict         — region → aggregated importance
    top_regions   : list[str]    — up to 3 most important regions
    disclaimer    : str          — mandatory wording for display
    """
    table = build_channel_region_table(
        channel_names, channel_importance, top_n=top_n_channels
    )
    region_totals = aggregate_by_region(channel_names, channel_importance)
    top_regions = [
        r for r in list(region_totals.keys())[:3]
        if r != "Unknown / Non-standard"
    ]

    disclaimer = (
        "The head map shows approximate scalp electrode locations "
        "associated with the most influential EEG channels in this "
        "model prediction.  Scalp EEG does not directly measure "
        "individual brain structures.  These regions reflect the "
        "model's reliance on particular signal channels — they do "
        "not identify a seizure origin, damaged brain area, or "
        "clinical finding.  This output is for academic and "
        "educational demonstration only."
    )

    return {
        "channel_table": table,
        "region_totals": region_totals,
        "top_regions": top_regions,
        "disclaimer": disclaimer,
    }
