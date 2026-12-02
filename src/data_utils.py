import os
import re
import glob
import warnings
import numpy as np
import mne
from scipy.signal import resample

# Suppress noisy MNE warnings from CHB-MIT EDFs with duplicate channel names
# (T8-P8 appears twice in the standard montage) and undefined scaling factors
# (dummy '--' channels in chb12-chb22). These are already handled downstream.
warnings.filterwarnings(
    "ignore",
    message=".*Channel names are not unique.*",
    category=RuntimeWarning,
)
warnings.filterwarnings(
    "ignore",
    message=".*Scaling factor is not defined.*",
    category=RuntimeWarning,
)


# ============================================================
# 1. READ CHB-MIT SEIZURE ANNOTATIONS
# ============================================================

# Canonical bipolar montage used by the 23-channel CHB models (chb01 order).
# T8-P8 appears twice in the original CHB-MIT listings.
CANONICAL_CHB_CHANNELS = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ",
    "P7-T7", "T7-FT9", "FT9-FT10", "FT10-T8", "T8-P8",
]

CHB_PATIENT_IDS = [f"chb{i:02d}" for i in range(1, 25)]
DEFAULT_CHBMIT_ROOT = r"D:\Final_Year_Project\Egg_dataset\chbmit"


def parse_chb_summary(summary_path):
    """
    Reads a patient-specific CHB-MIT summary file and extracts seizure
    start/end times for each EDF recording.

    Supported annotation lines include:

        Seizure Start Time: 2996 seconds
        Seizure 1 Start Time: 1665 seconds
        Seizure 2 End Time:  1726 seconds

    Returns:
        {
            "chb01_03.edf": [[2996.0, 3036.0]],
            ...
        }
    """

    seizures = {}
    current_file = None
    start_re = re.compile(
        r"Seizure(?:\s+\d+)?\s+Start Time:\s*([0-9.]+)",
        re.IGNORECASE,
    )
    end_re = re.compile(
        r"Seizure(?:\s+\d+)?\s+End Time:\s*([0-9.]+)",
        re.IGNORECASE,
    )

    with open(summary_path, "r", errors="ignore") as f:

        for line in f:
            line = line.strip()

            match = re.match(
                r"File Name:\s*(.+\.edf)",
                line,
                re.IGNORECASE
            )

            if match:
                current_file = match.group(1).strip()
                seizures.setdefault(current_file, [])
                continue

            match = start_re.match(line)
            if match and current_file:
                start_time = float(match.group(1))
                seizures[current_file].append([start_time, None])
                continue

            match = end_re.match(line)
            if match and current_file and seizures[current_file]:
                if seizures[current_file][-1][1] is None:
                    seizures[current_file][-1][1] = float(match.group(1))

    return seizures


def find_chb_summary(patient_root):
    """Return the summary path for one patient folder, or None."""
    patient = os.path.basename(os.path.normpath(patient_root)).lower()
    preferred = os.path.join(patient_root, f"{patient}-summary.txt")
    if os.path.isfile(preferred):
        return preferred
    candidates = sorted(glob.glob(os.path.join(patient_root, "*-summary.txt")))
    return candidates[0] if candidates else None


def list_chb_patients(root, patients=None):
    """
    Discover chb01–chb24 folders under a CHB-MIT root.

    If *root* itself is a patient folder (e.g. .../chb01), return that patient.
    """
    root = os.path.abspath(root)
    base = os.path.basename(root).lower()
    if re.fullmatch(r"chb\d{2}", base):
        parent = os.path.dirname(root)
        if patients:
            requested = list(patients)
        else:
            sibling_count = sum(
                1 for pid in CHB_PATIENT_IDS
                if os.path.isdir(os.path.join(parent, pid))
            )
            requested = list(CHB_PATIENT_IDS) if sibling_count >= 2 else [base]
    else:
        parent = root
        requested = list(patients) if patients else list(CHB_PATIENT_IDS)

    found = []
    for pid in requested:
        pid = pid.strip().lower()
        if not pid:
            continue
        path = os.path.join(parent, pid)
        if os.path.isdir(path):
            found.append(pid)
    return found, parent


def discover_chb_edf_files(patient_root):
    """Sorted EDF basenames in a patient folder (ignores .edf.seizures)."""
    paths = sorted(glob.glob(os.path.join(patient_root, "*.edf")))
    files = [
        os.path.basename(p)
        for p in paths
        if p.lower().endswith(".edf") and not p.lower().endswith(".edf.seizures")
    ]
    if not files:
        raise FileNotFoundError(f"No EDF files found in: {patient_root}")
    return files


def normalize_chb_channel_name(name):
    """
    Canonicalize EDF channel labels.

    MNE may rename duplicates (T8-P8-1) and dummy channels (-, ., --0).
    """
    if name is None:
        return None
    n = str(name).strip().upper().replace(" ", "")
    n = re.sub(r"^EEG", "", n)
    n = n.replace("_", "-")
    n = re.sub(r"-\d+$", "", n)
    if n in {"", "-", ".", "--", ".-"} or n.startswith(("--", ".-")):
        return None
    return n


def align_to_canonical_chb(data, channel_names, target_channels=None):
    """
    Reorder / pad EEG to the 23-channel CHB-MIT bipolar montage.

    Missing channels are filled with zeros. Extra or dummy channels are dropped.
    Returns (aligned_data, canonical_names, n_matched).
    """
    if target_channels is None:
        target_channels = CANONICAL_CHB_CHANNELS

    data = np.asarray(data)
    names = list(channel_names)
    used = set()
    aligned = []
    matched = 0

    for target in target_channels:
        target_norm = normalize_chb_channel_name(target)
        found_idx = None
        for i, name in enumerate(names):
            if i in used:
                continue
            if normalize_chb_channel_name(name) == target_norm:
                found_idx = i
                break
        if found_idx is not None:
            used.add(found_idx)
            aligned.append(data[found_idx])
            matched += 1
        else:
            aligned.append(np.zeros(data.shape[1], dtype=data.dtype))

    return np.stack(aligned, axis=0), list(target_channels), matched


# ============================================================
# 2. EEG BAND-PASS + NOTCH FILTER
# ============================================================

def bandpass_notch(data, sfreq, notch_hz=50):
    """
    Applies EEG preprocessing.

    Band-pass:
        0.5 Hz - 40 Hz

    Notch:
        *notch_hz* power-line interference (default 50 Hz).
        Bonn callers keep the default. CHB-MIT uses 60 Hz.
    """

    # Create temporary MNE Raw object
    info = mne.create_info(
        ch_names=[
            f"ch{i}"
            for i in range(data.shape[0])
        ],
        sfreq=sfreq,
        ch_types="eeg"
    )

    raw = mne.io.RawArray(
        data.astype(np.float64),
        info,
        verbose=False
    )

    # --------------------------------------------------------
    # Band-pass filtering
    # --------------------------------------------------------

    high_frequency = min(
        40.0,
        sfreq / 2.0 - 1.0
    )

    raw.filter(
        0.5,
        high_frequency,
        verbose=False
    )

    # --------------------------------------------------------
    # 50 Hz notch filter
    # Only possible if Nyquist frequency is above 51 Hz
    # --------------------------------------------------------

    notch_value = float(notch_hz)
    if sfreq / 2.0 > notch_value + 1.0:

        raw.notch_filter(
            notch_value,
            verbose=False
        )

    return raw.get_data()


# ============================================================
# 3. Z-SCORE NORMALIZATION
# ============================================================

def zscore_window(x):
    """
    Normalizes each EEG channel independently.

    Formula:

        z = (x - mean) / standard_deviation
    """

    mean = x.mean(
        axis=1,
        keepdims=True
    )

    std = x.std(
        axis=1,
        keepdims=True
    )

    normalized = (
        x - mean
    ) / (
        std + 1e-6
    )

    return normalized


# ============================================================
# 4. ASSIGN CHB-MIT WINDOW LABEL
# ============================================================

def _window_label(
    start,
    end,
    seizure_times,
    preictal_sec
):
    """
    Assigns a label to one EEG window.

    Labels:

        0 = Interictal
        1 = Preictal
        2 = Ictal

    Ictal:
        Window overlaps a seizure.

    Preictal:
        Window is completely inside the defined
        preictal period before seizure onset.

    Interictal:
        Everything else.
    """

    # --------------------------------------------------------
    # Check all seizures in this EDF file
    # --------------------------------------------------------

    for seizure_start, seizure_end in seizure_times:

        if (
            seizure_start is None
            or seizure_end is None
        ):
            continue

        # ----------------------------------------------------
        # Ictal condition
        # ----------------------------------------------------

        # If EEG window overlaps seizure period
        if (
            start < seizure_end
            and end > seizure_start
        ):

            return 2

        # ----------------------------------------------------
        # Preictal condition
        # ----------------------------------------------------

        preictal_start = max(
            0.0,
            seizure_start - preictal_sec
        )

        if (
            start >= preictal_start
            and end <= seizure_start
        ):

            return 1

    # --------------------------------------------------------
    # Otherwise interictal
    # --------------------------------------------------------

    return 0


# ============================================================
# 5. CREATE CHB-MIT DATASET
# ============================================================

def make_chb_dataset(
    root,
    files=None,
    window_sec=2,
    preictal_sec=1800,
    per_class=300,
    seed=42,
    target_fs=256,
    target_channels=23,
    return_groups=False,
    shuffle=True,
    patient_id=None,
    quiet=False,
):
    """
    Loads CHB-MIT EDF recordings and creates:

        X = EEG windows
        y = labels

    Parameters:

        window_sec = 2 seconds

        preictal_sec = 1800 seconds
        which is 30 minutes

        per_class = maximum number of samples
        selected from each class per EDF file

        root = a single patient folder (e.g. .../chb01)

        files = optional list of EDF basenames; discovered automatically
        if omitted
    """

    rng = np.random.default_rng(seed)
    log = (lambda *a, **k: None) if quiet else print

    # --------------------------------------------------------
    # Auto-discover EDF files when not supplied
    # --------------------------------------------------------

    if files is None:
        files = discover_chb_edf_files(root)
        log(f"Auto-discovered {len(files)} EDF files in: {root}")

    # --------------------------------------------------------
    # Read this patient's seizure annotations
    # --------------------------------------------------------

    summary_path = find_chb_summary(root)
    if summary_path:
        seizure_info = parse_chb_summary(summary_path)
    else:
        log(f"WARNING: No summary file found in {root}. All windows treated as Interictal.")
        seizure_info = {}

    pid = patient_id or os.path.basename(os.path.normpath(root)).lower()

    if not quiet:
        n_sz = sum(1 for times in seizure_info.values() if times)
        log(f"\n{pid}: {n_sz} annotated seizure recordings")

    # --------------------------------------------------------
    # Storage
    # --------------------------------------------------------

    X_all = []
    y_all = []
    g_all = []

    # ========================================================
    # Process every EDF file
    # ========================================================

    for fname in files:

        path = os.path.join(
            root,
            fname
        )

        # ----------------------------------------------------
        # Check file
        # ----------------------------------------------------

        if not os.path.exists(path):

            log(
                "Skipping missing file:",
                path
            )

            continue

        log(
            "Loading:",
            fname
        )

        # ----------------------------------------------------
        # Load EDF
        # ----------------------------------------------------

        raw = mne.io.read_raw_edf(
            path,
            preload=True,
            verbose=False
        )

        channel_names = list(raw.ch_names)
        data = raw.get_data()

        sf = float(
            raw.info["sfreq"]
        )

        original_sf = sf

        # ----------------------------------------------------
        # EEG preprocessing (CHB-MIT: 60 Hz mains)
        # ----------------------------------------------------

        data = bandpass_notch(
            data,
            sf,
            notch_hz=60,
        )

        if target_fs and not np.isclose(sf, target_fs):
            new_samples = int(round(data.shape[1] * float(target_fs) / sf))
            data = resample(data, new_samples, axis=1).astype(np.float32)
            sf = float(target_fs)

        if target_channels:
            n_target = int(target_channels)
            if n_target == len(CANONICAL_CHB_CHANNELS):
                data, channel_names, n_matched = align_to_canonical_chb(
                    data, channel_names, CANONICAL_CHB_CHANNELS
                )
            else:
                n_ch = data.shape[0]
                n_matched = min(n_ch, n_target)
                if n_ch > n_target:
                    data = data[:n_target]
                elif n_ch < n_target:
                    pad = np.zeros((n_target - n_ch, data.shape[1]), dtype=data.dtype)
                    data = np.concatenate([data, pad], axis=0)
        else:
            n_matched = data.shape[0]

        # ----------------------------------------------------
        # Number of samples in 2-second window
        # ----------------------------------------------------

        window_samples = int(
            round(
                window_sec * sf
            )
        )

        total_samples = data.shape[1]

        # ----------------------------------------------------
        # Get seizure information
        # ----------------------------------------------------

        seizures = seizure_info.get(
            fname,
            []
        )

        # ----------------------------------------------------
        # Debug information
        # ----------------------------------------------------

        log(
            f"  Channels: {data.shape[0]} (matched {n_matched}/{data.shape[0]})"
        )

        log(
            f"  Sampling frequency: {sf} Hz (source {original_sf} Hz)"
        )

        log(
            f"  Seizures: {seizures}"
        )

        # ----------------------------------------------------
        # Temporary class buckets
        # ----------------------------------------------------

        buckets = {
            0: [],   # Interictal
            1: [],   # Preictal
            2: []    # Ictal
        }

        # ====================================================
        # Create 2-second windows
        # ====================================================

        for start_sample in range(
            0,
            total_samples - window_samples + 1,
            window_samples
        ):

            end_sample = (
                start_sample
                + window_samples
            )

            # Convert samples to seconds
            start_sec = (
                start_sample / sf
            )

            end_sec = (
                end_sample / sf
            )

            # ------------------------------------------------
            # Assign label
            # ------------------------------------------------

            label = _window_label(
                start_sec,
                end_sec,
                seizures,
                preictal_sec
            )

            # ------------------------------------------------
            # Extract EEG window
            # ------------------------------------------------

            window = data[
                :,
                start_sample:end_sample
            ]

            # ------------------------------------------------
            # Normalize
            # ------------------------------------------------

            window = zscore_window(
                window
            ).astype(
                np.float32
            )

            buckets[label].append(
                window
            )

        # ====================================================
        # Limit samples per class
        # ====================================================

        for class_id in [0, 1, 2]:

            items = buckets[class_id]

            if len(items) > per_class:

                selected_indices = rng.choice(
                    len(items),
                    per_class,
                    replace=False
                )

                items = [
                    items[i]
                    for i in selected_indices
                ]

            X_all.extend(items)

            y_all.extend(
                [class_id] * len(items)
            )
            g_all.extend(
                [pid] * len(items)
            )

        # ----------------------------------------------------
        # Show class counts for this EDF
        # ----------------------------------------------------

        log(
            f"  Interictal windows: "
            f"{len(buckets[0])}"
        )

        log(
            f"  Preictal windows: "
            f"{len(buckets[1])}"
        )

        log(
            f"  Ictal windows: "
            f"{len(buckets[2])}"
        )

    # ========================================================
    # Make sure data exists
    # ========================================================

    if not X_all:

        raise RuntimeError(
            "No CHB-MIT EEG windows were created."
        )

    # ========================================================
    # Convert to NumPy arrays
    # ========================================================

    X = np.stack(
        X_all
    )

    y = np.asarray(
        y_all,
        dtype=np.int64
    )
    groups = np.asarray(g_all)

    # ========================================================
    # Shuffle dataset
    # ========================================================

    if shuffle:
        indices = rng.permutation(
            len(y)
        )
        X = X[indices]
        y = y[indices]
        groups = groups[indices]

    # ========================================================
    # FINAL DATASET INFORMATION
    # ========================================================

    log("\nFinal CHB-MIT dataset:")

    log(
        "X shape:",
        X.shape
    )

    log(
        "Class distribution:",
        np.bincount(
            y,
            minlength=3
        )
    )

    if return_groups:
        return X, y, groups
    return X, y


# ============================================================
# 6. CREATE BONN DATASET
# ============================================================

def make_bonn_dataset(
    root,
    per_class=300,
    window_sec=2,
    target_fs=256,
    seed=42
):
    """
    Creates the single-channel Bonn EEG dataset.

    Bonn mapping:

        Z → Healthy
        O → Healthy

        N → Interictal
        F → Interictal

        S → Ictal

    Note:
        Bonn does not contain a preictal class.
    """

    rng = np.random.default_rng(
        seed
    )

    # --------------------------------------------------------
    # Bonn folder → class mapping
    # --------------------------------------------------------

    mapping = {
        "Z": 0,
        "O": 0,
        "N": 1,
        "F": 1,
        "S": 2
    }

    X_all = []
    y_all = []

    # ========================================================
    # Process each Bonn folder
    # ========================================================

    for folder, label in mapping.items():

        folder_path = os.path.join(
            root,
            folder
        )

        if not os.path.isdir(
            folder_path
        ):
            continue

        files = sorted(
            os.path.join(
                folder_path,
                f
            )
            for f in os.listdir(
                folder_path
            )
            if f.lower().endswith(".txt")
        )

        # ----------------------------------------------------
        # Process files
        # ----------------------------------------------------

        for path in files:

            # Read signal
            signal = np.loadtxt(
                path
            ).astype(
                np.float64
            ).ravel()

            # Original Bonn sampling frequency
            original_fs = 173.61

            # ------------------------------------------------
            # Resample to 256 Hz
            # ------------------------------------------------

            if abs(
                original_fs - target_fs
            ) > 1e-6:

                new_length = int(
                    round(
                        len(signal)
                        * target_fs
                        / original_fs
                    )
                )

                signal = resample(
                    signal,
                    new_length
                )

            # ------------------------------------------------
            # Convert to channel × time format
            # ------------------------------------------------

            data = signal[
                np.newaxis,
                :
            ]

            # ------------------------------------------------
            # Filtering
            # ------------------------------------------------

            data = bandpass_notch(
                data,
                target_fs
            )

            # ------------------------------------------------
            # Window size
            # ------------------------------------------------

            window_samples = int(
                round(
                    window_sec
                    * target_fs
                )
            )

            windows = []

            # ------------------------------------------------
            # Create windows
            # ------------------------------------------------

            for start_sample in range(
                0,
                len(signal)
                - window_samples
                + 1,
                window_samples
            ):

                window = data[
                    :,
                    start_sample:
                    start_sample
                    + window_samples
                ]

                window = zscore_window(
                    window
                ).astype(
                    np.float32
                )

                windows.append(
                    window
                )

            # ------------------------------------------------
            # Limit samples
            # ------------------------------------------------

            if len(windows) > per_class:

                indices = rng.choice(
                    len(windows),
                    per_class,
                    replace=False
                )

                windows = [
                    windows[i]
                    for i in indices
                ]

            # ------------------------------------------------
            # Add to dataset
            # ------------------------------------------------

            X_all.extend(
                windows
            )

            y_all.extend(
                [label] * len(windows)
            )

    # ========================================================
    # Validate
    # ========================================================

    if not X_all:

        raise RuntimeError(
            "No Bonn EEG windows were created."
        )

    # ========================================================
    # Convert to arrays
    # ========================================================

    X = np.stack(
        X_all
    )

    y = np.asarray(
        y_all,
        dtype=np.int64
    )

    # ========================================================
    # Shuffle
    # ========================================================

    indices = rng.permutation(
        len(y)
    )

    X = X[indices]
    y = y[indices]

    # ========================================================
    # Display information
    # ========================================================

    print("\nFinal Bonn dataset:")

    print(
        "X shape:",
        X.shape
    )

    print(
        "Class distribution:",
        np.bincount(
            y,
            minlength=3
        )
    )

    return X, y