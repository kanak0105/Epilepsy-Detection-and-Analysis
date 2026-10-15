import os
import re
import glob
import numpy as np
import mne
from scipy.signal import resample


# ============================================================
# 1. READ CHB-MIT SEIZURE ANNOTATIONS
# ============================================================

def parse_chb_summary(summary_path):
    """
    Reads the CHB-MIT summary file and extracts seizure
    start/end times for each EDF recording.

    Example format in the summary file:

    File Name: chb01_03.edf
    File Start Time: 13:43:04
    File End Time: 14:43:04
    Number of Seizures in File: 1
    Seizure Start Time: 2996 seconds
    Seizure End Time: 3036 seconds

    Returns:
        {
            "chb01_03.edf": [[2996.0, 3036.0]],
            ...
        }
    """

    seizures = {}
    current_file = None

    with open(summary_path, "r", errors="ignore") as f:

        for line in f:
            line = line.strip()

            # ------------------------------------------------
            # Find EDF file name
            # ------------------------------------------------
            match = re.match(
                r"File Name:\s*(.+\.edf)",
                line,
                re.IGNORECASE
            )

            if match:
                current_file = match.group(1).strip()

                # Create empty seizure list for this file
                seizures[current_file] = []

                continue

            # ------------------------------------------------
            # Find seizure start time
            # ------------------------------------------------
            match = re.match(
                r"Seizure Start Time:\s*([0-9.]+)\s*seconds",
                line,
                re.IGNORECASE
            )

            if match and current_file:

                start_time = float(match.group(1))

                seizures[current_file].append(
                    [start_time, None]
                )

                continue

            # ------------------------------------------------
            # Find seizure end time
            # ------------------------------------------------
            match = re.match(
                r"Seizure End Time:\s*([0-9.]+)\s*seconds",
                line,
                re.IGNORECASE
            )

            if (
                match
                and current_file
                and seizures[current_file]
            ):

                end_time = float(match.group(1))

                seizures[current_file][-1][1] = end_time

    return seizures


# ============================================================
# 2. EEG BAND-PASS + NOTCH FILTER
# ============================================================

def bandpass_notch(data, sfreq):
    """
    Applies EEG preprocessing.

    Band-pass:
        0.5 Hz - 40 Hz

    Notch:
        50 Hz power-line interference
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

    if sfreq / 2.0 > 51:

        raw.notch_filter(
            50.0,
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
    """

    rng = np.random.default_rng(seed)

    # --------------------------------------------------------
    # Auto-discover EDF files when not supplied
    # --------------------------------------------------------

    if files is None:
        pattern = os.path.join(root, "chb??_*.edf")
        discovered = sorted(glob.glob(pattern))
        if not discovered:
            raise FileNotFoundError(
                f"No EDF files found in: {root}. "
                "Pass the 'files' argument explicitly or check the path."
            )
        files = [os.path.basename(p) for p in discovered]
        print(f"Auto-discovered {len(files)} EDF files in: {root}")

    # --------------------------------------------------------
    # Read seizure annotations
    # Find summary.txt automatically
    # --------------------------------------------------------

    # Look for any *-summary.txt in the root directory
    summary_candidates = sorted(glob.glob(os.path.join(root, "*-summary.txt")))
    if summary_candidates:
        summary_path = summary_candidates[0]
    else:
        # Fallback to chb01-summary.txt
        summary_path = os.path.join(root, "chb01-summary.txt")

    if os.path.exists(summary_path):
        seizure_info = parse_chb_summary(summary_path)
    else:
        print(f"WARNING: No summary file found in {root}. All windows treated as Interictal.")
        seizure_info = {}

    # --------------------------------------------------------
    # Print detected seizure information
    # This is useful for debugging
    # --------------------------------------------------------

    print("\nDetected seizure annotations:")

    for fname, times in seizure_info.items():

        if times:

            print(
                f"  {fname}: {times}"
            )

    print()

    # --------------------------------------------------------
    # Storage
    # --------------------------------------------------------

    X_all = []
    y_all = []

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

            print(
                "Skipping missing file:",
                path
            )

            continue

        print(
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

        # ----------------------------------------------------
        # Remove dummy channels named "-"
        # ----------------------------------------------------

        keep_indices = [
            i
            for i, channel in enumerate(
                raw.ch_names
            )
            if channel != "-"
        ]

        data = raw.get_data(
            picks=keep_indices
        )

        sf = float(
            raw.info["sfreq"]
        )

        # ----------------------------------------------------
        # EEG preprocessing
        # ----------------------------------------------------

        data = bandpass_notch(
            data,
            sf
        )

        if target_fs and not np.isclose(sf, target_fs):
            new_samples = int(round(data.shape[1] * float(target_fs) / sf))
            data = resample(data, new_samples, axis=1).astype(np.float32)
            sf = float(target_fs)

        if target_channels:
            n_ch = data.shape[0]
            if n_ch > target_channels:
                data = data[:target_channels]
            elif n_ch < target_channels:
                pad = np.zeros((target_channels - n_ch, data.shape[1]), dtype=data.dtype)
                data = np.concatenate([data, pad], axis=0)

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

        print(
            f"  Channels: {data.shape[0]}"
        )

        print(
            f"  Sampling frequency: {sf}"
        )

        print(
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

        # ----------------------------------------------------
        # Show class counts for this EDF
        # ----------------------------------------------------

        print(
            f"  Interictal windows: "
            f"{len(buckets[0])}"
        )

        print(
            f"  Preictal windows: "
            f"{len(buckets[1])}"
        )

        print(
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

    # ========================================================
    # Shuffle dataset
    # ========================================================

    indices = rng.permutation(
        len(y)
    )

    X = X[indices]
    y = y[indices]

    # ========================================================
    # FINAL DATASET INFORMATION
    # ========================================================

    print("\nFinal CHB-MIT dataset:")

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