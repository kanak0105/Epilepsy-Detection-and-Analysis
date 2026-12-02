"""
train.py — Training script for EpilepsyXAI

Usage:
    python -m training.train --dataset chb --model cnn --epochs 10
    python -m training.train --dataset chb --model lstm --epochs 10
    python -m training.train --dataset bonn --model cnn --epochs 10
    python -m training.train --dataset bonn --model lstm --epochs 10

Notes:
    - CHB-MIT: auto-discovers chb01–chb24 under the CHB-MIT root.
    - Multi-patient CHB runs use a patient-wise train/val/test split
      so no patient's windows appear in more than one split.
    - New all-patient CHB checkpoints are saved as
      models/{model}_chb_all.pt and do not overwrite cnn_chb.pt / lstm_chb.pt.
    - Metrics include accuracy, balanced accuracy, precision, recall,
      F1-score, and confusion matrix.
"""

import argparse
import json
import os
import glob
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
)

from src.data_utils import (
    make_chb_dataset,
    make_bonn_dataset,
    list_chb_patients,
    discover_chb_edf_files,
    find_chb_summary,
    parse_chb_summary,
    DEFAULT_CHBMIT_ROOT,
)
from src.models import EEGCNN, EEGLSTM


# ============================================================
# CHB-MIT DATASET ROOTS
# ============================================================

# Primary dataset location (full CHB-MIT corpus, chb01–chb24)
CHB_DATASET_ROOT = DEFAULT_CHBMIT_ROOT

# Fallback: project-local copy used in previous versions
CHB_FALLBACK_ROOT = os.path.join("data", "raw", "chb01")

BONN_ROOT = os.path.join("data", "raw", "bonn")


# ============================================================
# HELPERS
# ============================================================

def discover_chb_files(root):
    """
    Return a sorted list of EDF filenames found in *root*.
    """
    paths = sorted(glob.glob(os.path.join(root, "chb*_*.edf")))
    if not paths:
        paths = sorted(glob.glob(os.path.join(root, "*.edf")))
    if not paths:
        raise FileNotFoundError(
            f"No CHB-MIT EDF files found in: {root}\n"
            "Please check the dataset path."
        )
    filenames = [os.path.basename(p) for p in paths]
    print(f"\nAuto-discovered {len(filenames)} EDF files in: {root}")
    return filenames


def seizure_only_files(root, filenames):
    summary_path = find_chb_summary(root)
    if not summary_path:
        return filenames
    info = parse_chb_summary(summary_path)
    kept = [fn for fn in filenames if info.get(fn)]
    return kept or filenames


def patient_wise_split(patients, train_frac=0.70, val_frac=0.15, seed=42):
    """
    Split patient IDs so every recording from a given patient stays
    in exactly one of train / val / test.
    """
    rng = np.random.default_rng(seed)
    shuffled = list(patients)
    rng.shuffle(shuffled)

    n = len(shuffled)
    if n < 3:
        raise RuntimeError(
            "Patient-wise split requires at least 3 patients to avoid leakage."
        )

    n_train = max(1, int(round(n * train_frac)))
    n_val = max(1, int(round(n * val_frac)))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1

    train_p = shuffled[:n_train]
    val_p = shuffled[n_train:n_train + n_val]
    test_p = shuffled[n_train + n_val:]
    if not test_p:
        test_p = [val_p.pop()]

    print(f"\nPatient-wise split: {len(train_p)} train | "
          f"{len(val_p)} val | {len(test_p)} test")
    print("  Train patients:", ", ".join(sorted(train_p)))
    print("  Val patients  :", ", ".join(sorted(val_p)))
    print("  Test patients :", ", ".join(sorted(test_p)))
    return train_p, val_p, test_p


def recording_based_split(files, train_frac=0.70, val_frac=0.15, seed=42):
    """
    Split a list of recording filenames into train / val / test
    subsets entirely by file, so no window from the same recording
    can appear in more than one split.

    Returns (train_files, val_files, test_files).
    """
    rng = np.random.default_rng(seed)
    shuffled = list(files)
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = max(1, int(round(n * train_frac)))
    n_val = max(1, int(round(n * val_frac)))

    train_files = shuffled[:n_train]
    val_files = shuffled[n_train:n_train + n_val]
    test_files = shuffled[n_train + n_val:]

    # Guarantee at least one test file
    if not test_files:
        test_files = [val_files.pop()]

    print(f"\nRecording split: {len(train_files)} train | "
          f"{len(val_files)} val | {len(test_files)} test")
    return train_files, val_files, test_files


def make_dataset_tensors(X, y):
    return TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long),
    )


def evaluate(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            out = model(xb)
            pred = out.argmax(1).cpu().numpy()
            y_pred.extend(pred)
            y_true.extend(yb.numpy())
    return np.array(y_true), np.array(y_pred)


def print_metrics(y_true, y_pred, class_names, split_name="Test"):
    """Print a full classification report plus confusion matrix."""
    present = sorted(set(y_true) | set(y_pred))
    names_present = [class_names[i] for i in present if i < len(class_names)]

    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)

    print(f"\n{'='*55}")
    print(f"{split_name} Results")
    print(f"{'='*55}")
    print(f"  Accuracy          : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  Balanced Accuracy : {bal_acc:.4f}  ({bal_acc*100:.2f}%)")
    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=present,
            target_names=names_present,
            zero_division=0,
        )
    )
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred, labels=present))
    return acc, bal_acc


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Train CNN or LSTM on Bonn or CHB-MIT EEG data."
    )
    parser.add_argument(
        "--dataset",
        choices=["chb", "bonn"],
        required=True,
        help="Dataset to train on: 'chb' (CHB-MIT chb01–chb24) or 'bonn'.",
    )
    parser.add_argument(
        "--model",
        choices=["cnn", "lstm"],
        required=True,
        help="Model architecture: 'cnn' or 'lstm'.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of training epochs (default: 10).",
    )
    parser.add_argument(
        "--per_class",
        type=int,
        default=200,
        help="Max windows per class per recording (default: 200).",
    )
    parser.add_argument(
        "--chb_root",
        type=str,
        default="",
        help="CHB-MIT root containing chb01–chb24 (or a single patient folder).",
    )
    parser.add_argument(
        "--patients",
        type=str,
        default="all",
        help="Comma-separated patient folders, or 'all' for chb01–chb24.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Checkpoint path. CHB defaults to models/{model}_chb_all.pt.",
    )
    parser.add_argument(
        "--exclude",
        type=str,
        default="",
        help="Comma-separated EDF filenames to exclude (hold-out recordings).",
    )
    parser.add_argument(
        "--seizure_files_only",
        action="store_true",
        help="Train only on recordings that contain annotated seizures.",
    )
    parser.add_argument(
        "--max_files",
        type=int,
        default=0,
        help="Optional cap on recordings per patient after filtering.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # --------------------------------------------------------
    # BUILD DATASET
    # --------------------------------------------------------

    if args.dataset == "chb":

        # Resolve dataset root
        if args.chb_root:
            chb_root = args.chb_root
        elif os.path.isdir(CHB_DATASET_ROOT):
            chb_root = CHB_DATASET_ROOT
        elif os.path.isdir(CHB_FALLBACK_ROOT):
            chb_root = CHB_FALLBACK_ROOT
        else:
            raise FileNotFoundError(
                f"CHB-MIT dataset not found at:\n"
                f"  {CHB_DATASET_ROOT}\n"
                f"  {CHB_FALLBACK_ROOT}\n"
                "Provide --chb_root to override."
            )

        requested = None
        if args.patients.strip().lower() not in {"all", "*"}:
            requested = [p.strip() for p in args.patients.split(",") if p.strip()]

        patients, chbmit_parent = list_chb_patients(chb_root, requested)
        if not patients:
            raise FileNotFoundError(
                f"No CHB-MIT patient folders found under: {chb_root}"
            )
        print(f"CHB-MIT patients ({len(patients)}): {', '.join(patients)}")

        exclude = {fn.strip() for fn in args.exclude.split(",") if fn.strip()}
        files_by_patient = {}
        for patient in patients:
            patient_root = os.path.join(chbmit_parent, patient)
            files = discover_chb_edf_files(patient_root)
            if args.seizure_files_only:
                files = seizure_only_files(patient_root, files)
            files = [fn for fn in files if fn not in exclude]
            if args.max_files and len(files) > args.max_files:
                files = files[: args.max_files]
            files_by_patient[patient] = files
            print(f"  {patient}: {len(files)} recordings")

        usable = [p for p, fns in files_by_patient.items() if fns]
        if len(usable) < 3:
            raise RuntimeError(
                "Need at least 3 CHB-MIT patients with recordings after filtering."
            )

        train_p, val_p, test_p = patient_wise_split(usable)

        def build_patient_split(patient_ids, name):
            print(f"\nBuilding {name} set...")
            Xs, ys = [], []
            for patient in patient_ids:
                patient_root = os.path.join(chbmit_parent, patient)
                fns = files_by_patient[patient]
                if not fns:
                    continue
                X, y = make_chb_dataset(
                    patient_root,
                    fns,
                    per_class=args.per_class,
                    target_fs=256,
                    target_channels=23,
                    patient_id=patient,
                )
                Xs.append(X)
                ys.append(y)
            if not Xs:
                raise RuntimeError(f"No windows created for {name} split.")
            return np.concatenate(Xs), np.concatenate(ys)

        class_names = ["Interictal", "Preictal", "Ictal"]
        X_train, y_train = build_patient_split(train_p, "TRAIN")
        X_val, y_val = build_patient_split(val_p, "VAL")
        X_test, y_test = build_patient_split(test_p, "TEST")

    else:  # bonn
        if not os.path.isdir(BONN_ROOT):
            raise FileNotFoundError(
                f"Bonn dataset not found at: {BONN_ROOT}"
            )
        class_names = ["Healthy", "Interictal", "Ictal"]

        print("\nBuilding Bonn dataset...")
        X_all, y_all = make_bonn_dataset(BONN_ROOT, per_class=args.per_class)

        # For Bonn (single-channel text files), a stratified random
        # split is acceptable because each file is a separate independent
        # recording from distinct subjects.
        from sklearn.model_selection import train_test_split

        X_tmp, X_test, y_tmp, y_test = train_test_split(
            X_all, y_all, test_size=0.15, stratify=y_all, random_state=42
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_tmp, y_tmp, test_size=0.176, stratify=y_tmp, random_state=42
        )  # 0.176 ≈ 15% of original

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print("\n" + "="*55)
    print("Dataset Summary")
    print("="*55)
    print(f"  Train : X={X_train.shape}, y counts={np.bincount(y_train, minlength=len(class_names))}")
    print(f"  Val   : X={X_val.shape},   y counts={np.bincount(y_val, minlength=len(class_names))}")
    print(f"  Test  : X={X_test.shape},  y counts={np.bincount(y_test, minlength=len(class_names))}")

    n_channels = X_train.shape[1]

    # --------------------------------------------------------
    # DATA LOADERS
    # --------------------------------------------------------

    train_loader = DataLoader(
        make_dataset_tensors(X_train, y_train),
        batch_size=32,
        shuffle=True,
    )
    val_loader = DataLoader(
        make_dataset_tensors(X_val, y_val),
        batch_size=64,
    )
    test_loader = DataLoader(
        make_dataset_tensors(X_test, y_test),
        batch_size=64,
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    lstm_kwargs = {
        "hidden": 64,
        "num_layers": 2,
        "bidirectional": True,
        "pool": "mean",
        "seq_len": 128,
    }

    if args.model == "cnn":
        model = EEGCNN(n_channels, len(class_names))
    else:
        model = EEGLSTM(n_channels, n_classes=len(class_names), **lstm_kwargs)

    model = model.to(device)
    print(f"\nModel: {args.model.upper()} | Channels: {n_channels} | Classes: {len(class_names)}")
    if args.model == "lstm":
        print(f"  LSTM config: {lstm_kwargs}")

    # --------------------------------------------------------
    # CLASS-WEIGHTED LOSS
    # --------------------------------------------------------

    counts = np.bincount(y_train, minlength=len(class_names))
    weights = counts.sum() / (len(class_names) * np.maximum(counts, 1))
    weights_tensor = torch.tensor(weights, dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights_tensor)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=max(1, args.epochs // 3), gamma=0.5
    )

    # --------------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------------

    print(f"\nTraining for {args.epochs} epochs...")
    best_val_bal_acc = 0.0
    best_state = None

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        yv, pv = evaluate(model, val_loader, device)
        val_acc = accuracy_score(yv, pv)
        val_bal = balanced_accuracy_score(yv, pv)

        scheduler.step()

        print(
            f"  Epoch {epoch+1:>3}/{args.epochs} | "
            f"Loss: {running_loss/max(1,len(train_loader)):.4f} | "
            f"Val Acc: {val_acc:.4f} | "
            f"Val Bal-Acc: {val_bal:.4f}"
        )

        if val_bal > best_val_bal_acc:
            best_val_bal_acc = val_bal
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    # --------------------------------------------------------
    # RESTORE BEST MODEL & EVALUATE ON TEST SET
    # --------------------------------------------------------

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"\nRestored best model (val balanced accuracy: {best_val_bal_acc:.4f})")

    yt, pt = evaluate(model, test_loader, device)
    test_acc, test_bal = print_metrics(yt, pt, class_names, split_name="Test")

    # --------------------------------------------------------
    # SAVE CHECKPOINT
    # --------------------------------------------------------

    os.makedirs("models", exist_ok=True)
    if args.output:
        out_path = args.output
    elif args.dataset == "chb":
        out_path = f"models/{args.model}_chb_all.pt"
    else:
        out_path = f"models/{args.model}_{args.dataset}_v2.pt"

    checkpoint = {
        "model_state": model.state_dict(),
        "input_channels": n_channels,
        "classes": class_names,
        "model_type": args.model,
        "dataset": args.dataset,
        "test_accuracy": float(test_acc),
        "test_balanced_accuracy": float(test_bal),
        "epochs_trained": args.epochs,
    }
    if args.model == "lstm":
        checkpoint.update({
            "lstm_hidden": lstm_kwargs["hidden"],
            "lstm_num_layers": lstm_kwargs["num_layers"],
            "lstm_bidirectional": lstm_kwargs["bidirectional"],
            "lstm_pool": lstm_kwargs["pool"],
            "lstm_seq_len": lstm_kwargs["seq_len"],
        })
    if args.dataset == "chb":
        checkpoint["patient_split"] = {
            "train": sorted(train_p),
            "val": sorted(val_p),
            "test": sorted(test_p),
        }
        checkpoint["chb_root"] = chb_root
        checkpoint["patients"] = patients

    torch.save(checkpoint, out_path)
    print(f"\nSaved checkpoint: {out_path}")
    print(f"  Test Accuracy         : {test_acc:.4f}")
    print(f"  Test Balanced Accuracy: {test_bal:.4f}")

    if args.dataset == "chb":
        os.makedirs(os.path.join("reports", "chb_all_patients"), exist_ok=True)
        split_path = os.path.join(
            "reports", "chb_all_patients", f"{args.model}_chb_all_split.json"
        )
        with open(split_path, "w", encoding="utf-8") as f:
            json.dump({
                "checkpoint": out_path,
                "patient_split": checkpoint.get("patient_split"),
                "test_accuracy": float(test_acc),
                "test_balanced_accuracy": float(test_bal),
                "epochs_trained": args.epochs,
            }, f, indent=2)
        print(f"  Split report: {split_path}")


if __name__ == "__main__":
    main()
