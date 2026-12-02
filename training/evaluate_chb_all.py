"""
Evaluate CHB-MIT CNN/LSTM checkpoints on chb01–chb24.

This script does not load, modify, or retrain Bonn models.

Usage:
    python -m training.evaluate_chb_all
    python -m training.evaluate_chb_all --checkpoints cnn_chb.pt,lstm_chb.pt
    python -m training.evaluate_chb_all --per_class 20 --max_files 4
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_utils import (
    DEFAULT_CHBMIT_ROOT,
    discover_chb_edf_files,
    find_chb_summary,
    list_chb_patients,
    make_chb_dataset,
    parse_chb_summary,
)
from src.models import EEGCNN, EEGLSTM


CLASS_NAMES = ["Interictal", "Preictal", "Ictal"]
REPORT_DIR = PROJECT_ROOT / "reports" / "chb_all_patients"


def load_checkpoint(path):
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict) or "model_state" not in checkpoint:
        raise ValueError(f"Unexpected checkpoint format: {path}")
    return checkpoint


def build_model(checkpoint):
    state = checkpoint["model_state"]
    class_names = list(checkpoint.get("classes") or CLASS_NAMES)
    n_classes = len(class_names)
    model_type = str(checkpoint.get("model_type", "")).lower()
    if not model_type:
        model_type = "lstm" if any(k.startswith("lstm.") for k in state) else "cnn"

    if model_type == "cnn":
        in_ch = int(state["features.0.weight"].shape[1])
        model = EEGCNN(in_ch, n_classes)
    else:
        hidden = int(state["lstm.weight_ih_l0"].shape[0] // 4)
        in_ch = int(state["lstm.weight_ih_l0"].shape[1])
        layer_ids = []
        bidirectional = False
        for key in state:
            if key.startswith("lstm.weight_ih_l") and not key.endswith("_reverse"):
                layer_ids.append(int(key.replace("lstm.weight_ih_l", "")))
            if key.endswith("_reverse"):
                bidirectional = True
        num_layers = max(layer_ids) + 1 if layer_ids else 1
        pool = str(checkpoint.get("lstm_pool", "last"))
        seq_len = checkpoint.get("lstm_seq_len")
        model = EEGLSTM(
            input_size=in_ch,
            hidden=int(checkpoint.get("lstm_hidden", hidden)),
            n_classes=n_classes,
            num_layers=int(checkpoint.get("lstm_num_layers", num_layers)),
            bidirectional=bool(checkpoint.get("lstm_bidirectional", bidirectional)),
            pool=pool,
            seq_len=seq_len,
        )

    model.load_state_dict(state, strict=True)
    return model, class_names, model_type


def predict(model, X, y, device, batch_size=64):
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(np.asarray(X, dtype=np.float32)),
            torch.from_numpy(np.asarray(y, dtype=np.int64)),
        ),
        batch_size=batch_size,
        shuffle=False,
    )
    preds, actual = [], []
    model.eval()
    with torch.inference_mode():
        for xb, yb in loader:
            logits = model(xb.to(device))
            preds.extend(logits.argmax(1).cpu().numpy().tolist())
            actual.extend(yb.numpy().tolist())
    return np.asarray(actual), np.asarray(preds)


def metrics_dict(y_true, y_pred, class_names):
    labels = list(range(len(class_names)))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    return {
        "window_count": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        ),
        "actual_class_counts": {
            name: int(np.sum(y_true == i)) for i, name in enumerate(class_names)
        },
        "predicted_class_counts": {
            name: int(np.sum(y_pred == i)) for i, name in enumerate(class_names)
        },
    }


def plot_confusion_matrix(cm, class_names, title, out_path):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    vmax = cm.max() if cm.size else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if vmax and cm[i, j] > 0.6 * vmax else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_patient_f1(per_patient, title, out_path):
    patients = sorted(per_patient)
    values = [per_patient[p]["macro_f1"] for p in patients]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(patients, values, color="#6366f1")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Macro F1")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=60)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def patient_files(patient_root, seizure_files_only, max_files):
    files = discover_chb_edf_files(patient_root)
    if seizure_files_only:
        summary = find_chb_summary(patient_root)
        if summary:
            info = parse_chb_summary(summary)
            sz = [fn for fn in files if info.get(fn)]
            if sz:
                files = sz
    if max_files and len(files) > max_files:
        files = files[:max_files]
    return files


def evaluate_checkpoint(model_path, chb_root, per_class, max_files, seizure_files_only, device):
    checkpoint = load_checkpoint(model_path)
    model, class_names, model_type = build_model(checkpoint)
    model.to(device)

    patients, parent = list_chb_patients(chb_root, None)
    y_true_all, y_pred_all = [], []
    per_patient = {}
    skipped = []

    for patient in patients:
        patient_root = os.path.join(parent, patient)
        files = patient_files(patient_root, seizure_files_only, max_files)
        print(f"\n--- {os.path.basename(model_path)} | {patient} | {len(files)} files ---")
        try:
            X, y = make_chb_dataset(
                patient_root,
                files,
                per_class=per_class,
                target_fs=256,
                target_channels=23,
                patient_id=patient,
                shuffle=False,
                quiet=True,
            )
        except Exception as exc:
            skipped.append({"patient": patient, "error": str(exc)})
            print(f"  SKIP {patient}: {exc}")
            continue

        y_true, y_pred = predict(model, X, y, device)
        per_patient[patient] = metrics_dict(y_true, y_pred, class_names)
        y_true_all.append(y_true)
        y_pred_all.append(y_pred)
        print(
            f"  windows={len(y_true)} acc={per_patient[patient]['accuracy']:.4f} "
            f"bal={per_patient[patient]['balanced_accuracy']:.4f} "
            f"f1={per_patient[patient]['macro_f1']:.4f}"
        )

        del X, y, y_true, y_pred
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not y_true_all:
        raise RuntimeError(f"No CHB-MIT windows evaluated for {model_path}")

    y_true_all = np.concatenate(y_true_all)
    y_pred_all = np.concatenate(y_pred_all)
    overall = metrics_dict(y_true_all, y_pred_all, class_names)
    overall.update({
        "dataset": "CHB-MIT chb01–chb24",
        "model": os.path.basename(model_path),
        "model_type": model_type,
        "device": str(device),
        "patients_evaluated": sorted(per_patient),
        "patients_skipped": skipped,
        "per_patient": per_patient,
        "evaluation_note": (
            "Windows are subsampled per class per recording. "
            "This is a corpus-wide diagnostic, not a claim of clinical performance. "
            "Existing chb01-only checkpoints are expected to generalize poorly."
        ),
    })
    del model
    return overall


def write_text_report(results, out_path):
    lines = [
        "CHB-MIT all-patient evaluation",
        "==============================",
        "",
        "Bonn models were not loaded or modified.",
        "",
    ]
    for item in results:
        lines.append(f"Checkpoint: {item['model']}")
        lines.append(f"  Windows            : {item['window_count']}")
        lines.append(f"  Accuracy           : {item['accuracy']:.4f}")
        lines.append(f"  Balanced accuracy  : {item['balanced_accuracy']:.4f}")
        lines.append(f"  Macro precision    : {item['macro_precision']:.4f}")
        lines.append(f"  Macro recall       : {item['macro_recall']:.4f}")
        lines.append(f"  Macro F1           : {item['macro_f1']:.4f}")
        lines.append(f"  Patients evaluated : {', '.join(item['patients_evaluated'])}")
        if item["patients_skipped"]:
            lines.append(f"  Skipped            : {item['patients_skipped']}")
        lines.append("  Confusion matrix   :")
        lines.append(f"    {item['confusion_matrix']}")
        lines.append("  Per-patient macro F1:")
        for pid, metrics in sorted(item["per_patient"].items()):
            lines.append(
                f"    {pid}: acc={metrics['accuracy']:.4f} "
                f"bal={metrics['balanced_accuracy']:.4f} "
                f"f1={metrics['macro_f1']:.4f} n={metrics['window_count']}"
            )
        lines.append("")
        lines.append(item["evaluation_note"])
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Evaluate CHB-MIT models on chb01–chb24.")
    parser.add_argument("--chb_root", type=str, default=DEFAULT_CHBMIT_ROOT)
    parser.add_argument(
        "--checkpoints",
        type=str,
        default="cnn_chb.pt,lstm_chb.pt,cnn_chb_all.pt,lstm_chb_all.pt",
        help="Comma-separated filenames under models/ (missing files are skipped).",
    )
    parser.add_argument(
        "--per_class",
        type=int,
        default=30,
        help="Max windows per class per recording (default: 30).",
    )
    parser.add_argument(
        "--max_files",
        type=int,
        default=0,
        help="Max EDF files per patient (default: 0 = all files).",
    )
    parser.add_argument("--seizure_files_only", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    print("Device:", device)
    print("CHB root:", args.chb_root)

    results = []
    for filename in [p.strip() for p in args.checkpoints.split(",") if p.strip()]:
        path = PROJECT_ROOT / "models" / filename
        if not path.is_file():
            print(f"Skipping missing checkpoint: {path}")
            continue
        result = evaluate_checkpoint(
            path,
            args.chb_root,
            per_class=args.per_class,
            max_files=args.max_files,
            seizure_files_only=args.seizure_files_only,
            device=device,
        )
        results.append(result)

        stem = path.stem
        plot_confusion_matrix(
            result["confusion_matrix"],
            CLASS_NAMES,
            f"{stem} overall confusion matrix",
            REPORT_DIR / f"{stem}_confusion_matrix.png",
        )
        plot_patient_f1(
            result["per_patient"],
            f"{stem} per-patient macro F1",
            REPORT_DIR / f"{stem}_per_patient_f1.png",
        )

        print("\n" + "=" * 65)
        print(result["model"], "OVERALL")
        print(f"Accuracy:          {result['accuracy']:.4f}")
        print(f"Balanced accuracy: {result['balanced_accuracy']:.4f}")
        print(f"Macro precision:   {result['macro_precision']:.4f}")
        print(f"Macro recall:      {result['macro_recall']:.4f}")
        print(f"Macro F1:          {result['macro_f1']:.4f}")
        print("Confusion matrix:")
        print(np.array(result["confusion_matrix"]))

    if not results:
        raise RuntimeError("No CHB-MIT checkpoints were evaluated.")

    json_path = REPORT_DIR / "evaluation_results.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    csv_path = REPORT_DIR / "evaluation_summary.csv"
    columns = [
        "model", "window_count", "accuracy", "balanced_accuracy",
        "macro_precision", "macro_recall", "macro_f1",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for item in results:
            writer.writerow({key: item[key] for key in columns})

    patient_csv = REPORT_DIR / "per_patient_metrics.csv"
    with patient_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model", "patient", "window_count", "accuracy",
                "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1",
            ],
        )
        writer.writeheader()
        for item in results:
            for pid, metrics in sorted(item["per_patient"].items()):
                writer.writerow({
                    "model": item["model"],
                    "patient": pid,
                    "window_count": metrics["window_count"],
                    "accuracy": metrics["accuracy"],
                    "balanced_accuracy": metrics["balanced_accuracy"],
                    "macro_precision": metrics["macro_precision"],
                    "macro_recall": metrics["macro_recall"],
                    "macro_f1": metrics["macro_f1"],
                })

    text_path = REPORT_DIR / "evaluation_report.txt"
    write_text_report(results, text_path)

    print("\nSaved reports to", REPORT_DIR)
    print("JSON:", json_path)
    print("CSV:", csv_path)
    print("Per-patient CSV:", patient_csv)
    print("Text report:", text_path)


if __name__ == "__main__":
    main()
