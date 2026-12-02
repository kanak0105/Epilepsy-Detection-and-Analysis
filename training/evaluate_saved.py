
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

# Ensure imports work when this file is run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models import EEGCNN, EEGLSTM
from src.data_utils import make_bonn_dataset, make_chb_dataset


# --------------------------------------------------
# Paths and settings
# --------------------------------------------------
MODEL_DIR = PROJECT_ROOT / "models"
BONN_ROOT = PROJECT_ROOT / "data" / "raw" / "bonn"
CHB_ROOT = Path(r"D:\Final_Year_Project\Egg_dataset\chbmit\chb01")
REPORT_DIR = PROJECT_ROOT / "reports" / "saved_model_evaluation"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64

# Limit CHB windows per class per EDF to control memory.
# This is a diagnostic sample, not an independent test set.
CHB_PER_CLASS_PER_EDF = 50


def load_checkpoint(path):
    """Load saved weights without training or modifying the checkpoint."""
    try:
        checkpoint = torch.load(
            path, map_location="cpu", weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")

    if "model_state" not in checkpoint:
        raise ValueError(f"Unexpected checkpoint format: {path}")

    return checkpoint


def build_model(model_type, checkpoint):
    channels = int(checkpoint["input_channels"])
    classes = checkpoint["classes"]
    n_classes = len(classes)

    if model_type == "cnn":
        model = EEGCNN(
            in_channels=channels,
            n_classes=n_classes,
        )
    elif model_type == "lstm":
        # These saved checkpoints use the legacy, one-layer,
        # unidirectional LSTM with hidden size 64.
        model = EEGLSTM(
            input_size=channels,
            hidden=64,
            n_classes=n_classes,
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(DEVICE)
    model.eval()

    return model, classes


def evaluate_model(model, X, y, class_names, model_name, dataset_name):
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)

    if len(X) == 0:
        raise ValueError(f"No windows available for {dataset_name}")

    if X.ndim != 3:
        raise ValueError(
            f"Expected EEG data shape (samples, channels, time), got {X.shape}"
        )

    if X.shape[1] != model_input_channels(model):
        raise ValueError(
            f"Channel mismatch: data has {X.shape[1]} channels, "
            f"model expects {model_input_channels(model)}"
        )

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X), torch.from_numpy(y)),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    predictions = []
    actual = []

    with torch.inference_mode():
        for xb, yb in loader:
            xb = xb.to(DEVICE)
            logits = model(xb)
            pred = torch.argmax(logits, dim=1)

            predictions.extend(pred.cpu().numpy().tolist())
            actual.extend(yb.numpy().tolist())

    labels = list(range(len(class_names)))
    accuracy = accuracy_score(actual, predictions)
    balanced_acc = balanced_accuracy_score(actual, predictions)

    precision, recall, f1, _ = precision_recall_fscore_support(
        actual,
        predictions,
        labels=labels,
        average="macro",
        zero_division=0,
    )

    cm = confusion_matrix(actual, predictions, labels=labels)
    report = classification_report(
        actual,
        predictions,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    result = {
        "dataset": dataset_name,
        "model": model_name,
        "device": str(DEVICE),
        "window_count": len(actual),
        "class_names": class_names,
        "actual_class_counts": {
            name: int(np.sum(np.asarray(actual) == i))
            for i, name in enumerate(class_names)
        },
        "predicted_class_counts": {
            name: int(np.sum(np.asarray(predictions) == i))
            for i, name in enumerate(class_names)
        },
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_acc),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "evaluation_note": (
            "Diagnostic evaluation on generated dataset windows; "
            "not an independent held-out test result."
        ),
    }

    print("\n" + "=" * 65)
    print(f"Dataset: {dataset_name} | Model: {model_name}")
    print(f"Windows evaluated: {len(actual)}")
    print(f"Accuracy:          {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Balanced accuracy: {balanced_acc:.4f}")
    print(f"Macro precision:   {precision:.4f}")
    print(f"Macro recall:      {recall:.4f}")
    print(f"Macro F1-score:    {f1:.4f}")
    print("\nActual class counts:")
    print(result["actual_class_counts"])
    print("\nConfusion matrix (rows = actual, columns = predicted):")
    print("Class order:", class_names)
    print(cm)
    print("\nPer-class report:")
    print(classification_report(
        actual,
        predictions,
        labels=labels,
        target_names=class_names,
        zero_division=0,
    ))

    return result


def model_input_channels(model):
    if isinstance(model, EEGCNN):
        return model.features[0].in_channels
    if isinstance(model, EEGLSTM):
        return model.lstm.input_size
    raise TypeError("Unsupported model architecture")


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Device:", DEVICE)
    print("Project:", PROJECT_ROOT)
    print("Loading Bonn dataset...")
    X_bonn, y_bonn = make_bonn_dataset(
        root=str(BONN_ROOT),
        per_class=300,
        seed=42,
    )
    print("Bonn data shape:", X_bonn.shape, "| labels:", y_bonn.shape)

    print("\nLoading CHB-MIT CHB01 dataset...")
    if not CHB_ROOT.is_dir():
        raise FileNotFoundError(f"CHB01 folder not found: {CHB_ROOT}")

    X_chb, y_chb = make_chb_dataset(
        root=str(CHB_ROOT),
        per_class=CHB_PER_CLASS_PER_EDF,
        seed=42,
    )
    print("CHB data shape:", X_chb.shape, "| labels:", y_chb.shape)

    # The saved checkpoints define the intended label order.
    jobs = [
        ("cnn_bonn.pt", "cnn", "Bonn", X_bonn, y_bonn),
        ("lstm_bonn.pt", "lstm", "Bonn", X_bonn, y_bonn),
        ("cnn_chb.pt", "cnn", "CHB-MIT CHB01", X_chb, y_chb),
        ("lstm_chb.pt", "lstm", "CHB-MIT CHB01", X_chb, y_chb),
    ]

    results = []

    for filename, model_type, dataset_name, X, y in jobs:
        checkpoint_path = MODEL_DIR / filename
        if not checkpoint_path.is_file():
            print(f"\nSkipping missing checkpoint: {checkpoint_path}")
            continue

        checkpoint = load_checkpoint(checkpoint_path)
        model, class_names = build_model(model_type, checkpoint)

        result = evaluate_model(
            model,
            X,
            y,
            class_names,
            model_name=filename,
            dataset_name=dataset_name,
        )
        results.append(result)

        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    if not results:
        raise RuntimeError("No saved checkpoints were evaluated.")

    json_path = REPORT_DIR / "evaluation_results.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    csv_path = REPORT_DIR / "evaluation_summary.csv"
    columns = [
        "dataset", "model", "window_count", "accuracy",
        "balanced_accuracy", "macro_precision", "macro_recall",
        "macro_f1",
    ]

    import csv
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for item in results:
            writer.writerow({key: item[key] for key in columns})

    print("\nEvaluation finished.")
    print("JSON report:", json_path)
    print("CSV summary:", csv_path)
    print("Saved checkpoints were not modified.")


if __name__ == "__main__":
    main()
