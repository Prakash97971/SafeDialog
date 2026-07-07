from pathlib import Path
import json
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report
from transformers import AutoTokenizer


def resolve_project_dir() -> Path:
    candidates = [
        Path("/content/SafeDialog"),
        Path("/content/drive/MyDrive/SafeDialog"),
        Path.cwd().resolve(),
        Path.cwd().resolve() / "SafeDialog",
    ]
    for cand in candidates:
        if (cand / "data" / "processed").exists() and (cand / "src").exists():
            return cand
    for cand in candidates:
        if cand.exists():
            return cand
    return Path.cwd().resolve()


PROJECT_DIR = resolve_project_dir()
SRC_DIR = PROJECT_DIR / "src"
DATA_DIR = PROJECT_DIR / "data" / "processed"
MODEL_DIR = PROJECT_DIR / "models" / "multitask_distilbert"

sys.path.insert(0, str(SRC_DIR))

from dataset import MentalManipDataset
from model import MentalManipModel


def multilabel_pred(logits: torch.Tensor, threshold: float) -> torch.Tensor:
    return (torch.sigmoid(logits) >= threshold).long()


def evaluate_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(DATA_DIR / "label_maps.json", "r", encoding="utf-8") as f:
        label_maps = json.load(f)

    technique_map = label_maps["technique"]
    vulnerability_map = label_maps["vulnerability"]

    technique_labels = [label for label, _ in sorted(technique_map.items(), key=lambda x: x[1])]
    vulnerability_labels = [label for label, _ in sorted(vulnerability_map.items(), key=lambda x: x[1])]

    with open(MODEL_DIR / "training_meta.json", "r", encoding="utf-8") as f:
        training_meta = json.load(f)

    model_name = training_meta.get("model_name", "distilbert-base-uncased")
    max_length = int(training_meta.get("max_length", 256))
    binary_threshold = float(training_meta.get("binary_threshold", 0.50))
    technique_threshold = float(training_meta.get("technique_threshold", 0.50))
    vulnerability_threshold = float(training_meta.get("vulnerability_threshold", 0.50))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

    test_ds = MentalManipDataset(
        csv_file=str(DATA_DIR / "test.csv"),
        tokenizer=tokenizer,
        max_length=max_length,
        label_map_path=str(DATA_DIR / "label_maps.json"),
    )

    test_loader = DataLoader(test_ds, batch_size=8, shuffle=False, num_workers=0)

    model = MentalManipModel(
        model_name=model_name,
        num_techniques=len(technique_map),
        num_vulnerabilities=len(vulnerability_map),
        dropout=0.2,
    ).to(device)

    model.load_state_dict(torch.load(MODEL_DIR / "best_model.pt", map_location=device))
    model.eval()

    y_bin_true, y_bin_pred = [], []
    y_tech_true, y_tech_pred = [], []
    y_vuln_true, y_vuln_pred = [], []

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

            bin_prob = torch.softmax(outputs["binary_logits"], dim=1)[:, 1]
            bin_pred = (bin_prob >= binary_threshold).long()

            tech_pred = multilabel_pred(outputs["technique_logits"], technique_threshold)
            vuln_pred = multilabel_pred(outputs["vulnerability_logits"], vulnerability_threshold)

            y_bin_true.extend(batch["manipulative"].cpu().tolist())
            y_bin_pred.extend(bin_pred.cpu().tolist())

            y_tech_true.extend(batch["technique"].cpu().tolist())
            y_tech_pred.extend(tech_pred.cpu().tolist())

            y_vuln_true.extend(batch["vulnerability"].cpu().tolist())
            y_vuln_pred.extend(vuln_pred.cpu().tolist())

    y_tech_true = np.array(y_tech_true)
    y_tech_pred = np.array(y_tech_pred)
    y_vuln_true = np.array(y_vuln_true)
    y_vuln_pred = np.array(y_vuln_pred)

    results = {
        "binary_accuracy": accuracy_score(y_bin_true, y_bin_pred),
        "binary_f1_macro": f1_score(y_bin_true, y_bin_pred, average="macro", zero_division=0),
        "technique_subset_accuracy": accuracy_score(y_tech_true, y_tech_pred),
        "technique_micro_f1": f1_score(y_tech_true, y_tech_pred, average="micro", zero_division=0),
        "technique_macro_f1": f1_score(y_tech_true, y_tech_pred, average="macro", zero_division=0),
        "vulnerability_subset_accuracy": accuracy_score(y_vuln_true, y_vuln_pred),
        "vulnerability_micro_f1": f1_score(y_vuln_true, y_vuln_pred, average="micro", zero_division=0),
        "vulnerability_macro_f1": f1_score(y_vuln_true, y_vuln_pred, average="macro", zero_division=0),
    }

    results["combined_score"] = (
        0.30 * results["binary_f1_macro"]
        + 0.40 * results["technique_micro_f1"]
        + 0.30 * results["vulnerability_micro_f1"]
    )

    print("\nTest Results")
    print("-" * 50)
    for k, v in results.items():
        print(f"{k}: {v:.4f}")

    print("\nBinary Classification Report")
    print(classification_report(y_bin_true, y_bin_pred, digits=4, zero_division=0))

    print("\nTechnique Multi-label Report")
    print(
        classification_report(
            y_tech_true,
            y_tech_pred,
            target_names=technique_labels,
            digits=4,
            zero_division=0,
        )
    )

    print("\nVulnerability Multi-label Report")
    print(
        classification_report(
            y_vuln_true,
            y_vuln_pred,
            target_names=vulnerability_labels,
            digits=4,
            zero_division=0,
        )
    )

    with open(MODEL_DIR / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nSaved metrics to: {MODEL_DIR / 'test_metrics.json'}")


if __name__ == "__main__":
    evaluate_model()