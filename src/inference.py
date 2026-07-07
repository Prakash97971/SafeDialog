from __future__ import annotations

from pathlib import Path
import json
import re
import sys

import torch
from transformers import AutoTokenizer

# ---------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------
def resolve_project_dir() -> Path:
    candidates = [
        Path("/content/SafeDialog"),
        Path("/content/drive/MyDrive/SafeDialog"),
        Path.cwd().resolve(),
        Path.cwd().resolve() / "SafeDialog",
        Path(__file__).resolve().parents[1],
    ]

    for cand in candidates:
        if (cand / "models" / "multitask_distilbert").exists():
            return cand

    for cand in candidates:
        if cand.exists():
            return cand

    return Path.cwd().resolve()


PROJECT_DIR = resolve_project_dir()
SRC_DIR = PROJECT_DIR / "src"
MODEL_DIR = PROJECT_DIR / "models" / "multitask_distilbert"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from model import MentalManipModel


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def clean_text(text: str) -> str:
    text = str(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _fallback_threshold(training_meta: dict, key: str, default: float = 0.5) -> float:
    return float(training_meta.get(key, training_meta.get("threshold", default)))


def load_artifacts():
    with open(MODEL_DIR / "training_meta.json", "r", encoding="utf-8") as f:
        training_meta = json.load(f)

    technique_labels = training_meta["technique_labels"]
    vulnerability_labels = training_meta["vulnerability_labels"]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

    model = MentalManipModel(
        model_name=training_meta["model_name"],
        num_techniques=len(technique_labels),
        num_vulnerabilities=len(vulnerability_labels),
        dropout=0.2,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(MODEL_DIR / "best_model.pt", map_location=device)
    model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()

    return model, tokenizer, technique_labels, vulnerability_labels, training_meta, device


def decode_multilabel(probabilities, labels, threshold):
    predictions = []

    for i, label in enumerate(labels):
        score = float(probabilities[i])
        if score >= threshold:
            predictions.append(
                {
                    "label": label,
                    "confidence": round(score, 4),
                }
            )

    if not predictions:
        idx = int(torch.argmax(probabilities).item())
        predictions.append(
            {
                "label": labels[idx],
                "confidence": round(float(probabilities[idx]), 4),
            }
        )

    predictions.sort(key=lambda x: x["confidence"], reverse=True)
    return predictions


@torch.no_grad()
def predict(text: str):
    model, tokenizer, technique_labels, vulnerability_labels, training_meta, device = load_artifacts()

    text = clean_text(text)

    encoding = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=int(training_meta["max_length"]),
        return_tensors="pt",
    )

    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    binary_probs = torch.softmax(outputs["binary_logits"], dim=1)[0]
    technique_probs = torch.sigmoid(outputs["technique_logits"])[0]
    vulnerability_probs = torch.sigmoid(outputs["vulnerability_logits"])[0]

    manipulative_probability = float(binary_probs[1].item())
    safe_probability = float(binary_probs[0].item())

    binary_threshold = _fallback_threshold(training_meta, "binary_threshold", 0.5)
    technique_threshold = _fallback_threshold(training_meta, "technique_threshold", 0.5)
    vulnerability_threshold = _fallback_threshold(training_meta, "vulnerability_threshold", 0.5)

    prediction = "manipulative" if manipulative_probability >= binary_threshold else "safe"

    result = {
        "prediction": prediction,
        "safe_probability": round(safe_probability, 4),
        "manipulative_probability": round(manipulative_probability, 4),
        "risk_score": round(manipulative_probability, 4),
        "techniques": decode_multilabel(
            technique_probs,
            technique_labels,
            technique_threshold,
        ),
        "vulnerabilities": decode_multilabel(
            vulnerability_probs,
            vulnerability_labels,
            vulnerability_threshold,
        ),
    }

    return result


if __name__ == "__main__":
    sample = """
    You don't need your friends anymore.
    They don't really care about you.
    I am the only one who truly understands you.
    """

    output = predict(sample)
    print(json.dumps(output, indent=2, ensure_ascii=False))