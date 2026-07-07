from pathlib import Path
import json
import math
import random
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

# -------------------------
# Project paths
# -------------------------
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
MODEL_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SRC_DIR))

from dataset import MentalManipDataset
from model import MentalManipModel

# -------------------------
# Config
# -------------------------
MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 256
BATCH_SIZE = 8
GRAD_ACCUM_STEPS = 2
EPOCHS = 10
LR = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10
PATIENCE = 3
SEED = 42

BINARY_W = 0.30
TECHNIQUE_W = 0.40
VULN_W = 0.30

BINARY_THRESHOLD_GRID = np.round(np.arange(0.25, 0.76, 0.02), 2)
MULTILABEL_THRESHOLD_GRID = np.round(np.arange(0.05, 0.61, 0.05), 2)


# -------------------------
# Utils
# -------------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_multi_labels(value):
    if pd.isna(value):
        return []
    value = str(value).strip()
    if not value or value.lower() == "none":
        return []

    labels = []
    seen = set()
    for part in value.split(","):
        part = part.strip()
        if not part or part.lower() == "none" or part in seen:
            continue
        labels.append(part)
        seen.add(part)
    return labels


def compute_binary_weights(series: pd.Series) -> torch.Tensor:
    counts = series.value_counts().to_dict()
    total = len(series)
    c0 = max(counts.get(0, 1), 1)
    c1 = max(counts.get(1, 1), 1)
    w0 = total / (2.0 * c0)
    w1 = total / (2.0 * c1)
    return torch.tensor([w0, w1], dtype=torch.float)


def compute_pos_weight_vector(series: pd.Series, label_map: dict) -> torch.Tensor:
    ordered_labels = [label for label, _ in sorted(label_map.items(), key=lambda x: x[1])]
    counts = np.zeros(len(ordered_labels), dtype=np.float32)

    for value in series:
        labels = parse_multi_labels(value)
        for label in labels:
            if label in label_map:
                counts[label_map[label]] += 1.0

    counts = np.maximum(counts, 1.0)
    n = float(len(series))
    pos_weight = (n - counts) / counts
    pos_weight = np.clip(pos_weight, 1.0, 20.0)
    return torch.tensor(pos_weight, dtype=torch.float)


def collect_outputs(model, dataloader, device):
    binary_true, binary_prob = [], []
    tech_true, tech_prob = [], []
    vuln_true, vuln_prob = [], []

    model.eval()
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating", leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

            bin_probs = torch.softmax(outputs["binary_logits"], dim=1)[:, 1].detach().cpu().numpy()
            tech_probs = torch.sigmoid(outputs["technique_logits"]).detach().cpu().numpy()
            vuln_probs = torch.sigmoid(outputs["vulnerability_logits"]).detach().cpu().numpy()

            binary_true.append(batch["manipulative"].cpu().numpy())
            binary_prob.append(bin_probs)

            tech_true.append(batch["technique"].cpu().numpy())
            tech_prob.append(tech_probs)

            vuln_true.append(batch["vulnerability"].cpu().numpy())
            vuln_prob.append(vuln_probs)

    return {
        "binary_true": np.concatenate(binary_true, axis=0),
        "binary_prob": np.concatenate(binary_prob, axis=0),
        "technique_true": np.vstack(tech_true),
        "technique_prob": np.vstack(tech_prob),
        "vulnerability_true": np.vstack(vuln_true),
        "vulnerability_prob": np.vstack(vuln_prob),
    }


def tune_binary_threshold(y_true, y_prob):
    best_threshold = 0.50
    best_score = -1.0

    for threshold in BINARY_THRESHOLD_GRID:
        y_pred = (y_prob >= threshold).astype(int)
        score = f1_score(y_true, y_pred, average="macro", zero_division=0)
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)

    return best_threshold, best_score


def tune_multilabel_threshold(y_true, y_prob):
    best_threshold = 0.50
    best_score = -1.0

    for threshold in MULTILABEL_THRESHOLD_GRID:
        y_pred = (y_prob >= threshold).astype(int)
        score = f1_score(y_true, y_pred, average="micro", zero_division=0)
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)

    return best_threshold, best_score


def compute_metrics(outputs, binary_threshold, technique_threshold, vulnerability_threshold):
    y_bin_true = outputs["binary_true"]
    y_bin_prob = outputs["binary_prob"]
    y_tech_true = outputs["technique_true"]
    y_tech_prob = outputs["technique_prob"]
    y_vuln_true = outputs["vulnerability_true"]
    y_vuln_prob = outputs["vulnerability_prob"]

    y_bin_pred = (y_bin_prob >= binary_threshold).astype(int)
    y_tech_pred = (y_tech_prob >= technique_threshold).astype(int)
    y_vuln_pred = (y_vuln_prob >= vulnerability_threshold).astype(int)

    metrics = {
        "binary_acc": accuracy_score(y_bin_true, y_bin_pred),
        "binary_f1_macro": f1_score(y_bin_true, y_bin_pred, average="macro", zero_division=0),
        "technique_subset_acc": accuracy_score(y_tech_true, y_tech_pred),
        "technique_micro_f1": f1_score(y_tech_true, y_tech_pred, average="micro", zero_division=0),
        "technique_macro_f1": f1_score(y_tech_true, y_tech_pred, average="macro", zero_division=0),
        "vulnerability_subset_acc": accuracy_score(y_vuln_true, y_vuln_pred),
        "vulnerability_micro_f1": f1_score(y_vuln_true, y_vuln_pred, average="micro", zero_division=0),
        "vulnerability_macro_f1": f1_score(y_vuln_true, y_vuln_pred, average="macro", zero_division=0),
    }

    metrics["combined_score"] = (
        BINARY_W * metrics["binary_f1_macro"]
        + TECHNIQUE_W * metrics["technique_micro_f1"]
        + VULN_W * metrics["vulnerability_micro_f1"]
    )

    return metrics


def train_one_epoch(
    model,
    dataloader,
    optimizer,
    scheduler,
    scaler,
    device,
    binary_loss_fn,
    technique_loss_fn,
    vuln_loss_fn,
):
    model.train()
    running_loss = 0.0
    optimizer.zero_grad(set_to_none=True)

    use_amp = device.type == "cuda"

    for step, batch in enumerate(tqdm(dataloader, desc="Training", leave=False)):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        bin_labels = batch["manipulative"].to(device)
        tech_labels = batch["technique"].to(device).float()
        vuln_labels = batch["vulnerability"].to(device).float()

        with torch.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

            bin_loss = binary_loss_fn(outputs["binary_logits"], bin_labels)
            tech_loss = technique_loss_fn(outputs["technique_logits"], tech_labels)
            vuln_loss = vuln_loss_fn(outputs["vulnerability_logits"], vuln_labels)

            loss = (
                BINARY_W * bin_loss
                + TECHNIQUE_W * tech_loss
                + VULN_W * vuln_loss
            )

            loss = loss / GRAD_ACCUM_STEPS

        scaler.scale(loss).backward()
        running_loss += loss.item() * GRAD_ACCUM_STEPS

        if (step + 1) % GRAD_ACCUM_STEPS == 0 or (step + 1) == len(dataloader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

    return running_loss / len(dataloader)


def main():
    set_seed(SEED)

    train_path = DATA_DIR / "train.csv"
    valid_path = DATA_DIR / "valid.csv"
    test_path = DATA_DIR / "test.csv"
    label_map_path = DATA_DIR / "label_maps.json"

    assert train_path.exists(), f"Missing file: {train_path}"
    assert valid_path.exists(), f"Missing file: {valid_path}"
    assert test_path.exists(), f"Missing file: {test_path}"
    assert label_map_path.exists(), f"Missing file: {label_map_path}"

    with open(label_map_path, "r", encoding="utf-8") as f:
        label_maps = json.load(f)

    technique_map = label_maps["technique"]
    vulnerability_map = label_maps["vulnerability"]

    num_techniques = len(technique_map)
    num_vulnerabilities = len(vulnerability_map)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_ds = MentalManipDataset(
        csv_file=str(train_path),
        tokenizer=tokenizer,
        max_length=MAX_LENGTH,
        label_map_path=str(label_map_path),
    )
    valid_ds = MentalManipDataset(
        csv_file=str(valid_path),
        tokenizer=tokenizer,
        max_length=MAX_LENGTH,
        label_map_path=str(label_map_path),
    )
    test_ds = MentalManipDataset(
        csv_file=str(test_path),
        tokenizer=tokenizer,
        max_length=MAX_LENGTH,
        label_map_path=str(label_map_path),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    binary_weights = compute_binary_weights(train_ds.df["manipulative"]).to(device)
    technique_pos_weight = compute_pos_weight_vector(train_ds.df["technique"], technique_map).to(device)
    vuln_pos_weight = compute_pos_weight_vector(train_ds.df["vulnerability"], vulnerability_map).to(device)

    binary_loss_fn = nn.CrossEntropyLoss(weight=binary_weights)
    technique_loss_fn = nn.BCEWithLogitsLoss(pos_weight=technique_pos_weight)
    vuln_loss_fn = nn.BCEWithLogitsLoss(pos_weight=vuln_pos_weight)

    model = MentalManipModel(
        model_name=MODEL_NAME,
        num_techniques=num_techniques,
        num_vulnerabilities=num_vulnerabilities,
        dropout=0.2,
    ).to(device)

    if device.type == "cuda":
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
        except Exception:
            pass

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    total_update_steps = math.ceil(len(train_loader) / GRAD_ACCUM_STEPS) * EPOCHS
    warmup_steps = int(total_update_steps * WARMUP_RATIO)

    scheduler = get_linear_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_update_steps,
    )

    try:
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    best_score = -1.0
    best_epoch = -1
    patience_counter = 0

    best_binary_threshold = 0.50
    best_technique_threshold = 0.50
    best_vulnerability_threshold = 0.50

    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            binary_loss_fn=binary_loss_fn,
            technique_loss_fn=technique_loss_fn,
            vuln_loss_fn=vuln_loss_fn,
        )

        val_outputs = collect_outputs(model, valid_loader, device)

        binary_threshold, _ = tune_binary_threshold(
            val_outputs["binary_true"],
            val_outputs["binary_prob"],
        )
        technique_threshold, _ = tune_multilabel_threshold(
            val_outputs["technique_true"],
            val_outputs["technique_prob"],
        )
        vulnerability_threshold, _ = tune_multilabel_threshold(
            val_outputs["vulnerability_true"],
            val_outputs["vulnerability_prob"],
        )

        val_metrics = compute_metrics(
            val_outputs,
            binary_threshold=binary_threshold,
            technique_threshold=technique_threshold,
            vulnerability_threshold=vulnerability_threshold,
        )

        print(f"Train loss: {train_loss:.4f}")
        print(
            f"Valid | "
            f"bin_acc={val_metrics['binary_acc']:.4f} | "
            f"bin_f1={val_metrics['binary_f1_macro']:.4f} | "
            f"tech_subset={val_metrics['technique_subset_acc']:.4f} | "
            f"tech_micro_f1={val_metrics['technique_micro_f1']:.4f} | "
            f"vuln_subset={val_metrics['vulnerability_subset_acc']:.4f} | "
            f"vuln_micro_f1={val_metrics['vulnerability_micro_f1']:.4f} | "
            f"score={val_metrics['combined_score']:.4f} | "
            f"thr(bin/tech/vuln)={binary_threshold:.2f}/{technique_threshold:.2f}/{vulnerability_threshold:.2f}"
        )

        if val_metrics["combined_score"] > best_score:
            best_score = val_metrics["combined_score"]
            best_epoch = epoch + 1
            patience_counter = 0

            best_binary_threshold = binary_threshold
            best_technique_threshold = technique_threshold
            best_vulnerability_threshold = vulnerability_threshold

            torch.save(model.state_dict(), MODEL_DIR / "best_model.pt")
            tokenizer.save_pretrained(MODEL_DIR)

            with open(MODEL_DIR / "training_meta.json", "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "model_name": MODEL_NAME,
                        "max_length": MAX_LENGTH,
                        "binary_weights": [float(x) for x in binary_weights.detach().cpu().tolist()],
                        "technique_labels": [
                            label for label, _ in sorted(technique_map.items(), key=lambda x: x[1])
                        ],
                        "vulnerability_labels": [
                            label for label, _ in sorted(vulnerability_map.items(), key=lambda x: x[1])
                        ],
                        "best_epoch": best_epoch,
                        "best_score": best_score,
                        "binary_threshold": best_binary_threshold,
                        "technique_threshold": best_technique_threshold,
                        "vulnerability_threshold": best_vulnerability_threshold,
                    },
                    f,
                    indent=2,
                    ensure_ascii=False,
                )

            print("Saved new best model.")
        else:
            patience_counter += 1
            print(f"No improvement. Patience: {patience_counter}/{PATIENCE}")

            if patience_counter >= PATIENCE:
                print("Early stopping triggered.")
                break

    print(f"\nBest epoch: {best_epoch}")
    print(f"Best validation score: {best_score:.4f}")

    best_model = MentalManipModel(
        model_name=MODEL_NAME,
        num_techniques=num_techniques,
        num_vulnerabilities=num_vulnerabilities,
        dropout=0.2,
    ).to(device)
    best_model.load_state_dict(torch.load(MODEL_DIR / "best_model.pt", map_location=device))

    test_outputs = collect_outputs(best_model, test_loader, device)
    test_metrics = compute_metrics(
        test_outputs,
        binary_threshold=best_binary_threshold,
        technique_threshold=best_technique_threshold,
        vulnerability_threshold=best_vulnerability_threshold,
    )

    print("\nTest metrics:")
    print(
        f"Test | "
        f"bin_acc={test_metrics['binary_acc']:.4f} | "
        f"bin_f1={test_metrics['binary_f1_macro']:.4f} | "
        f"tech_subset={test_metrics['technique_subset_acc']:.4f} | "
        f"tech_micro_f1={test_metrics['technique_micro_f1']:.4f} | "
        f"vuln_subset={test_metrics['vulnerability_subset_acc']:.4f} | "
        f"vuln_micro_f1={test_metrics['vulnerability_micro_f1']:.4f} | "
        f"score={test_metrics['combined_score']:.4f}"
    )

    with open(MODEL_DIR / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2, ensure_ascii=False)

    print(f"\nSaved model to: {MODEL_DIR}")


if __name__ == "__main__":
    main()