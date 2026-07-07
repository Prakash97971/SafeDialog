from pathlib import Path
import json
import re

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE = "mentalmanip_detailed.csv"

MIN_AGREEMENT = 66.67
MIN_AVG_CONFIDENCE = 3.0


def clean_text(text: str) -> str:
    text = str(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_multi_label_value(value) -> str:
    if pd.isna(value):
        return "None"

    value = str(value).strip()
    if not value or value.lower() == "none":
        return "None"

    parts = []
    seen = set()

    for label in value.split(","):
        label = label.strip()
        if not label or label.lower() == "none":
            continue
        if label not in seen:
            parts.append(label)
            seen.add(label)

    return ",".join(parts) if parts else "None"


def collect_atomic_labels(series: pd.Series):
    labels = set()

    for value in series.fillna("None").astype(str):
        value = normalize_multi_label_value(value)
        if value == "None":
            continue

        for label in value.split(","):
            label = label.strip()
            if label and label.lower() != "none":
                labels.add(label)

    return sorted(labels)


def load_and_aggregate_data(filename: str = INPUT_FILE) -> pd.DataFrame:
    df = pd.read_csv(RAW_DIR / filename)

    required_cols = [
        "dialogue",
        "agreement",
        "manipulative_1", "manipulative_2", "manipulative_3",
        "technique_1", "technique_2", "technique_3",
        "vulnerability_1", "vulnerability_2", "vulnerability_3",
        "confidence_1", "confidence_2", "confidence_3",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    df = df.copy()
    df["text"] = df["dialogue"].apply(clean_text)
    df = df[df["text"] != ""].copy()

    df["agreement"] = pd.to_numeric(df["agreement"], errors="coerce")
    conf_cols = ["confidence_1", "confidence_2", "confidence_3"]
    for c in conf_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["avg_confidence"] = df[conf_cols].mean(axis=1)

    df = df[
        (df["agreement"].fillna(0) >= MIN_AGREEMENT)
        & (df["avg_confidence"].fillna(0) >= MIN_AVG_CONFIDENCE)
    ].copy()

    def agg_binary(row):
        votes = [
            int(row["manipulative_1"]) if pd.notna(row["manipulative_1"]) else 0,
            int(row["manipulative_2"]) if pd.notna(row["manipulative_2"]) else 0,
            int(row["manipulative_3"]) if pd.notna(row["manipulative_3"]) else 0,
        ]
        return 1 if sum(votes) >= 2 else 0

    def agg_multilabel(row, label_prefix):
        labels = []

        for i in range(1, 4):
            manip = row.get(f"manipulative_{i}", 0)
            label_value = row.get(f"{label_prefix}_{i}", None)

            if pd.isna(label_value):
                continue

            if pd.notna(manip) and int(manip) == 0:
                continue

            value = normalize_multi_label_value(label_value)
            if value == "None":
                continue

            for label in value.split(","):
                label = label.strip()
                if label and label.lower() != "none" and label not in labels:
                    labels.append(label)

        return ",".join(labels) if labels else "None"

    df["manipulative"] = df.apply(agg_binary, axis=1)
    df["technique"] = df.apply(lambda r: agg_multilabel(r, "technique"), axis=1)
    df["vulnerability"] = df.apply(lambda r: agg_multilabel(r, "vulnerability"), axis=1)

    df = df[["text", "manipulative", "technique", "vulnerability"]].drop_duplicates().reset_index(drop=True)
    return df


def save_label_maps(df: pd.DataFrame) -> None:
    technique_labels = collect_atomic_labels(df["technique"])
    vulnerability_labels = collect_atomic_labels(df["vulnerability"])

    label_maps = {
        "binary": {"safe": 0, "manipulative": 1},
        "technique": {label: i for i, label in enumerate(technique_labels)},
        "vulnerability": {label: i for i, label in enumerate(vulnerability_labels)},
    }

    with open(PROCESSED_DIR / "label_maps.json", "w", encoding="utf-8") as f:
        json.dump(label_maps, f, indent=2, ensure_ascii=False)


def split_and_save(df: pd.DataFrame) -> None:
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=42,
        stratify=df["manipulative"],
    )

    valid_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=42,
        stratify=temp_df["manipulative"],
    )

    train_df.to_csv(PROCESSED_DIR / "train.csv", index=False)
    valid_df.to_csv(PROCESSED_DIR / "valid.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test.csv", index=False)


def main():
    df = load_and_aggregate_data(INPUT_FILE)
    save_label_maps(df)
    split_and_save(df)

    print("Saved train.csv, valid.csv, test.csv and label_maps.json")
    print("Shape:", df.shape)
    print("\nBinary label counts:")
    print(df["manipulative"].value_counts())
    print("\nTechnique samples:")
    print(df["technique"].value_counts().head(10))
    print("\nVulnerability samples:")
    print(df["vulnerability"].value_counts().head(10))


if __name__ == "__main__":
    main()