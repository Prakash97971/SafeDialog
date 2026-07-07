from pathlib import Path
import json

import pandas as pd
import torch
from torch.utils.data import Dataset


class MentalManipDataset(Dataset):
    def __init__(self, csv_file, tokenizer, max_length=256, label_map_path=None):
        self.df = pd.read_csv(csv_file).reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length

        if label_map_path is None:
            label_map_path = Path(csv_file).resolve().parent / "label_maps.json"

        with open(label_map_path, "r", encoding="utf-8") as f:
            label_maps = json.load(f)

        self.technique_map = self._clean_label_map(label_maps["technique"])
        self.vulnerability_map = self._clean_label_map(label_maps["vulnerability"])

        self.num_techniques = len(self.technique_map)
        self.num_vulnerabilities = len(self.vulnerability_map)

    def _clean_label_map(self, label_map):
        ordered = sorted(label_map.items(), key=lambda x: x[1])
        labels = [
            label.strip()
            for label, _ in ordered
            if str(label).strip() not in {"", "None", "nan"}
        ]
        return {label: idx for idx, label in enumerate(labels)}

    def _parse_multi_labels(self, value):
        if pd.isna(value):
            return []
        value = str(value).strip()
        if not value or value.lower() == "none":
            return []
        return [
            x.strip()
            for x in value.split(",")
            if x.strip() and x.strip().lower() != "none"
        ]

    def _to_multi_hot(self, value, label_map):
        vec = torch.zeros(len(label_map), dtype=torch.float)
        labels = self._parse_multi_labels(value)
        for label in labels:
            if label in label_map:
                vec[label_map[label]] = 1.0
        return vec

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        text = str(row["text"])
        manipulative = int(row["manipulative"])

        technique = row["technique"] if "technique" in self.df.columns else None
        vulnerability = row["vulnerability"] if "vulnerability" in self.df.columns else None

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "manipulative": torch.tensor(manipulative, dtype=torch.long),
            "technique": self._to_multi_hot(technique, self.technique_map),
            "vulnerability": self._to_multi_hot(vulnerability, self.vulnerability_map),
        }