import torch
import torch.nn as nn
from transformers import DistilBertModel


class MentalManipModel(nn.Module):
    def __init__(
        self,
        model_name="distilbert-base-uncased",
        num_techniques=1,
        num_vulnerabilities=1,
        dropout=0.2,
    ):
        super().__init__()
        self.encoder = DistilBertModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size

        self.dropout = nn.Dropout(dropout)
        self.binary_head = nn.Linear(hidden_size, 2)
        self.technique_head = nn.Linear(hidden_size, num_techniques)
        self.vulnerability_head = nn.Linear(hidden_size, num_vulnerabilities)

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_state = outputs.last_hidden_state[:, 0]
        cls_state = self.dropout(cls_state)

        return {
            "binary_logits": self.binary_head(cls_state),
            "technique_logits": self.technique_head(cls_state),
            "vulnerability_logits": self.vulnerability_head(cls_state),
        }