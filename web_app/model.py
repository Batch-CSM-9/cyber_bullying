
import json
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "CALAN_v2_complete"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CALAN(nn.Module):

    def __init__(self, config, num_labels=6, dropout=0.2):
        super().__init__()

        # Build RoBERTa architecture from config, not model weights
        self.encoder = AutoModel.from_config(config)

        hidden_size = config.hidden_size
        self.num_labels = num_labels

        self.context_attention = nn.Linear(hidden_size, 1)
        self.gate = nn.Linear(hidden_size * 2, hidden_size)

        self.label_queries = nn.Parameter(
            torch.empty(num_labels, hidden_size)
        )
        nn.init.xavier_uniform_(self.label_queries)

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, 1)

    def forward(self, input_ids, attention_mask):

        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        hidden = outputs.last_hidden_state
        cls = hidden[:, 0, :]

        scores = self.context_attention(hidden).squeeze(-1)
        scores = scores.masked_fill(
            attention_mask == 0,
            torch.finfo(scores.dtype).min
        )

        weights = torch.softmax(scores, dim=1)
        context = torch.sum(
            hidden * weights.unsqueeze(-1), dim=1
        )

        combined = torch.cat([cls, context], dim=-1)
        gate = torch.sigmoid(self.gate(combined))
        fused = gate * cls + (1 - gate) * context

        label_scores = torch.einsum(
            "bld,nd->bln", hidden, self.label_queries
        )

        label_scores = label_scores.masked_fill(
            attention_mask.unsqueeze(-1) == 0,
            torch.finfo(label_scores.dtype).min
        )

        label_weights = torch.softmax(label_scores, dim=1)

        label_context = torch.einsum(
            "bln,bld->bnd", label_weights, hidden
        )

        fused = fused.unsqueeze(1).expand(
            -1, self.num_labels, -1
        )

        features = torch.cat(
            [fused, label_context], dim=-1
        )

        features = self.dropout(features)

        logits = self.classifier(features).squeeze(-1)

        return logits


def load_model():

    config = AutoConfig.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True
    )

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True
    )

    with open(MODEL_DIR / "labels.json") as f:
        labels = json.load(f)

    with open(MODEL_DIR / "thresholds.json") as f:
        thresholds = json.load(f)

    model = CALAN(
        config=config,
        num_labels=len(labels)
    )

    checkpoint = torch.load(
        MODEL_DIR / "best_calan_v2.pt",
        map_location="cpu",
        weights_only=True
    )

    # Load all trained weights
    model.load_state_dict(checkpoint, strict=True)

    model.to(DEVICE)
    model.eval()

    print("CALAN-v2 loaded successfully!")
    print("Device:", DEVICE)

    return model, tokenizer, labels, thresholds


model, tokenizer, labels, thresholds = load_model()


def predict_comment(comment):

    if not comment or not comment.strip():
        raise ValueError("Please enter a comment.")

    inputs = tokenizer(
        comment,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=256
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        logits = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"]
        )

        probabilities = torch.sigmoid(logits)[0].cpu().tolist()

    results = []

    for i, label in enumerate(labels):

        probability = probabilities[i]
        threshold = float(thresholds[label])

        results.append({
            "label": label,
            "probability": round(probability, 4),
            "percentage": round(probability * 100, 2),
            "detected": probability >= threshold
        })

    return results
