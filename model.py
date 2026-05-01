"""
Load frozen mBERT and extract hidden states.
We freeze the model completely — probes are trained on top,
so we never update mBERT's weights.
"""

import torch
from transformers import BertTokenizerFast, BertModel
from typing import List, Tuple
import numpy as np


MODEL_NAME = "bert-base-multilingual-cased"


def load_model(device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {MODEL_NAME} on {device}...")
    tokenizer = BertTokenizerFast.from_pretrained(MODEL_NAME)
    model     = BertModel.from_pretrained(MODEL_NAME, output_hidden_states=True)
    model     = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    print(f"Model loaded. Layers: {model.config.num_hidden_layers}")
    return model, tokenizer, device


def get_hidden_states(
    model, tokenizer, sentences: List[str], device: str, batch_size: int = 32
) -> np.ndarray:
    """
    Extract hidden states for all layers.

    Returns:
        np.ndarray of shape (n_sentences, n_layers+1, hidden_size)
        where layer 0 = embedding, layers 1..12 = transformer layers.
        We use the [CLS] token representation for each sentence.
    """
    all_states = []

    for i in range(0, len(sentences), batch_size):
        batch = sentences[i : i + batch_size]
        enc   = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            out = model(**enc)

        # out.hidden_states: tuple of (n_layers+1) tensors, each (batch, seq, hidden)
        # Take [CLS] token (position 0) from each layer
        cls_per_layer = torch.stack(
            [h[:, 0, :] for h in out.hidden_states], dim=1
        )  # (batch, n_layers+1, hidden)

        all_states.append(cls_per_layer.cpu().numpy())

    return np.concatenate(all_states, axis=0)  # (n_sentences, n_layers+1, hidden)
