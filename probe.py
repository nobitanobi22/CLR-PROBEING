"""
Linear Probe — trained on frozen mBERT hidden states.

For each layer, we train a logistic regression classifier
to predict POS tags from the [CLS] hidden state.
Accuracy per layer tells us where syntactic structure is encoded.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from typing import List, Tuple, Dict
from dataset import Sentence, POS2IDX, LANGUAGES


def extract_xy(sentences: List[Sentence],
               hidden_states: np.ndarray,
               layer: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Get features and labels for a specific layer.

    Args:
        hidden_states: (n_sentences, n_layers+1, hidden_size)
        layer:         which layer to probe (0 = embedding, 1..12 = transformer)
    """
    X = hidden_states[:, layer, :]          # (n_sentences, hidden_size)
    y = np.array([s.label for s in sentences])
    return X, y


def train_probe(X_train: np.ndarray, y_train: np.ndarray,
                max_iter: int = 1000) -> Tuple[LogisticRegression, StandardScaler]:
    """Train a logistic regression probe with standard scaling."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    probe = LogisticRegression(max_iter=max_iter, C=1.0, solver="lbfgs",
                                multi_class="multinomial", n_jobs=-1)
    probe.fit(X_scaled, y_train)
    return probe, scaler


def evaluate_probe(probe: LogisticRegression, scaler: StandardScaler,
                   X_test: np.ndarray, y_test: np.ndarray) -> float:
    """Return accuracy on test set."""
    X_scaled = scaler.transform(X_test)
    preds    = probe.predict(X_scaled)
    return accuracy_score(y_test, preds)


def probe_all_layers(
    train_sentences: List[Sentence],
    test_sentences:  List[Sentence],
    train_states:    np.ndarray,
    test_states:     np.ndarray,
    n_layers:        int = 13,          # 12 transformer + 1 embedding
) -> np.ndarray:
    """
    Train and evaluate one probe per layer.

    Returns:
        accuracies: np.ndarray of shape (n_layers,)
    """
    accuracies = np.zeros(n_layers)

    for layer in range(n_layers):
        X_tr, y_tr = extract_xy(train_sentences, train_states, layer)
        X_te, y_te = extract_xy(test_sentences,  test_states,  layer)

        probe, scaler = train_probe(X_tr, y_tr)
        acc = evaluate_probe(probe, scaler, X_te, y_te)
        accuracies[layer] = acc

    return accuracies


def compute_cross_lingual_alignment(
    states_by_lang: Dict[str, np.ndarray],
    layer: int
) -> float:
    """
    Measure cross-lingual alignment at a given layer using CKA
    (Centered Kernel Alignment) between English and other languages.

    CKA score of 1.0 = identical representations, 0.0 = orthogonal.
    """
    def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
        X = X - X.mean(0)
        Y = Y - Y.mean(0)
        n = min(len(X), len(Y))
        X, Y = X[:n], Y[:n]
        XXT = X @ X.T
        YYT = Y @ Y.T
        num = np.linalg.norm(XXT @ YYT, "fro")
        den = np.linalg.norm(XXT, "fro") * np.linalg.norm(YYT, "fro")
        return float(num / (den + 1e-8))

    en_states = states_by_lang.get("en")
    if en_states is None:
        return 0.0

    X_en = en_states[:, layer, :]
    scores = []
    for lang, states in states_by_lang.items():
        if lang == "en":
            continue
        X_lang = states[:, layer, :]
        scores.append(linear_cka(X_en, X_lang))

    return float(np.mean(scores)) if scores else 0.0
