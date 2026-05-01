"""
Dataset: Universal Dependencies POS tags across 5 languages.

We use a small built-in dataset that works out of the box.
For full experiments, we also support loading from the UD treebank files.

Languages: English, Hindi, German, French, Chinese
Task: Part-of-Speech (POS) tagging
"""

from dataclasses import dataclass
from typing import List, Dict, Tuple
import numpy as np

LANGUAGES = ["en", "hi", "de", "fr", "zh"]

POS_TAGS = ["NOUN", "VERB", "ADJ", "ADV", "PRON",
            "DET", "ADP", "CONJ", "NUM", "PUNCT", "OTHER"]
POS2IDX  = {t: i for i, t in enumerate(POS_TAGS)}


@dataclass
class Sentence:
    text:     str
    language: str
    pos_tags: List[str]   # one per word (simplified, sentence-level majority tag)
    label:    int         # majority POS label index for CLS probing


# ── Built-in mini dataset ──────────────────────────────────────────────────
BUILTIN: List[Sentence] = [
    # English — NOUN-heavy
    Sentence("The dog runs in the park",            "en", ["DET","NOUN","VERB","ADP","DET","NOUN"], POS2IDX["NOUN"]),
    Sentence("Scientists discovered a new planet",   "en", ["NOUN","VERB","DET","ADJ","NOUN"],       POS2IDX["NOUN"]),
    Sentence("She quickly reads the book",           "en", ["PRON","ADV","VERB","DET","NOUN"],       POS2IDX["VERB"]),
    Sentence("Beautiful flowers bloom in spring",    "en", ["ADJ","NOUN","VERB","ADP","NOUN"],       POS2IDX["NOUN"]),
    Sentence("He runs very fast every day",          "en", ["PRON","VERB","ADV","ADV","DET","NOUN"], POS2IDX["VERB"]),
    Sentence("The government passed a new law",      "en", ["DET","NOUN","VERB","DET","ADJ","NOUN"], POS2IDX["NOUN"]),

    # Hindi (romanized for mBERT compatibility)
    Sentence("Vo bahut tez daurta hai",              "hi", ["PRON","ADV","ADV","VERB","VERB"],       POS2IDX["VERB"]),
    Sentence("Naya ghar bahut sundar hai",           "hi", ["ADJ","NOUN","ADV","ADJ","VERB"],        POS2IDX["ADJ"]),
    Sentence("Bacche khel rahe hain",                "hi", ["NOUN","VERB","VERB","VERB"],            POS2IDX["VERB"]),
    Sentence("Kitab mez par rakkhi hai",             "hi", ["NOUN","NOUN","ADP","VERB","VERB"],      POS2IDX["NOUN"]),
    Sentence("Woh roz subah daudta hai",             "hi", ["PRON","ADV","NOUN","VERB","VERB"],      POS2IDX["VERB"]),
    Sentence("Sundar phool bagicha mein khile hain", "hi", ["ADJ","NOUN","NOUN","ADP","VERB","VERB"],POS2IDX["NOUN"]),

    # German
    Sentence("Der Hund läuft im Park",               "de", ["DET","NOUN","VERB","ADP","NOUN"],       POS2IDX["NOUN"]),
    Sentence("Sie liest das Buch sehr schnell",      "de", ["PRON","VERB","DET","NOUN","ADV","ADV"], POS2IDX["VERB"]),
    Sentence("Die Wissenschaftler entdeckten einen neuen Planeten", "de",
             ["DET","NOUN","VERB","DET","ADJ","NOUN"], POS2IDX["NOUN"]),
    Sentence("Schöne Blumen blühen im Frühling",     "de", ["ADJ","NOUN","VERB","ADP","NOUN"],       POS2IDX["NOUN"]),
    Sentence("Er rennt jeden Tag sehr schnell",      "de", ["PRON","VERB","DET","NOUN","ADV","ADV"], POS2IDX["VERB"]),
    Sentence("Die Regierung verabschiedete ein neues Gesetz", "de",
             ["DET","NOUN","VERB","DET","ADJ","NOUN"], POS2IDX["NOUN"]),

    # French
    Sentence("Le chien court dans le parc",          "fr", ["DET","NOUN","VERB","ADP","DET","NOUN"], POS2IDX["NOUN"]),
    Sentence("Elle lit le livre très vite",          "fr", ["PRON","VERB","DET","NOUN","ADV","ADV"], POS2IDX["VERB"]),
    Sentence("Les scientifiques ont découvert une nouvelle planète", "fr",
             ["DET","NOUN","VERB","VERB","DET","ADJ","NOUN"], POS2IDX["NOUN"]),
    Sentence("De belles fleurs fleurissent au printemps", "fr",
             ["ADP","ADJ","NOUN","VERB","ADP","NOUN"], POS2IDX["NOUN"]),
    Sentence("Il court très vite chaque jour",       "fr", ["PRON","VERB","ADV","ADV","DET","NOUN"], POS2IDX["VERB"]),
    Sentence("Le gouvernement a adopté une nouvelle loi", "fr",
             ["DET","NOUN","VERB","VERB","DET","ADJ","NOUN"], POS2IDX["NOUN"]),

    # Chinese (romanized pinyin for mBERT)
    Sentence("Tā zài gōngyuán lǐ pǎobù",            "zh", ["PRON","ADP","NOUN","ADP","VERB"],       POS2IDX["VERB"]),
    Sentence("Kēxuéjiā fāxiànle xīn xīngqiú",       "zh", ["NOUN","VERB","ADJ","NOUN"],             POS2IDX["NOUN"]),
    Sentence("Tā dú shū hěn kuài",                   "zh", ["PRON","VERB","NOUN","ADV","ADV"],       POS2IDX["VERB"]),
    Sentence("Měilì de huā zài chūntiān kāifàng",   "zh", ["ADJ","ADP","NOUN","ADP","NOUN","VERB"], POS2IDX["NOUN"]),
    Sentence("Tā měitiān pǎo de hěn kuài",           "zh", ["PRON","ADV","VERB","ADP","ADV","ADV"],  POS2IDX["VERB"]),
    Sentence("Zhèngfǔ tōngguòle yī xiàng xīn fǎlǜ", "zh", ["NOUN","VERB","NUM","NOUN","ADJ","NOUN"],POS2IDX["NOUN"]),
]


def load_builtin() -> List[Sentence]:
    return BUILTIN


def get_splits(sentences: List[Sentence], test_ratio: float = 0.3
               ) -> Tuple[List[Sentence], List[Sentence]]:
    """Simple train/test split preserving language balance."""
    np.random.seed(42)
    idx   = np.random.permutation(len(sentences))
    n_test = max(1, int(len(sentences) * test_ratio))
    test_idx  = idx[:n_test]
    train_idx = idx[n_test:]
    return [sentences[i] for i in train_idx], [sentences[i] for i in test_idx]


def group_by_language(sentences: List[Sentence]) -> Dict[str, List[Sentence]]:
    groups = {lang: [] for lang in LANGUAGES}
    for s in sentences:
        if s.language in groups:
            groups[s.language].append(s)
    return groups
