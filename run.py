"""
Main entry point.

Usage:
    python run.py                   # built-in dataset, all 5 languages
    python run.py --lang en hi de   # specific languages
    python run.py --out_dir results
"""

import argparse
import os
import numpy as np
from collections import defaultdict
from model import load_model, get_hidden_states
from dataset import load_builtin, get_splits, group_by_language, LANGUAGES
from probe import probe_all_layers, compute_cross_lingual_alignment
from visualize import plot_accuracy_by_layer, plot_alignment_by_layer, print_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang",    nargs="+", default=LANGUAGES)
    parser.add_argument("--out_dir", default="results")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Load model
    model, tokenizer, device = load_model()
    n_layers = model.config.num_hidden_layers + 1  # +1 for embedding layer

    # Load and split data
    all_sentences = load_builtin()
    all_sentences = [s for s in all_sentences if s.language in args.lang]
    train_sents, test_sents = get_splits(all_sentences, test_ratio=0.3)

    print(f"\nTrain: {len(train_sents)} sentences | Test: {len(test_sents)} sentences")

    # Extract hidden states
    print("\nExtracting hidden states...")
    train_texts  = [s.text for s in train_sents]
    test_texts   = [s.text for s in test_sents]
    train_states = get_hidden_states(model, tokenizer, train_texts, device)
    test_states  = get_hidden_states(model, tokenizer, test_texts,  device)

    # ── Per-language probe accuracy ──────────────────────────────────────
    print("\nTraining probes per language...")
    lang_groups_train = group_by_language(train_sents)
    lang_groups_test  = group_by_language(test_sents)

    # Map sentence index → hidden states
    train_idx_map = {id(s): i for i, s in enumerate(train_sents)}
    test_idx_map  = {id(s): i for i, s in enumerate(test_sents)}

    acc_by_lang = {}

    for lang in args.lang:
        tr = lang_groups_train.get(lang, [])
        te = lang_groups_test.get(lang, [])
        if not tr or not te:
            print(f"  {lang}: insufficient data, skipping")
            continue

        tr_idx = [train_idx_map[id(s)] for s in tr]
        te_idx = [test_idx_map[id(s)]  for s in te]

        accs = probe_all_layers(
            tr, te,
            train_states[tr_idx],
            test_states[te_idx],
            n_layers=n_layers
        )
        acc_by_lang[lang] = accs
        print(f"  {lang.upper()}: peak acc {accs.max():.3f} at layer {accs.argmax()}")

    # ── Cross-lingual alignment (CKA) ────────────────────────────────────
    print("\nComputing cross-lingual alignment...")
    # Use all test states grouped by language
    states_by_lang = {}
    for lang in args.lang:
        te = lang_groups_test.get(lang, [])
        if not te:
            continue
        te_idx = [test_idx_map[id(s)] for s in te]
        states_by_lang[lang] = test_states[te_idx]

    alignment = np.array([
        compute_cross_lingual_alignment(states_by_lang, layer)
        for layer in range(n_layers)
    ])

    # ── Results ──────────────────────────────────────────────────────────
    print_summary(acc_by_lang, alignment)

    plot_accuracy_by_layer(
        acc_by_lang,
        title="POS Probe Accuracy per Layer (mBERT)",
        save_path=f"{args.out_dir}/probe_accuracy.png"
    )
    plot_alignment_by_layer(
        alignment,
        title="Cross-lingual Alignment (CKA) per Layer",
        save_path=f"{args.out_dir}/alignment.png"
    )
    print(f"\nPlots saved to ./{args.out_dir}/")


if __name__ == "__main__":
    main()
