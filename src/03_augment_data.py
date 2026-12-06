"""Generates augmented training splits and NERQual stress-test datasets."""

import os
import re
import random
import pandas as pd
import numpy as np
from collections import defaultdict

OUT_DIR = "output"
os.makedirs(OUT_DIR, exist_ok=True)

QWERTY = {
    'q':'wsa','w':'qase','e':'wsdr','r':'edft','t':'rfgy','y':'tghu','u':'yhji','i':'ujko','o':'iklp','p':'ol',
    'a':'qwsz','s':'awedxz','d':'serfcx','f':'drtgvc','g':'ftyhbv','h':'gyujnb','j':'huikmn','k':'jiolm','l':'kop',
    'z':'asx','x':'zsdc','c':'xdfv','v':'cfgb','b':'vghn','n':'bhjm','m':'njk'
}
ALPHABET = "abcdefghijklmnopqrstuvwxyz"
VOWELS = set("aeiou")

def apply_op(word, op, rng):
    """Apply a single character-level noise operation to a word."""
    if len(word) < 2 or not word.isalpha():
        return word
    w = word.lower()

    if op == "Deletion":
        if len(w) <= 3:
            return w
        # Prefer dropping a vowel (disemvoweling) or trailing chars like Indonesian colloquialisms
        vowel_idxs = [i for i in range(1, len(w)) if w[i] in VOWELS]
        idx = rng.choice(vowel_idxs) if vowel_idxs and rng.random() < 0.7 else rng.randrange(len(w))
        return w[:idx] + w[idx+1:]

    elif op == "Insertion":
        idx = rng.randrange(len(w) + 1)
        ch = rng.choice(ALPHABET)
        return w[:idx] + ch + w[idx:]

    elif op == "QWERTY_Sub":
        idxs = [i for i, ch in enumerate(w) if ch in QWERTY]
        if not idxs:
            return w
        idx = rng.choice(idxs)
        rep = rng.choice(QWERTY[w[idx]])
        return w[:idx] + rep + w[idx+1:]

    elif op == "Other_Sub":
        idx = rng.randrange(len(w))
        choices = [c for c in ALPHABET if c != w[idx]]
        return w[:idx] + rng.choice(choices) + w[idx+1:]

    elif op == "Transposition":
        if len(w) < 3:
            return w
        idx = rng.randrange(len(w) - 1)
        return w[:idx] + w[idx+1] + w[idx] + w[idx+2:]

    elif op == "Elongation":
        idx = rng.randrange(len(w))
        repeat = rng.randint(2, 3)
        return w[:idx] + (w[idx] * repeat) + w[idx+1:]

    return w

def load_sentences(csv_path):
    df = pd.read_csv(csv_path).dropna(subset=["token"])
    sents = []
    for tid, grp in df.groupby("text_id", sort=False):
        sents.append((tid, grp["token"].astype(str).tolist(), grp["ner_tag"].astype(str).tolist()))
    return sents

def save_sentences(sents, out_path):
    rows = []
    for tid, toks, tags in sents:
        for i, (tok, tag) in enumerate(zip(toks, tags), start=1):
            rows.append({"text_id": tid, "id": f"{tid}.{i:03d}", "token": tok, "ner_tag": tag})
    pd.DataFrame(rows).to_csv(out_path, index=False)

def build_entity_pool(sents):
    pool = defaultdict(list)
    for _, toks, tags in sents:
        cur_type, cur_toks = None, []
        for tok, tag in zip(toks, tags):
            if tag.startswith("B-"):
                if cur_type and cur_toks:
                    pool[cur_type].append(cur_toks)
                cur_type = tag[2:]
                cur_toks = [tok]
            elif tag.startswith("I-") and cur_type == tag[2:]:
                cur_toks.append(tok)
            else:
                if cur_type and cur_toks:
                    pool[cur_type].append(cur_toks)
                cur_type, cur_toks = None, []
        if cur_type and cur_toks:
            pool[cur_type].append(cur_toks)
    return pool

def augment_sentence(tid, toks, tags, mode, probs_by_type, pooled_probs, entity_pool, rng, copy_idx):
    new_toks, new_tags = list(toks), list(tags)

    if mode == "mention_replacement":
        i = 0
        out_t, out_l = [], []
        while i < len(toks):
            if tags[i].startswith("B-"):
                etype = tags[i][2:]
                j = i + 1
                while j < len(toks) and tags[j] == f"I-{etype}":
                    j += 1
                if entity_pool[etype] and rng.random() < 0.7:
                    rep = rng.choice(entity_pool[etype])
                    out_t.extend(rep)
                    out_l.extend([f"B-{etype}"] + [f"I-{etype}"] * (len(rep) - 1))
                else:
                    out_t.extend(toks[i:j])
                    out_l.extend(tags[i:j])
                i = j
            else:
                out_t.append(toks[i])
                out_l.append(tags[i])
                i += 1
        return f"{tid}_aug{copy_idx}", out_t, out_l

    ops = list(pooled_probs.keys())
    for i, (tok, tag) in enumerate(zip(toks, tags)):
        if tag == "O":
            continue
        etype = tag[2:]
        if rng.random() > 0.7:
            continue
        if mode == "uniform_typo":
            op = rng.choice(["Deletion", "Insertion", "QWERTY_Sub", "Other_Sub", "Transposition"])
        elif mode == "pooled_empirical":
            op = rng.choices(ops, weights=[pooled_probs[o] for o in ops], k=1)[0]
        elif mode == "entity_specific":
            p_map = probs_by_type[etype]
            op = rng.choices(ops, weights=[p_map[o] for o in ops], k=1)[0]
        elif mode == "ablation_slips":
            slip_ops = ["QWERTY_Sub", "Other_Sub", "Insertion", "Transposition"]
            p_map = probs_by_type[etype]
            w = [p_map[o] for o in slip_ops]
            op = rng.choices(slip_ops, weights=w, k=1)[0]
        elif mode == "ablation_colloquial":
            col_ops = ["Deletion", "Elongation"]
            p_map = probs_by_type[etype]
            w = [p_map[o] + 1e-6 for o in col_ops]
            op = rng.choices(col_ops, weights=w, k=1)[0]
        else:
            op = "Other_Sub"
        new_toks[i] = apply_op(tok, op, rng)

    return f"{tid}_aug{copy_idx}", new_toks, new_tags

def generate_stress_test(test_sents, level, seed=42):
    """Apply NERQual-style character perturbation at 5%, 10%, or 20% token corruption rate."""
    rng = random.Random(seed)
    ops = ["Deletion", "Insertion", "QWERTY_Sub", "Other_Sub", "Transposition"]
    out = []
    for tid, toks, tags in test_sents:
        ntoks = [apply_op(t, rng.choice(ops), rng) if (t.isalpha() and len(t) >= 4 and rng.random() < level) else t for t in toks]
        out.append((tid, ntoks, tags))
    return out

def main():
    train_sents = load_sentences(os.path.join(OUT_DIR, "train.csv"))
    test_clean = load_sentences(os.path.join(OUT_DIR, "test_clean.csv"))

    df_probs = pd.read_csv(os.path.join(OUT_DIR, "empirical_error_probabilities.csv"), index_col=0)
    df_counts = pd.read_csv(os.path.join(OUT_DIR, "empirical_error_counts.csv"), index_col=0)

    probs_by_type = {col: df_probs[col].to_dict() for col in ["EVE", "LOC", "ORG"]}
    total_counts = df_counts.sum(axis=1)
    pooled_probs = (total_counts / total_counts.sum() * 100).to_dict()
    entity_pool = build_entity_pool(train_sents)

    modes = ["mention_replacement", "uniform_typo", "pooled_empirical", "entity_specific", "ablation_slips", "ablation_colloquial"]
    k_copies = 2  # Generate 2 augmented copies per training sentence (1x clean + 2x augmented = 3x)

    for mode in modes:
        rng = random.Random(42)
        aug_sents = list(train_sents)
        for c_idx in range(1, k_copies + 1):
            for tid, toks, tags in train_sents:
                aug_sents.append(augment_sentence(tid, toks, tags, mode, probs_by_type, pooled_probs, entity_pool, rng, c_idx))
        out_p = os.path.join(OUT_DIR, f"train_{mode}.csv")
        save_sentences(aug_sents, out_p)
        print(f"Saved {out_p} ({len(aug_sents)} sentences)")

    # Generate NERQual stress tests (5%, 10%, 20%)
    for pct in [5, 10, 20]:
        st = generate_stress_test(test_clean, level=pct / 100.0, seed=42 + pct)
        out_st = os.path.join(OUT_DIR, f"test_stress_{pct}.csv")
        save_sentences(st, out_st)
        print(f"Saved {out_st} ({len(st)} sentences)")

if __name__ == "__main__":
    main()
