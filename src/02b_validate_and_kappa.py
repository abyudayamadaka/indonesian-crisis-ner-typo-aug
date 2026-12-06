"""Validates fuzzy-match precision and computes inter-annotator Cohen's kappa for Noisy_400."""

import os
import re
from collections import Counter
import pandas as pd

def find_file(candidates):
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"File tidak ditemukan di salah satu path berikut: {candidates}")

# ==========================================
# BAGIAN 1: HITUNG PRECISION FUZZY VALIDATION
# ==========================================
fuzzy_path = find_file([
    "fuzzy_validation_sample_filled (1).csv",
    "fuzzy_validation_sample_filled.csv",
    "output/fuzzy_validation_sample_filled.csv",
])
df_fuzzy = pd.read_csv(fuzzy_path)

print("=== 1. HASIL VALIDASI MANUAL FUZZY MATCHING ===")
for etype in ["EVE", "LOC", "ORG"]:
    sub = df_fuzzy[df_fuzzy["entity_type"] == etype]
    valid = int(sub["is_valid_typo (1/0)"].sum())
    print(f"  {etype}: {valid}/{len(sub)} valid ({valid / len(sub) * 100:.1f}% precision)")

tot_valid = int(df_fuzzy["is_valid_typo (1/0)"].sum())
print(f"  Overall: {tot_valid}/{len(df_fuzzy)} valid ({tot_valid / len(df_fuzzy) * 100:.1f}% precision)\n")

# ==========================================
# BAGIAN 2: GABUNG ANOTATOR 1 & 2 + COHEN'S KAPPA
# ==========================================
merged_candidates = ["noisy_test_400_merged.csv", "output/noisy_test_400_merged.csv"]
merged_found = next((m for m in merged_candidates if os.path.exists(m)), None)

if merged_found:
    print(f"Membaca file gabungan langsung: {merged_found}")
    merged = pd.read_csv(merged_found)
else:
    ann1_path = find_file([
        "noisy_test_400_annotated_gold (1).csv",
        "noisy_test_400_annotated_gold.csv",
        "output/noisy_test_400_annotated_gold.csv",
    ])
    ann2_path = find_file([
        "noisy_test_400_annotator2.csv",
        "output/noisy_test_400_annotator2.csv",
    ])
    df1 = pd.read_csv(ann1_path)
    df2 = pd.read_csv(ann2_path)
    merged = df1[["id_str", "category", "clean_text", "annotator_1_entities"]].copy()
    merged["annotator_2_entities"] = df2["annotator_2_entities"].values

def parse_entities(ann_str):
    res = {"EVE": [], "LOC": [], "ORG": []}
    s = str(ann_str).strip()
    if not s or s.upper() == "NONE" or s.lower() == "nan":
        return res
    for part in s.split("|"):
        part = part.strip()
        for k in ["EVE", "LOC", "ORG"]:
            if part.startswith(f"{k}:"):
                items = [x.strip() for x in part[len(k) + 1:].split(",") if x.strip()]
                res[k].extend(items)
    return res

def tokenize_tweet(text):
    return re.findall(r"#?\w+(?:[-/+]\w+)*|[^\w\s]", str(text))

def align_bio(tokens, ent_dict):
    tags = ["O"] * len(tokens)
    toks_low = [t.lower().lstrip("#") for t in tokens]
    spans = []
    for etype in ["EVE", "LOC", "ORG"]:
        for phrase in ent_dict[etype]:
            p_toks = [t.lower().lstrip("#") for t in tokenize_tweet(phrase)]
            if p_toks:
                spans.append((etype, p_toks))
    spans.sort(key=lambda x: len(x[1]), reverse=True)

    for etype, p_toks in spans:
        plen = len(p_toks)
        for i in range(len(toks_low) - plen + 1):
            if toks_low[i:i + plen] == p_toks and all(tags[j] == "O" for j in range(i, i + plen)):
                tags[i] = f"B-{etype}"
                for j in range(i + 1, i + plen):
                    tags[j] = f"I-{etype}"
    return tags

def cohens_kappa(y1, y2):
    labels = sorted(set(y1) | set(y2))
    n = len(y1)
    po = sum(a == b for a, b in zip(y1, y2)) / n
    c1, c2 = Counter(y1), Counter(y2)
    pe = sum((c1[l] / n) * (c2[l] / n) for l in labels)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    return kappa, po

all_bio1, all_bio2 = [], []
bio_rows = []
disagreements = 0

for idx, row in merged.iterrows():
    toks = tokenize_tweet(row["clean_text"])
    b1 = align_bio(toks, parse_entities(row["annotator_1_entities"]))
    b2 = align_bio(toks, parse_entities(row["annotator_2_entities"]))
    all_bio1.extend(b1)
    all_bio2.extend(b2)
    if b1 != b2:
        disagreements += 1

    # Adjudikasi gabungan untuk test set final
    gold_bio = []
    for t1, t2 in zip(b1, b2):
        if t1 == t2:
            gold_bio.append(t1)
        elif t1 != "O" and t2 == "O":
            gold_bio.append(t1)
        elif t2 != "O" and t1 == "O":
            gold_bio.append(t2)
        else:
            gold_bio.append(t1)

    for tok_i, (tok, tag) in enumerate(zip(toks, gold_bio), start=1):
        bio_rows.append({
            "text_id": f"NOISY-{idx:03d}",
            "id": f"NOISY-{idx:03d}.{tok_i:03d}",
            "token": tok,
            "ner_tag": tag,
        })

kappa_bio, acc_bio = cohens_kappa(all_bio1, all_bio2)
cls1 = [t[2:] if t != "O" else "O" for t in all_bio1]
cls2 = [t[2:] if t != "O" else "O" for t in all_bio2]
kappa_cls, acc_cls = cohens_kappa(cls1, cls2)

print("=== 2. HASIL KESEPAKATAN ANTAR-ANOTATOR (COHEN'S KAPPA) ===")
print(f"  Total tweet digabung       : {len(merged)}")
print(f"  Total token selaras        : {len(all_bio1)}")
print(f"  Kesepakatan BIO (7 kelas)  : {acc_bio * 100:.2f}% | Cohen's kappa = {kappa_bio:.4f}")
print(f"  Kesepakatan Entitas (4 kls): {acc_cls * 100:.2f}% | Cohen's kappa = {kappa_cls:.4f}")
print(f"  Tweet dengan beda span     : {disagreements}/400")

os.makedirs("output", exist_ok=True)
merged.to_csv("output/noisy_test_400_merged.csv", index=False)
pd.DataFrame(bio_rows).to_csv("output/test_noisy_400_bio.csv", index=False)
print("\n[V] Tersimpan: output/noisy_test_400_merged.csv dan output/test_noisy_400_bio.csv")