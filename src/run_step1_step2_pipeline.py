"""Builds initial train/val/test splits and runs baseline unlabelled error mining."""

import os
import re
import zipfile
import pandas as pd
import numpy as np
from collections import Counter, defaultdict
from scipy.stats import chi2_contingency

ZIP_PATH = "Semantic Role Labeling Datasets for Crisis Event.zip"
if not os.path.exists(ZIP_PATH):
    ZIP_PATH = "user_uploaded_files/ttl=63d/user_uploaded/Semantic Role Labeling Datasets for Crisis Event.zip"
OUT_DIR = "output"
os.makedirs(OUT_DIR, exist_ok=True)

QWERTY = {
    'q':'wsa','w':'qase','e':'wsdr','r':'edft','t':'rfgy','y':'tghu','u':'yhji','i':'ujko','o':'iklp','p':'ol',
    'a':'qwsz','s':'awedxz','d':'serfcx','f':'drtgvc','g':'ftyhbv','h':'gyujnb','j':'huikmn','k':'jiolm','l':'kop',
    'z':'asx','x':'zsdc','c':'xdfv','v':'cfgb','b':'vghn','n':'bhjm','m':'njk'
}

STOPWORDS = {
    'yang','untuk','pada','dari','dengan','atau','bisa','akan','sudah','kami','kita','mereka','karena','oleh',
    'saat','dalam','bukan','hari','telah','terus','lagi','jalan','warga','rumah','hujan','pagi','siang','malam',
    'kota','desa','kabupaten','kecamatan','korban','kamar','bakar','dasar','dampak','gambar','ampar','daftar',
    'damai','pakar','janji','bandar','banser','anjir','ganjar','andir','bangi','tajir','panji','banjar','manjor',
    'tidak','ada','ini','itu','dan','ke','di','yang','juga','agar','supaya','kalau','kalo','udah','aja','nih'
}

def step1_prepare_labeled_data(z):
    print("[1/4] Membersihkan dan membagi 4.150 tweet berlabel (80/10/10 stratified)...")
    with z.open("Semantic Role Labeling Datasets for Crisis Event/Semantic-Role-Labeling-Datasets-for-Crisis-Event/3-Labeled Data/all-labeled-data.csv") as f:
        df = pd.read_csv(f)

    # Drop 4 NaN tokens
    df = df.dropna(subset=["token"]).copy()
    df["token"] = df["token"].astype(str).str.strip()

    # Merge PLOC -> LOC, map ARG -> O
    def remap_tag(tag):
        if tag in ("B-PLOC", "B-LOC"): return "B-LOC"
        if tag in ("I-PLOC", "I-LOC"): return "I-LOC"
        if tag in ("B-ARG", "I-ARG"): return "O"
        return tag

    df["ner_tag"] = df["entity"].apply(remap_tag)
    df["prefix"] = df["text_id"].str.split("-").str[0]

    # Stratified split at tweet (text_id) level
    tweet_meta = df[["text_id", "prefix"]].drop_duplicates().sample(frac=1.0, random_state=42)
    train_ids, val_ids, test_ids = [], [], []
    for _, grp in tweet_meta.groupby("prefix"):
        ids = grp["text_id"].tolist()
        n = len(ids)
        n_train = int(round(0.80 * n))
        n_val = int(round(0.10 * n))
        train_ids.extend(ids[:n_train])
        val_ids.extend(ids[n_train:n_train+n_val])
        test_ids.extend(ids[n_train+n_val:])

    train_df = df[df["text_id"].isin(train_ids)][["text_id", "id", "token", "ner_tag"]]
    val_df = df[df["text_id"].isin(val_ids)][["text_id", "id", "token", "ner_tag"]]
    test_df = df[df["text_id"].isin(test_ids)][["text_id", "id", "token", "ner_tag"]]

    train_df.to_csv(os.path.join(OUT_DIR, "train.csv"), index=False)
    val_df.to_csv(os.path.join(OUT_DIR, "val.csv"), index=False)
    test_df.to_csv(os.path.join(OUT_DIR, "test_clean.csv"), index=False)

    print(f"    -> Train: {train_df['text_id'].nunique()} tweets ({len(train_df)} tokens)")
    print(f"    -> Val  : {val_df['text_id'].nunique()} tweets ({len(val_df)} tokens)")
    print(f"    -> Test : {test_df['text_id'].nunique()} tweets ({len(test_df)} tokens)")
    return train_df

def clean_raw_tweet(text):
    text = re.sub(r"http\S+|www\S+", "", str(text))
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"^RT\s+:\s*", "", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()

def step2_prepare_raw_and_sample(z):
    print("[2/4] Deduplikasi 269.652 raw tweets & ambil sampel 400 tweet untuk anotasi manual...")
    raw_frames = []
    for fn, cat in [("accident.csv", "accident"), ("earthquake.csv", "earthquake"), ("flood.csv", "flood"), ("fire.csv", "fire")]:
        with z.open(f"Semantic Role Labeling Datasets for Crisis Event/Semantic-Role-Labeling-Datasets-for-Crisis-Event/1-Raw Data/{fn}") as f:
            r = pd.read_csv(f)[["id_str", "full_text"]].dropna(subset=["full_text"])
            r["category"] = cat
            raw_frames.append(r)

    raw_df = pd.concat(raw_frames, ignore_index=True)
    raw_df["clean_text"] = raw_df["full_text"].apply(clean_raw_tweet)
    raw_df = raw_df[raw_df["clean_text"].str.len() >= 15].drop_duplicates(subset=["clean_text"]).reset_index(drop=True)
    print(f"    -> Total raw unik setelah deduplikasi & bersihkan URL/@mention: {len(raw_df)} tweets")

    # Sample 400 tweets (100 per disaster category) for 2-annotator manual labeling
    noisy_sample = raw_df.groupby("category", group_keys=False).apply(lambda x: x.sample(100, random_state=42)).reset_index(drop=True)
    noisy_sample["annotator_1_entities"] = ""
    noisy_sample["annotator_2_entities"] = ""
    noisy_sample[["id_str", "category", "clean_text", "annotator_1_entities", "annotator_2_entities"]].to_csv(
        os.path.join(OUT_DIR, "noisy_test_400_for_annotation.csv"), index=False
    )

    # Exclude the 400 test tweets from the unlabelled pool used for noise mining
    mining_df = raw_df[~raw_df["id_str"].isin(noisy_sample["id_str"])].reset_index(drop=True)
    print(f"    -> Pool raw tweets untuk mining typo (disjoint dari 400 test): {len(mining_df)} tweets")
    return mining_df

def classify_typo(w, c):
    if w == c:
        return None
    # Elongation
    if re.sub(r'(.)\1+', r'\1', w) == re.sub(r'(.)\1+', r'\1', c) and len(w) > len(c):
        return 'Elongation'

    # Length-dependent threshold: short tokens (<=4) max 1 edit, longer (>=5) max 2 edits
    if len(w) == len(c):
        diffs = [i for i in range(len(w)) if w[i] != c[i]]
        if len(diffs) == 1:
            idx = diffs[0]
            return 'QWERTY_Sub' if c[idx] in QWERTY and w[idx] in QWERTY[c[idx]] else 'Other_Sub'
        if len(diffs) == 2 and abs(diffs[0] - diffs[1]) == 1 and w[diffs[0]] == c[diffs[1]] and w[diffs[1]] == c[diffs[0]]:
            if len(c) >= 5:
                return 'Transposition'
    elif len(w) == len(c) - 1:
        for i in range(len(c)):
            if c[:i] + c[i+1:] == w:
                return 'Deletion'
    elif len(w) == len(c) + 1:
        for i in range(len(w)):
            if w[:i] + w[i+1:] == c:
                return 'Insertion'
    elif len(c) >= 6 and len(w) == len(c) - 2:
        # 2-char deletion / colloquial shortening only for longer words
        it = iter(c)
        if all(ch in it for ch in w):
            return 'Deletion'
    return None

def step3_mine_empirical_noise(train_df, mining_df):
    print("[3/4] Membangun canonical gazetteer dari Train split & mengukur distribusi error...")
    ent_counts = defaultdict(Counter)
    for _, row in train_df.iterrows():
        tag = str(row["ner_tag"])
        tok = str(row["token"]).lower().strip()
        if tag.startswith(("B-", "I-")) and len(tok) >= 3 and tok.isalpha() and tok not in STOPWORDS:
            ent_counts[tag[2:]][tok] += 1

    canon = {k: {w for w, c in v.items() if c >= 3} for k, v in ent_counts.items()}
    all_canon = set().union(*canon.values())
    print(f"    -> Gazetteer Train: EVE={len(canon['EVE'])}, LOC={len(canon['LOC'])}, ORG={len(canon['ORG'])}")

    # Index canonical words by length for fast lookup
    canon_by_len = {k: defaultdict(list) for k in canon}
    for k, words in canon.items():
        for w in words:
            canon_by_len[k][len(w)].append(w)

    counts = defaultdict(Counter)
    matched_examples = defaultdict(list)

    # Process all unique tokens across the mining corpus with frequency weighting
    token_freq = Counter()
    for text in mining_df["clean_text"]:
        for tok in re.findall(r"\b[a-zA-Z]{3,20}\b", text.lower()):
            if tok not in all_canon and tok not in STOPWORDS:
                token_freq[tok] += 1

    print(f"    -> Memindai {len(token_freq)} kata unik di seluruh {len(mining_df)} raw tweets...")
    for tok, freq in token_freq.items():
        if freq < 2:
            continue
        tlen = len(tok)
        for etype, by_len in canon_by_len.items():
            for clen in range(max(3, tlen - 2), tlen + 3):
                for c in by_len[clen]:
                    err = classify_typo(tok, c)
                    if err:
                        counts[etype][err] += freq
                        if len(matched_examples[etype]) < 300:
                            matched_examples[etype].append({"entity_type": etype, "noisy_word": tok, "canonical": c, "error_type": err, "freq": freq, "is_valid_typo (1/0)": ""})

    df_counts = pd.DataFrame(counts).fillna(0).astype(int)
    df_pct = (df_counts / df_counts.sum() * 100).round(2)

    df_counts.to_csv(os.path.join(OUT_DIR, "empirical_error_counts.csv"))
    df_pct.to_csv(os.path.join(OUT_DIR, "empirical_error_probabilities.csv"))

    chi2, p, dof, _ = chi2_contingency(df_counts.T)
    print("\n=== HASIL DISTRIBUSI ERROR EMPIRIS (FULL DEDUPLICATED CORPUS) ===")
    print(df_counts)
    print("\n=== PERSENTASE (%) ===")
    print(df_pct)
    print(f"\nChi-square = {chi2:.2f}, df = {dof}, p-value = {p:.3e}")

    # Export 100 random matched examples per entity class for manual precision validation
    val_samples = []
    for etype in ["EVE", "LOC", "ORG"]:
        ex_df = pd.DataFrame(matched_examples[etype])
        if len(ex_df) > 0:
            val_samples.append(ex_df.sample(min(100, len(ex_df)), random_state=42))
    pd.concat(val_samples, ignore_index=True).to_csv(os.path.join(OUT_DIR, "fuzzy_validation_sample.csv"), index=False)
    print("[4/4] Selesai! Semua output tersimpan di folder output.")

if __name__ == "__main__":
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        train_df = step1_prepare_labeled_data(z)
        mining_df = step2_prepare_raw_and_sample(z)
        step3_mine_empirical_noise(train_df, mining_df)
