"""Runs Indonesian crisis NER training, event-held-out transfer, and GLiNER baseline."""

import os
import re
import random
import zipfile
import argparse
from collections import Counter
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForTokenClassification, get_linear_schedule_with_warmup
from seqeval.metrics import classification_report

# ==============================================================================
# KONFIGURASI
# ==============================================================================
ZIP_PATH = "Semantic Role Labeling Datasets for Crisis Event.zip"
PROB_PATH = "output_filtered_v3/filtered_error_probabilities.csv"
NOISY_MERGED_CANDIDATES = [
    "noisy_test_400_merged (1).csv",
    "noisy_test_400_merged.csv",
    "output/noisy_test_400_merged.csv",
]
OUT_DIR = "output_gpu_v3"
os.makedirs(OUT_DIR, exist_ok=True)

SEEDS = [42, 123, 456]
MODEL_NAME = "indobenchmark/indobert-base-p1"
EPOCHS = 5
BATCH_SIZE = 16
LR = 3e-5
MAX_LEN = 128
CORRUPTION_RATE = 0.70
COPIES = 2

LABELS = ["O", "B-EVE", "I-EVE", "B-LOC", "I-LOC", "B-ORG", "I-ORG"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}

QWERTY = {
    'q':'wsa','w':'qase','e':'wsdr','r':'edft','t':'rfgy','y':'tghu','u':'yhji','i':'ujko','o':'iklp','p':'ol',
    'a':'qwsz','s':'awedxz','d':'serfcx','f':'drtgvc','g':'ftyhbv','h':'gyujnb','j':'huikmn','k':'jiolm','l':'kop',
    'z':'asx','x':'zsdc','c':'xdfv','v':'cfgb','b':'vghn','n':'bhjm','m':'njk'
}
ALPHABET = "abcdefghijklmnopqrstuvwxyz"
VOWELS = set("aeiou")

MALAY_MARKERS = {
    "kerana","berlaku","mangsa","bomba","polis","kemalangan","banjir kilat","tanah runtuh",
    "tersebut","sebuah","berkata","siasatan","mahkamah","lebuhraya","stesen","kereta api",
    "negeri","hospital","jabatan","menteri","perdana","penduduk","punca","cedera parah","balai bomba"
}

# ==============================================================================
# 1. DATA PREPARATION & CLEAN NOISY_400
# ==============================================================================
def prepare_splits():
    print("[1/6] Menyiapkan train/val/test_clean dari zip dataset...")
    with zipfile.ZipFile(ZIP_PATH) as z:
        with z.open("Semantic Role Labeling Datasets for Crisis Event/Semantic-Role-Labeling-Datasets-for-Crisis-Event/3-Labeled Data/all-labeled-data.csv") as f:
            df = pd.read_csv(f).dropna(subset=["token"]).copy()
    df["token"] = df["token"].astype(str).str.strip()

    def remap_tag(tag):
        if tag in ("B-PLOC", "B-LOC"): return "B-LOC"
        if tag in ("I-PLOC", "I-LOC"): return "I-LOC"
        if tag in ("B-ARG", "I-ARG"): return "O"
        return tag

    df["ner_tag"] = df["entity"].apply(remap_tag)
    df["prefix"] = df["text_id"].str.split("-").str[0]

    tweet_meta = df[["text_id", "prefix"]].drop_duplicates().sample(frac=1.0, random_state=42)
    train_ids, val_ids, test_ids = [], [], []
    for _, grp in tweet_meta.groupby("prefix"):
        ids = grp["text_id"].tolist()
        n = len(ids)
        n_tr, n_va = int(round(0.80 * n)), int(round(0.10 * n))
        train_ids.extend(ids[:n_tr])
        val_ids.extend(ids[n_tr:n_tr + n_va])
        test_ids.extend(ids[n_tr + n_va:])

    train_df = df[df["text_id"].isin(train_ids)][["text_id", "id", "token", "ner_tag", "prefix"]]
    val_df = df[df["text_id"].isin(val_ids)][["text_id", "id", "token", "ner_tag", "prefix"]]
    test_df = df[df["text_id"].isin(test_ids)][["text_id", "id", "token", "ner_tag", "prefix"]]

    train_df.to_csv(os.path.join(OUT_DIR, "train.csv"), index=False)
    val_df.to_csv(os.path.join(OUT_DIR, "val.csv"), index=False)
    test_df.to_csv(os.path.join(OUT_DIR, "test_clean.csv"), index=False)
    return df, train_df, val_df, test_df

def tokenize_tweet(text):
    return re.findall(r"#?\w+(?:[-/+]\w+)*|[^\w\s]", str(text))

def parse_entities(ann_str):
    res = {"EVE": [], "LOC": [], "ORG": []}
    s = str(ann_str).strip()
    if not s or s.upper() == "NONE" or s.lower() == "nan":
        return res
    for part in s.split("|"):
        part = part.strip()
        for k in ["EVE", "LOC", "ORG"]:
            if part.startswith(f"{k}:"):
                res[k].extend([x.strip() for x in part[len(k) + 1:].split(",") if x.strip()])
    return res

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

def norm_text(s):
    s = re.sub(r"http\S+|www\S+|@\w+", "", str(s)).lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s)).strip()

def prepare_noisy_400(full_labeled_df):
    print("[2/6] Mengonversi Noisy_400 ke BIO + menyaring overlap & tweet Melayu...")
    merged_path = next((p for p in NOISY_MERGED_CANDIDATES if os.path.exists(p)), None)
    if not merged_path:
        raise FileNotFoundError(f"File noisy_test_400_merged tidak ditemukan di: {NOISY_MERGED_CANDIDATES}")
    merged = pd.read_csv(merged_path)

    labeled_sents = set(full_labeled_df.groupby("text_id")["token"].apply(lambda s: norm_text(" ".join(s.astype(str)))))
    bio_all, bio_clean = [], []
    removed_overlap, removed_malay = 0, 0

    for idx, row in merged.iterrows():
        toks = tokenize_tweet(row["clean_text"])
        b1 = align_bio(toks, parse_entities(row["annotator_1_entities"]))
        b2 = align_bio(toks, parse_entities(row["annotator_2_entities"]))
        gold_bio = [t1 if (t1 == t2 or (t1 != "O" and t2 == "O")) else (t2 if (t2 != "O" and t1 == "O") else t1) for t1, t2 in zip(b1, b2)]

        nt = norm_text(row["clean_text"])
        is_overlap = nt in labeled_sents
        low = f" {str(row['clean_text']).lower()} "
        is_malay = sum(1 for m in MALAY_MARKERS if f" {m} " in low) >= 2
        if is_overlap: removed_overlap += 1
        if is_malay: removed_malay += 1

        tid = f"NOISY-{idx:03d}"
        for tok_i, (tok, tag) in enumerate(zip(toks, gold_bio), start=1):
            rec = {"text_id": tid, "id": f"{tid}.{tok_i:03d}", "token": tok, "ner_tag": tag}
            bio_all.append(rec)
            if not is_overlap and not is_malay:
                bio_clean.append(rec)

    df_all = pd.DataFrame(bio_all)
    df_clean = pd.DataFrame(bio_clean)
    df_all.to_csv(os.path.join(OUT_DIR, "test_noisy_400_bio.csv"), index=False)
    df_clean.to_csv(os.path.join(OUT_DIR, "test_noisy_clean_bio.csv"), index=False)
    print(f"    -> Noisy_400 full: {df_all['text_id'].nunique()} tweets | Clean (tanpa {removed_overlap} overlap & {removed_malay} Melayu): {df_clean['text_id'].nunique()} tweets")
    return df_all, df_clean

# ==============================================================================
# 2. AUGMENTASI ENTITY-SPECIFIC DENGAN P(o | c) TERFILTER
# ==============================================================================
def apply_op(word, op, rng):
    if len(word) < 3 or not word.isalpha():
        return word
    w = word.lower()
    if op == "Deletion":
        if len(w) <= 3: return w
        vowels = [i for i in range(1, len(w)) if w[i] in VOWELS]
        idx = rng.choice(vowels) if vowels and rng.random() < 0.7 else rng.randrange(len(w))
        return w[:idx] + w[idx+1:]
    elif op == "Insertion":
        idx = rng.randrange(len(w) + 1)
        return w[:idx] + rng.choice(ALPHABET) + w[idx:]
    elif op == "QWERTY_Sub":
        idxs = [i for i, ch in enumerate(w) if ch in QWERTY]
        if not idxs: return w
        idx = rng.choice(idxs)
        return w[:idx] + rng.choice(QWERTY[w[idx]]) + w[idx+1:]
    elif op == "Other_Sub":
        idx = rng.randrange(len(w))
        return w[:idx] + rng.choice([c for c in ALPHABET if c != w[idx]]) + w[idx+1:]
    elif op == "Transposition":
        if len(w) < 3: return w
        idx = rng.randrange(len(w) - 1)
        return w[:idx] + w[idx+1] + w[idx] + w[idx+2:]
    elif op == "Elongation":
        idx = rng.randrange(len(w))
        return w[:idx] + w[idx] * rng.choice([2, 3]) + w[idx+1:]
    return w

def build_augmented_train(train_df, suffix="v3"):
    print(f"[3/6] Membuat data augmentasi Entity-Specific menggunakan '{PROB_PATH}'...")
    prob_df = pd.read_csv(PROB_PATH, index_col=0)
    ops = list(prob_df.index)
    prob_map = {col: prob_df[col].values / prob_df[col].sum() for col in prob_df.columns}

    rng = random.Random(42)
    np_rng = np.random.default_rng(42)
    aug_rows = [train_df[["text_id", "id", "token", "ner_tag"]]]

    for copy_i in range(1, COPIES + 1):
        new_recs = []
        for tid, grp in train_df.groupby("text_id", sort=False):
            for _, r in grp.iterrows():
                tok, tag = str(r["token"]), str(r["ner_tag"])
                if tag != "O" and rng.random() < CORRUPTION_RATE:
                    etype = tag[2:]
                    if etype in prob_map:
                        op = np_rng.choice(ops, p=prob_map[etype])
                        tok = apply_op(tok, op, rng)
                new_recs.append({"text_id": f"{tid}_aug{copy_i}_{suffix}", "id": r["id"], "token": tok, "ner_tag": tag})
        aug_rows.append(pd.DataFrame(new_recs))

    out_df = pd.concat(aug_rows, ignore_index=True)
    out_path = os.path.join(OUT_DIR, f"train_entity_specific_{suffix}.csv")
    out_df.to_csv(out_path, index=False)
    print(f"    -> Tersimpan {out_path}: {out_df['text_id'].nunique()} kalimat.")
    return out_df

# ==============================================================================
# 3. TRAINING & EVALUASI INDOBERT (PER-ENTITY + ANALISIS ERROR + CHECKPOINT)
# ==============================================================================
def df_to_sents(df):
    return [(g["token"].astype(str).tolist(), g["ner_tag"].astype(str).tolist(), tid) for tid, g in df.groupby("text_id", sort=False)]

class NERDataset(Dataset):
    def __init__(self, sents, tokenizer):
        self.encodings = []
        for toks, tags, _ in sents:
            enc = tokenizer(toks, is_split_into_words=True, truncation=True, max_length=MAX_LEN, padding="max_length")
            word_ids = enc.word_ids()
            label_ids, prev = [], None
            for wid in word_ids:
                if wid is None: label_ids.append(-100)
                elif wid != prev: label_ids.append(LABEL2ID[tags[wid]])
                else: label_ids.append(-100)
                prev = wid
            enc["labels"] = label_ids
            self.encodings.append({k: torch.tensor(v) for k, v in enc.items()})

    def __len__(self): return len(self.encodings)
    def __getitem__(self, i): return self.encodings[i]

def eval_model(model, sents, tokenizer, device):
    model.eval()
    loader = DataLoader(NERDataset(sents, tokenizer), batch_size=32, shuffle=False)
    y_true, y_pred = [], []
    with torch.no_grad():
        for batch in loader:
            logits = model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device)).logits
            preds = logits.argmax(-1).cpu().numpy()
            labs = batch["labels"].numpy()
            for p_seq, l_seq in zip(preds, labs):
                t_seq, pr_seq = [], []
                for p, l in zip(p_seq, l_seq):
                    if l != -100:
                        t_seq.append(ID2LABEL[l])
                        pr_seq.append(ID2LABEL[p])
                y_true.append(t_seq); y_pred.append(pr_seq)

    rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    return {
        "macro_f1": rep["macro avg"]["f1-score"] * 100,
        "EVE_f1": rep.get("EVE", {}).get("f1-score", 0.0) * 100,
        "LOC_f1": rep.get("LOC", {}).get("f1-score", 0.0) * 100,
        "ORG_f1": rep.get("ORG", {}).get("f1-score", 0.0) * 100,
    }, y_true, y_pred

def append_checkpoint(csv_path, row):
    df_new = pd.DataFrame([row])
    if os.path.exists(csv_path):
        df_all = pd.concat([pd.read_csv(csv_path), df_new], ignore_index=True)
    else:
        df_all = df_new
    df_all.to_csv(csv_path, index=False)

def train_and_eval(train_df, val_df, test_sets, cond_name, out_csv, done_keys):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tr_sents = df_to_sents(train_df)
    va_sents = df_to_sents(val_df)
    results, last_preds = [], {}

    for seed in SEEDS:
        if (cond_name, seed) in done_keys:
            print(f"    -> [SKIP] {cond_name} | seed={seed} sudah ada di {out_csv}.")
            continue
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        model = AutoModelForTokenClassification.from_pretrained(MODEL_NAME, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID).to(device)
        tr_loader = DataLoader(NERDataset(tr_sents, tokenizer), batch_size=BATCH_SIZE, shuffle=True)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * len(tr_loader) * EPOCHS), len(tr_loader) * EPOCHS)

        best_val, best_state = -1.0, None
        for _ in range(EPOCHS):
            model.train()
            for batch in tr_loader:
                opt.zero_grad()
                out = model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device), labels=batch["labels"].to(device))
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step()
            val_metrics, _, _ = eval_model(model, va_sents, tokenizer, device)
            if val_metrics["macro_f1"] > best_val:
                best_val = val_metrics["macro_f1"]
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        row = {"condition": cond_name, "seed": seed, "val_macro_f1": round(best_val, 2)}
        for tname, tsents in test_sets.items():
            m, yt, yp = eval_model(model, tsents, tokenizer, device)
            for k, v in m.items():
                row[f"{tname}_{k}"] = round(v, 2)
            if seed == SEEDS[0]:
                last_preds[tname] = (yt, yp)
        results.append(row)
        append_checkpoint(out_csv, row)
        print(f"    -> [SAVED] {cond_name} | seed={seed} | {list(row.items())[3][0]}={list(row.items())[3][1]:.2f}")

    return pd.DataFrame(results), last_preds

def export_error_analysis(sents, yt_noaug, yp_noaug, yt_es, yp_es):
    rows = []
    err_stats = {"NoAug": Counter(), "EntitySpecific_v3": Counter()}
    for (toks, _, tid), yt, yp0, yp1 in zip(sents, yt_noaug, yp_noaug, yp_es):
        for name, yp in [("NoAug", yp0), ("EntitySpecific_v3", yp1)]:
            for g, p in zip(yt, yp):
                if g != p:
                    if g != "O" and p == "O": err_stats[name]["Missed_Entity"] += 1
                    elif g == "O" and p != "O": err_stats[name]["False_Positive"] += 1
                    elif g[2:] != p[2:]: err_stats[name]["Wrong_Type"] += 1
                    else: err_stats[name]["Boundary_Error"] += 1
        if yt != yp0 or yt != yp1:
            rows.append({
                "text_id": tid,
                "tweet": " ".join(toks),
                "gold_tags": " ".join(f"{t}/{g}" for t, g in zip(toks, yt) if g != "O"),
                "pred_noaug": " ".join(f"{t}/{p}" for t, p in zip(toks, yp0) if p != "O"),
                "pred_entity_specific_v3": " ".join(f"{t}/{p}" for t, p in zip(toks, yp1) if p != "O"),
            })
    pd.DataFrame(err_stats).to_csv(os.path.join(OUT_DIR, "error_breakdown_counts.csv"))
    pd.DataFrame(rows[:25]).to_csv(os.path.join(OUT_DIR, "qualitative_error_examples.csv"), index=False)

def run_gliner_baseline(test_sets):
    gliner_csv = os.path.join(OUT_DIR, "baseline_gliner_results.csv")
    print("[6/6] Menjalankan baseline 2023+: GLiNER zero-shot...")
    try:
        from gliner import GLiNER
    except ImportError:
        print("    -> GLiNER belum terpasang. Jalankan `!pip install -q gliner` untuk mengaktifkan baseline 2023+ ini.")
        return None

    model = GLiNER.from_pretrained("urchade/gliner_multi-v2.1")
    label_map = {"kejadian bencana atau kecelakaan": "EVE", "lokasi atau tempat": "LOC", "organisasi atau instansi": "ORG"}
    gliner_labels = list(label_map.keys())
    rows = []

    for tname, sents in test_sets.items():
        yt_all, yp_all = [], []
        for toks, tags, _ in sents:
            text = " ".join(toks)
            preds = model.predict_entities(text, gliner_labels, threshold=0.4)
            pred_bio = ["O"] * len(toks)
            char_to_tok = {}
            pos = 0
            for i, tok in enumerate(toks):
                start = text.find(tok, pos)
                if start != -1:
                    for c in range(start, start + len(tok)):
                        char_to_tok[c] = i
                    pos = start + len(tok)
            for pr in preds:
                etype = label_map.get(pr["label"])
                t_idxs = sorted({char_to_tok[c] for c in range(pr["start"], pr["end"]) if c in char_to_tok})
                if t_idxs and all(pred_bio[i] == "O" for i in t_idxs):
                    pred_bio[t_idxs[0]] = f"B-{etype}"
                    for i in t_idxs[1:]:
                        pred_bio[i] = f"I-{etype}"
            yt_all.append(tags); yp_all.append(pred_bio)
        rep = classification_report(yt_all, yp_all, output_dict=True, zero_division=0)
        rows.append({
            "test_set": tname,
            "macro_f1": round(rep["macro avg"]["f1-score"] * 100, 2),
            "EVE_f1": round(rep.get("EVE", {}).get("f1-score", 0.0) * 100, 2),
            "LOC_f1": round(rep.get("LOC", {}).get("f1-score", 0.0) * 100, 2),
            "ORG_f1": round(rep.get("ORG", {}).get("f1-score", 0.0) * 100, 2),
        })
    df_gl = pd.DataFrame(rows)
    df_gl.to_csv(gliner_csv, index=False)
    print(df_gl)
    return df_gl

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stages", nargs="+", default=["all"], choices=["all", "prep", "indonlu", "heldout", "gliner"])
    args = parser.parse_args()
    stages = set(args.stages)
    run_all = "all" in stages

    if run_all or "prep" in stages or not os.path.exists(os.path.join(OUT_DIR, "train.csv")):
        full_df, train_df, val_df, test_df = prepare_splits()
        noisy_full_df, noisy_clean_df = prepare_noisy_400(full_df)
        aug_v3_df = build_augmented_train(train_df, suffix="v3")
    else:
        print("[Load] Membaca split CSV yang sudah ada di output_gpu_v3/...")
        train_df = pd.read_csv(os.path.join(OUT_DIR, "train.csv")).dropna(subset=["token"])
        val_df = pd.read_csv(os.path.join(OUT_DIR, "val.csv")).dropna(subset=["token"])
        test_df = pd.read_csv(os.path.join(OUT_DIR, "test_clean.csv")).dropna(subset=["token"])
        noisy_full_df = pd.read_csv(os.path.join(OUT_DIR, "test_noisy_400_bio.csv")).dropna(subset=["token"])
        noisy_clean_df = pd.read_csv(os.path.join(OUT_DIR, "test_noisy_clean_bio.csv")).dropna(subset=["token"])
        aug_path = os.path.join(OUT_DIR, "train_entity_specific_v3.csv")
        aug_v3_df = pd.read_csv(aug_path).dropna(subset=["token"]) if os.path.exists(aug_path) else build_augmented_train(train_df, suffix="v3")

    test_sets = {
        "Clean": df_to_sents(test_df),
        "Noisy400": df_to_sents(noisy_full_df),
        "NoisyClean": df_to_sents(noisy_clean_df),
    }

    if run_all or "indonlu" in stages:
        print("[4/6] Training & evaluasi IndoNLU: No Augmentation vs Entity-Specific v3 (3 seed)...")
        indo_csv = os.path.join(OUT_DIR, "indonlu_v3_results.csv")
        done_indo = set()
        if os.path.exists(indo_csv):
            old = pd.read_csv(indo_csv)
            done_indo = set(zip(old["condition"], old["seed"].astype(int)))
        _, p_noaug = train_and_eval(train_df, val_df, test_sets, "No_Augmentation", indo_csv, done_indo)
        _, p_es = train_and_eval(aug_v3_df, val_df, test_sets, "Entity_Specific_v3", indo_csv, done_indo)
        if "Noisy400" in p_noaug and "Noisy400" in p_es:
            export_error_analysis(test_sets["Noisy400"], p_noaug["Noisy400"][0], p_noaug["Noisy400"][1], p_es["Noisy400"][0], p_es["Noisy400"][1])

    if run_all or "heldout" in stages:
        print("[5/6] Uji Event-Held-Out Transfer (Train=Fire, Test=Non-Fire)...")
        prefixes = sorted(train_df["prefix"].astype(str).unique())
        print("    -> Prefix kategori di train.csv:", prefixes)
        fire_prefixes = [p for p in prefixes if any(k in p.lower() for k in ("fire", "fir", "kebakaran", "api"))]
        if not fire_prefixes:
            fire_prefixes = [train_df.groupby("prefix")["text_id"].nunique().idxmax()]
        print("    -> Source domain (Fire):", fire_prefixes)

        fire_train = train_df[train_df["prefix"].isin(fire_prefixes)]
        fire_val = val_df[val_df["prefix"].isin(fire_prefixes)]
        fire_aug = build_augmented_train(fire_train, suffix="fire_only_v3")
        nonfire_tests = {"NonFire_Clean": df_to_sents(test_df[~test_df["prefix"].isin(fire_prefixes)])}
        for p in prefixes:
            if p not in fire_prefixes:
                nonfire_tests[f"NonFire_{p}"] = df_to_sents(test_df[test_df["prefix"] == p])

        ho_csv = os.path.join(OUT_DIR, "event_held_out_results.csv")
        done_ho = set()
        if os.path.exists(ho_csv):
            old_ho = pd.read_csv(ho_csv)
            done_ho = set(zip(old_ho["condition"], old_ho["seed"].astype(int)))
        train_and_eval(fire_train, fire_val, nonfire_tests, "EventHeldOut_NoAug", ho_csv, done_ho)
        train_and_eval(fire_aug, fire_val, nonfire_tests, "EventHeldOut_EntitySpecific_v3", ho_csv, done_ho)

    if run_all or "gliner" in stages:
        run_gliner_baseline(test_sets)

    print(f"\nSemua tahap selesai dan tersimpan di '{OUT_DIR}/'.")

if __name__ == "__main__":
    main()