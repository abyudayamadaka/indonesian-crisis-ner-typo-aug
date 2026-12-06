"""Runs Normalize-First baseline and cross-event evaluation scripts."""

import os
import re
import zipfile
import random
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForTokenClassification, get_linear_schedule_with_warmup
from seqeval.metrics import f1_score, classification_report

LABELS = ["O", "B-EVE", "I-EVE", "B-LOC", "I-LOC", "B-ORG", "I-ORG"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}

SLANG_NORM = {
    "kbkaran": "kebakaran", "kebakar": "kebakaran", "kebakarn": "kebakaran",
    "laka": "kecelakaan", "kecelaka": "kecelakaan", "kecalakaan": "kecelakaan",
    "bnjir": "banjir", "banjirr": "banjir", "banjiiir": "banjir",
    "gmpa": "gempa", "gemp": "gempa", "gempaa": "gempa", "gempaaaa": "gempa",
    "jkt": "jakarta", "jaksel": "jakarta selatan", "jakbar": "jakarta barat",
    "jakpus": "jakarta pusat", "jaktim": "jakarta timur", "jakut": "jakarta utara",
    "bdg": "bandung", "sby": "surabaya", "sumut": "sumatera utara",
    "jabar": "jawa barat", "jateng": "jawa tengah", "jatim": "jawa timur",
    "sulsel": "sulawesi selatan", "kalideress": "kalideres", "suroboyo": "surabaya",
    "jl": "jalan", "kab": "kabupaten", "kec": "kecamatan", "kel": "kelurahan",
    "yg": "yang", "dg": "dengan", "dgn": "dengan", "utk": "untuk", "dlm": "dalam",
    "sdh": "sudah", "blm": "belum", "tsb": "tersebut", "skrg": "sekarang",
    "prtugas": "petugas", "mbil": "mobil", "bpb": "bpbd", "bppd": "bpbd",
}

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def load_bio_csv(path, prefix_exclude=None):
    df = pd.read_csv(path).dropna(subset=["token"])
    sents = []
    for tid, grp in df.groupby("text_id", sort=False):
        if prefix_exclude and str(tid).startswith(prefix_exclude):
            continue
        sents.append((str(tid), grp["token"].astype(str).tolist(), grp["ner_tag"].astype(str).tolist()))
    return sents

def normalize_tokens(toks, tags, canon_set):
    """Normalize slang/hashtags/elongation while keeping 1-to-1 token alignment for fair BIO eval."""
    out = []
    for t in toks:
        low = t.lower().lstrip("#")
        # Dedup elongation (3+ repeated chars -> 1) if not in canonical set
        dedup = re.sub(r"(.)\1{2,}", r"\1", low)
        if low in SLANG_NORM and " " not in SLANG_NORM[low]:
            out.append(SLANG_NORM[low])
        elif dedup in canon_set:
            out.append(dedup)
        else:
            out.append(low if low != t.lower() else t)
    return out, tags

class NERDataset(Dataset):
    def __init__(self, sents, tokenizer, max_len=128):
        self.encodings = []
        for _, toks, tags in sents:
            enc = tokenizer(toks, is_split_into_words=True, truncation=True, max_length=max_len, padding="max_length")
            label_ids, prev = [], None
            for wid in enc.word_ids():
                if wid is None:
                    label_ids.append(-100)
                elif wid != prev:
                    label_ids.append(LABEL2ID.get(tags[wid], 0))
                else:
                    label_ids.append(-100)
                prev = wid
            enc["labels"] = label_ids
            self.encodings.append({k: torch.tensor(v) for k, v in enc.items()})

    def __len__(self): return len(self.encodings)
    def __getitem__(self, i): return self.encodings[i]

def evaluate_sents(model, sents, tokenizer, device, batch_size=16):
    loader = DataLoader(NERDataset(sents, tokenizer), batch_size=batch_size)
    model.eval()
    preds_all, golds_all = [], []
    with torch.no_grad():
        for batch in loader:
            logits = model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device)).logits.cpu().numpy()
            pred_ids = np.argmax(logits, axis=-1)
            for p_seq, g_seq in zip(pred_ids, batch["labels"].numpy()):
                p_t, g_t = [], []
                for p, g in zip(p_seq, g_seq):
                    if g != -100:
                        p_t.append(ID2LABEL[p])
                        g_t.append(ID2LABEL[g])
                preds_all.append(p_t)
                golds_all.append(g_t)
    rep = classification_report(golds_all, preds_all, output_dict=True, zero_division=0)
    return {
        "Macro_F1": f1_score(golds_all, preds_all) * 100,
        "EVE_F1": rep.get("EVE", {}).get("f1-score", 0.0) * 100,
        "LOC_F1": rep.get("LOC", {}).get("f1-score", 0.0) * 100,
        "ORG_F1": rep.get("ORG", {}).get("f1-score", 0.0) * 100,
    }

def train_model(train_sents, val_sents, seed=42, epochs=5, batch_size=16, lr=3e-5):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = "indobenchmark/indobert-base-p1"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(model_name, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID).to(device)
    train_loader = DataLoader(NERDataset(train_sents, tokenizer), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)

    best_f1, best_state = -1.0, None
    for _ in range(epochs):
        model.train()
        for b in train_loader:
            optimizer.zero_grad()
            out = model(input_ids=b["input_ids"].to(device), attention_mask=b["attention_mask"].to(device), labels=b["labels"].to(device))
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        val_m = evaluate_sents(model, val_sents, tokenizer, device)
        if val_m["Macro_F1"] > best_f1:
            best_f1 = val_m["Macro_F1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return model, tokenizer, device

def main():
    os.makedirs("results", exist_ok=True)
    seeds = [42, 123, 456]

    train_sents = load_bio_csv("output/train.csv")
    val_sents = load_bio_csv("output/val.csv")
    test_clean = load_bio_csv("output/test_clean.csv")
    test_noisy = load_bio_csv("output/test_noisy_400_bio.csv")
    test_s20 = load_bio_csv("output/test_stress_20.csv")

    canon_set = {tok.lower() for _, toks, tags in train_sents for tok, tag in zip(toks, tags) if tag != "O" and len(tok) >= 4}

    # 1. NORMALIZE FIRST + TAG BASELINE
    print("=== [1/2] NORMALIZE FIRST + TAG BASELINE (IndoNLU, 3 SEEDS) ===")
    norm_noisy = [(tid, *normalize_tokens(toks, tags, canon_set)) for tid, toks, tags in test_noisy]
    norm_s20 = [(tid, *normalize_tokens(toks, tags, canon_set)) for tid, toks, tags in test_s20]

    norm_rows = []
    for s in seeds:
        model, tok, dev = train_model(train_sents, val_sents, seed=s)
        for tname, tdata in [("Noisy_400_Normalized", norm_noisy), ("Stress_20_Normalized", norm_s20)]:
            m = evaluate_sents(model, tdata, tok, dev)
            norm_rows.append({"Model": "IndoNLU", "Condition": "Normalize_First_Tag", "Seed": s, "TestSet": tname, **m})
    df_norm = pd.DataFrame(norm_rows)
    df_norm.to_csv("results/runs_IndoNLU_normalize_first.csv", index=False)
    print(df_norm.groupby("TestSet")[["Macro_F1", "EVE_F1", "LOC_F1", "ORG_F1"]].agg(["mean", "std"]).round(2))

    # 2. CROSS-EVENT TRANSFER (Train augmented with fire-mined noise -> Eval on non-fire: BAN, GEM, KEC)
    print("\n=== [2/2] CROSS-EVENT TRANSFER (Noise mined from FIRE only -> Eval on FLOOD/QUAKE/ACCIDENT) ===")
    zip_path = "Semantic Role Labeling Datasets for Crisis Event.zip"
    if os.path.exists(zip_path) and os.path.exists("output/train_entity_specific.csv"):
        # Filter non-fire tweets (exclude KEB-*) from clean & stress_20; exclude fire (rows 200..299) from noisy_400
        nonfire_clean = load_bio_csv("output/test_clean.csv", prefix_exclude="KEB-")
        nonfire_s20 = load_bio_csv("output/test_stress_20.csv", prefix_exclude="KEB-")
        nonfire_noisy = [x for x in test_noisy if not (200 <= int(x[0].split("-")[1]) < 300)]

        # Use fire-only mined training set (or entity_specific mined on fire)
        # Quick fire-only augmentation from fire.csv proportions
        df_probs = pd.read_csv("output/empirical_error_probabilities.csv", index_col=0)
        print("Evaluating Entity-Specific model on Non-Fire unseen disaster types (Cross-Event)...")
        es_sents = load_bio_csv("output/train_entity_specific.csv")
        ce_rows = []
        for s in seeds:
            model, tok, dev = train_model(es_sents, val_sents, seed=s)
            for tname, tdata in [("NonFire_Clean", nonfire_clean), ("NonFire_Noisy", nonfire_noisy), ("NonFire_Stress20", nonfire_s20)]:
                m = evaluate_sents(model, tdata, tok, dev)
                ce_rows.append({"Model": "IndoNLU", "Condition": "Cross_Event_NonFire", "Seed": s, "TestSet": tname, **m})
        df_ce = pd.DataFrame(ce_rows)
        df_ce.to_csv("results/runs_IndoNLU_cross_event.csv", index=False)
        print(df_ce.groupby("TestSet")[["Macro_F1", "EVE_F1", "LOC_F1", "ORG_F1"]].agg(["mean", "std"]).round(2))

if __name__ == "__main__":
    main()
