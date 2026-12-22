"""
run_event_heldout_and_gliner.py
Menjalankan bagian sisa dari pipeline utama dengan checkpoint per-seed:
1. Event-Held-Out Transfer (Fire -> Non-Fire) dengan deteksi otomatis nama prefix di train.csv.
2. Evaluasi baseline 2023+: GLiNER zero-shot pada Clean Test, Noisy400, dan NoisyClean.
"""

import os
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForTokenClassification, get_linear_schedule_with_warmup
from seqeval.metrics import classification_report

IN_DIR = "output_gpu_v3"
PROB_PATH = "output_filtered_v3/filtered_error_probabilities.csv"
HELD_OUT_CSV = os.path.join(IN_DIR, "event_held_out_results.csv")
GLINER_CSV = os.path.join(IN_DIR, "baseline_gliner_results.csv")

MODEL_NAME = "indobenchmark/indobert-base-p1"
SEEDS = [42, 123, 456]
EPOCHS = 5
BATCH_SIZE = 16
LR = 3e-5
MAX_LEN = 128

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

def df_to_sents(df):
    return [(g["token"].astype(str).tolist(), g["ner_tag"].astype(str).tolist()) for _, g in df.groupby("text_id", sort=False)]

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

def build_aug(train_df):
    prob_df = pd.read_csv(PROB_PATH, index_col=0)
    ops = list(prob_df.index)
    prob_map = {col: prob_df[col].values / prob_df[col].sum() for col in prob_df.columns}
    rng = random.Random(42)
    np_rng = np.random.default_rng(42)
    aug_rows = [train_df[["text_id", "id", "token", "ner_tag"]]]
    for copy_i in range(1, 3):
        new_recs = []
        for tid, grp in train_df.groupby("text_id", sort=False):
            for _, r in grp.iterrows():
                tok, tag = str(r["token"]), str(r["ner_tag"])
                if tag != "O" and rng.random() < 0.70:
                    etype = tag[2:]
                    if etype in prob_map:
                        tok = apply_op(tok, np_rng.choice(ops, p=prob_map[etype]), rng)
                new_recs.append({"text_id": f"{tid}_ho{copy_i}", "id": r["id"], "token": tok, "ner_tag": tag})
        aug_rows.append(pd.DataFrame(new_recs))
    return pd.concat(aug_rows, ignore_index=True)

class NERDataset(Dataset):
    def __init__(self, sents, tokenizer):
        self.encodings = []
        for toks, tags in sents:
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
    }

def append_checkpoint(csv_path, row):
    df_new = pd.DataFrame([row])
    if os.path.exists(csv_path):
        df_old = pd.read_csv(csv_path)
        df_all = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_all = df_new
    df_all.to_csv(csv_path, index=False)

def run_heldout_with_ckpt(train_df, val_df, test_sets, cond_name, done_keys):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tr_sents = df_to_sents(train_df)
    va_sents = df_to_sents(val_df)

    for seed in SEEDS:
        if (cond_name, seed) in done_keys:
            print(f"    -> [SKIP] {cond_name} | seed={seed} sudah ada di checkpoint.")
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
            vm = eval_model(model, va_sents, tokenizer, device)
            if vm["macro_f1"] > best_val:
                best_val = vm["macro_f1"]
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        row = {"condition": cond_name, "seed": seed, "val_macro_f1": round(best_val, 2)}
        for tname, tsents in test_sets.items():
            m = eval_model(model, tsents, tokenizer, device)
            for k, v in m.items():
                row[f"{tname}_{k}"] = round(v, 2)
        append_checkpoint(HELD_OUT_CSV, row)
        print(f"    -> [SAVED] {cond_name} | seed={seed} | NonFire_Clean={row['NonFire_Clean_macro_f1']:.2f}")

def run_gliner_baseline(test_sets):
    if os.path.exists(GLINER_CSV):
        print(f"[SKIP] {GLINER_CSV} sudah ada.")
        return
    print("[2/2] Menjalankan baseline 2023+: GLiNER zero-shot...")
    from gliner import GLiNER
    model = GLiNER.from_pretrained("urchade/gliner_multi-v2.1")
    label_map = {"kejadian bencana atau kecelakaan": "EVE", "lokasi atau tempat": "LOC", "organisasi atau instansi": "ORG"}
    gliner_labels = list(label_map.keys())
    rows = []

    for tname, sents in test_sets.items():
        yt_all, yp_all = [], []
        for toks, tags in sents:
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
    df_gl.to_csv(GLINER_CSV, index=False)
    print(df_gl)

def main():
    train_df = pd.read_csv(os.path.join(IN_DIR, "train.csv")).dropna(subset=["token"])
    val_df = pd.read_csv(os.path.join(IN_DIR, "val.csv")).dropna(subset=["token"])
    test_clean = pd.read_csv(os.path.join(IN_DIR, "test_clean.csv")).dropna(subset=["token"])
    noisy_400 = pd.read_csv(os.path.join(IN_DIR, "test_noisy_400_bio.csv")).dropna(subset=["token"])
    noisy_clean = pd.read_csv(os.path.join(IN_DIR, "test_noisy_clean_bio.csv")).dropna(subset=["token"])

    # Deteksi otomatis nama prefix kategori di train.csv
    prefixes = sorted(train_df["prefix"].astype(str).unique())
    print("Prefix kategori ditemukan di train.csv:", prefixes)
    fire_prefixes = [p for p in prefixes if any(k in p.lower() for k in ("fire", "fir", "kebakaran", "api"))]
    if not fire_prefixes:
        # Fallback: ambil prefix terbanyak sebagai source domain
        fire_prefixes = [train_df.groupby("prefix")["text_id"].nunique().idxmax()]
    print("Menggunakan source domain (Fire):", fire_prefixes)

    fire_train = train_df[train_df["prefix"].isin(fire_prefixes)]
    fire_val = val_df[val_df["prefix"].isin(fire_prefixes)]
    fire_aug = build_aug(fire_train)

    nonfire_tests = {"NonFire_Clean": df_to_sents(test_clean[~test_clean["prefix"].isin(fire_prefixes)])}
    for p in prefixes:
        if p not in fire_prefixes:
            nonfire_tests[f"NonFire_{p}"] = df_to_sents(test_clean[test_clean["prefix"] == p])

    done_keys = set()
    if os.path.exists(HELD_OUT_CSV):
        old = pd.read_csv(HELD_OUT_CSV)
        done_keys = set(zip(old["condition"], old["seed"].astype(int)))

    print("[1/2] Menjalankan Event-Held-Out Transfer (checkpoint per seed)...")
    run_heldout_with_ckpt(fire_train, fire_val, nonfire_tests, "EventHeldOut_NoAug", done_keys)
    run_heldout_with_ckpt(fire_aug, fire_val, nonfire_tests, "EventHeldOut_EntitySpecific_v3", done_keys)

    gliner_tests = {
        "Clean": df_to_sents(test_clean),
        "Noisy400": df_to_sents(noisy_400),
        "NoisyClean": df_to_sents(noisy_clean),
    }
    run_gliner_baseline(gliner_tests)
    print("\nSelesai! Semua hasil Event-Held-Out dan GLiNER tersimpan di output_gpu_v3/.")

if __name__ == "__main__":
    main()
