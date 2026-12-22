"""
run_gpu_akun3_sensitivity.py
Hyperparameter Sensitivity Analysis for Entity-Specific Augmentation:
1. Corruption Rate sweep: 0.30, 0.50, 0.70, 0.90 (with k=2)
2. Augmentation copies sweep: k = 1, 2, 3 (with corruption_rate=0.70)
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
OUT_CSV = os.path.join(IN_DIR, "akun3_sensitivity_results.csv")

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

def build_aug(train_df, prob_df, corruption_rate, copies):
    ops = list(prob_df.index)
    prob_map = {col: prob_df[col].values / prob_df[col].sum() for col in prob_df.columns}
    rng = random.Random(42)
    np_rng = np.random.default_rng(42)
    aug_rows = [train_df[["text_id", "id", "token", "ner_tag"]]]

    for copy_i in range(1, copies + 1):
        new_recs = []
        for tid, grp in train_df.groupby("text_id", sort=False):
            for _, r in grp.iterrows():
                tok, tag = str(r["token"]), str(r["ner_tag"])
                if tag != "O" and rng.random() < corruption_rate:
                    etype = tag[2:]
                    if etype in prob_map:
                        tok = apply_op(tok, np_rng.choice(ops, p=prob_map[etype]), rng)
                new_recs.append({"text_id": f"{tid}_c{copy_i}", "id": r["id"], "token": tok, "ner_tag": tag})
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

def main():
    for fn in ["train.csv", "val.csv", "test_clean.csv", "test_noisy_400_bio.csv", "test_noisy_clean_bio.csv"]:
        if not os.path.exists(os.path.join(IN_DIR, fn)):
            raise FileNotFoundError(f"File '{IN_DIR}/{fn}' belum ada. Jalankan Akun 1 (~1 menit awal) terlebih dahulu.")

    train_df = pd.read_csv(os.path.join(IN_DIR, "train.csv")).dropna(subset=["token"])
    val_df = pd.read_csv(os.path.join(IN_DIR, "val.csv")).dropna(subset=["token"])
    test_clean = pd.read_csv(os.path.join(IN_DIR, "test_clean.csv")).dropna(subset=["token"])
    noisy_400 = pd.read_csv(os.path.join(IN_DIR, "test_noisy_400_bio.csv")).dropna(subset=["token"])
    noisy_clean = pd.read_csv(os.path.join(IN_DIR, "test_noisy_clean_bio.csv")).dropna(subset=["token"])
    prob_df = pd.read_csv(PROB_PATH, index_col=0)

    test_sets = {
        "Clean": df_to_sents(test_clean),
        "Noisy400": df_to_sents(noisy_400),
        "NoisyClean": df_to_sents(noisy_clean),
    }

    # Konfigurasi sweep: (corruption_rate, copies k) - menghindari duplikasi (0.70, 2)
    configs = [
        (0.30, 2),
        (0.50, 2),
        (0.70, 2),
        (0.90, 2),
        (0.70, 1),
        (0.70, 3),
    ]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    va_sents = df_to_sents(val_df)
    all_rows = []

    for rate, k in configs:
        print(f"\n[Sensitivity] corruption_rate={rate}, k={k}...")
        aug_df = build_aug(train_df, prob_df, rate, k)
        tr_sents = df_to_sents(aug_df)
        for seed in SEEDS:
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
                    best_state = {k_: v.cpu() for k_, v in model.state_dict().items()}

            model.load_state_dict({k_: v.to(device) for k_, v in best_state.items()})
            row = {"corruption_rate": rate, "k_copies": k, "seed": seed, "val_macro_f1": round(best_val, 2)}
            for tname, tsents in test_sets.items():
                m = eval_model(model, tsents, tokenizer, device)
                for mk, mv in m.items():
                    row[f"{tname}_{mk}"] = round(mv, 2)
            all_rows.append(row)
            print(f"    -> rate={rate}, k={k}, seed={seed} | Clean={row['Clean_macro_f1']:.2f} | Noisy400={row['Noisy400_macro_f1']:.2f}")

    out_df = pd.DataFrame(all_rows)
    out_df.to_csv(OUT_CSV, index=False)
    print(f"\nSelesai! Hasil tersimpan di '{OUT_CSV}'.")
    print(out_df.groupby(["corruption_rate", "k_copies"])[["Clean_macro_f1", "Noisy400_macro_f1", "NoisyClean_macro_f1"]].agg(["mean", "std"]).round(2))

if __name__ == "__main__":
    main()
