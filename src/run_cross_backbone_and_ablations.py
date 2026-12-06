"""Evaluates IndoLEM, IndoBERTweet, CANINE, Normalize-First, and O-token perturbation."""

import os
import re
import random
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForTokenClassification, get_linear_schedule_with_warmup
from seqeval.metrics import classification_report

IN_DIR = "output_gpu_v3"
PROB_PATH = "output_filtered_v3/filtered_error_probabilities.csv"

EPOCHS = 5
BATCH_SIZE = 16
LR = 3e-5

BACKBONES = {
    "IndoLEM": ("indolem/indobert-base-uncased", 128),
    "IndoBERTweet": ("indolem/indobertweet-base-uncased", 128),
    "CANINE": ("google/canine-c", 256),
}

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

NORM_DICT = {
    "yg":"yang","dgn":"dengan","dg":"dengan","utk":"untuk","krn":"karena","karna":"karena",
    "tdk":"tidak","gk":"tidak","gak":"tidak","ga":"tidak","nggak":"tidak","ngga":"tidak",
    "sdh":"sudah","udh":"sudah","blm":"belum","lg":"lagi","skrg":"sekarang","kmrn":"kemarin",
    "org":"orang","rmh":"rumah","jln":"jalan","jl":"jalan","kec":"kecamatan","kab":"kabupaten",
    "prov":"provinsi","ds":"desa","kel":"kelurahan","kp":"kampung","dtg":"datang","bkl":"bakal",
    "jd":"jadi","sm":"sama","dr":"dari","ke":"ke","dlm":"dalam","pd":"pada","kpd":"kepada",
    "tsb":"tersebut","trs":"terus","bgt":"banget","bkn":"bukan","jg":"juga","aja":"saja",
    "tp":"tapi","klo":"kalau","kl":"kalau","spt":"seperti","kyk":"seperti","msh":"masih",
    "dpt":"dapat","bnyk":"banyak","byk":"banyak","skt":"sekitar","sktr":"sekitar",
    "gempa":"gempa","gmpa":"gempa","bnjr":"banjir","kbkrn":"kebakaran","kclkn":"kecelakaan",
    "tanggerang":"tangerang","tangeran":"tangerang","klate":"klaten","mentri":"menteri",
    "pemprof":"pemprov","jakrta":"jakarta","jkt":"jakarta","bdg":"bandung","sby":"surabaya",
    "smg":"semarang","yk":"yogyakarta","jogja":"yogyakarta","mdn":"medan","mks":"makassar",
    "plg":"palembang","bks":"bekasi","dpk":"depok","bgr":"bogor"
}

def df_to_sents(df):
    return [(g["token"].astype(str).tolist(), g["ner_tag"].astype(str).tolist()) for _, g in df.groupby("text_id", sort=False)]

def normalize_sents(sents):
    normed = []
    for toks, tags in sents:
        new_toks = []
        for t in toks:
            tl = t.lower()
            if tl in NORM_DICT:
                rep = NORM_DICT[tl]
                new_toks.append(rep.capitalize() if t[0].isupper() else rep)
            else:
                new_toks.append(re.sub(r"(.)\1{2,}", r"\1", t))
        normed.append((new_toks, tags))
    return normed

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

def build_o_token_perturbed_train(train_df, o_rate=0.10):
    prob_df = pd.read_csv(PROB_PATH, index_col=0)
    ops = list(prob_df.index)
    prob_map = {col: prob_df[col].values / prob_df[col].sum() for col in prob_df.columns}
    all_ops = list(ops)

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
                elif tag == "O" and rng.random() < o_rate:
                    tok = apply_op(tok, rng.choice(all_ops), rng)
                new_recs.append({"text_id": f"{tid}_opert{copy_i}", "id": r["id"], "token": tok, "ner_tag": tag})
        aug_rows.append(pd.DataFrame(new_recs))
    return pd.concat(aug_rows, ignore_index=True)

class NERDataset(Dataset):
    def __init__(self, sents, tokenizer, max_len=128):
        self.encodings = []
        is_fast = getattr(tokenizer, "is_fast", False)
        for toks, tags in sents:
            if is_fast:
                enc = tokenizer(toks, is_split_into_words=True, truncation=True, max_length=max_len, padding="max_length")
                word_ids = enc.word_ids()
                label_ids, prev = [], None
                for wid in word_ids:
                    if wid is None: label_ids.append(-100)
                    elif wid != prev: label_ids.append(LABEL2ID[tags[wid]])
                    else: label_ids.append(-100)
                    prev = wid
                enc["labels"] = label_ids
                self.encodings.append({k: torch.tensor(v) for k, v in enc.items()})
            else:
                cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else 57344
                sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else 57345
                pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
                input_ids, label_ids = [cls_id], [-100]
                for tok, tag in zip(toks, tags):
                    chars = [ord(ch) for ch in tok]
                    if len(input_ids) + len(chars) + 2 > max_len:
                        break
                    input_ids.extend(chars)
                    label_ids.append(LABEL2ID[tag])
                    label_ids.extend([-100] * (len(chars) - 1))
                    input_ids.append(ord(" "))
                    label_ids.append(-100)
                input_ids.append(sep_id)
                label_ids.append(-100)
                attn = [1] * len(input_ids)
                pad_len = max_len - len(input_ids)
                if pad_len > 0:
                    input_ids.extend([pad_id] * pad_len)
                    attn.extend([0] * pad_len)
                    label_ids.extend([-100] * pad_len)
                self.encodings.append({
                    "input_ids": torch.tensor(input_ids[:max_len]),
                    "attention_mask": torch.tensor(attn[:max_len]),
                    "labels": torch.tensor(label_ids[:max_len]),
                })

    def __len__(self): return len(self.encodings)
    def __getitem__(self, i): return self.encodings[i]

def eval_model(model, sents, tokenizer, max_len, device):
    model.eval()
    loader = DataLoader(NERDataset(sents, tokenizer, max_len=max_len), batch_size=32, shuffle=False)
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
        df_all = pd.concat([pd.read_csv(csv_path), df_new], ignore_index=True)
    else:
        df_all = df_new
    df_all.to_csv(csv_path, index=False)

def run_experiment(backbone_name, hf_name, max_len, train_df, val_df, test_sets, cond_name, seeds, out_csv, done_keys):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(hf_name)
    tr_sents = df_to_sents(train_df)
    va_sents = df_to_sents(val_df)

    for seed in seeds:
        if (backbone_name, cond_name, seed) in done_keys:
            print(f"    -> [SKIP] {backbone_name} | {cond_name} | seed={seed} sudah ada di {out_csv}.")
            continue
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        model = AutoModelForTokenClassification.from_pretrained(hf_name, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID).to(device)
        tr_loader = DataLoader(NERDataset(tr_sents, tokenizer, max_len=max_len), batch_size=BATCH_SIZE, shuffle=True)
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
            vm = eval_model(model, va_sents, tokenizer, max_len, device)
            if vm["macro_f1"] > best_val:
                best_val = vm["macro_f1"]
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        row = {"backbone": backbone_name, "condition": cond_name, "seed": seed, "val_macro_f1": round(best_val, 2)}
        for tname, tsents in test_sets.items():
            m = eval_model(model, tsents, tokenizer, max_len, device)
            for k, v in m.items():
                row[f"{tname}_{k}"] = round(v, 2)
        append_checkpoint(out_csv, row)
        print(f"    -> [SAVED] {backbone_name} | {cond_name} | seed={seed} | Clean={row['Clean_macro_f1']:.2f} | Noisy400={row['Noisy400_macro_f1']:.2f}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="all", choices=["all", "IndoLEM", "IndoBERTweet", "CANINE", "Extra"])
    parser.add_argument("--condition", type=str, default="all", choices=["all", "No_Augmentation", "Entity_Specific_v3"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    args = parser.parse_args()

    out_csv = os.path.join(IN_DIR, f"res_{args.task}.csv" if args.task != "all" else "cross_backbone_and_ablations_results.csv")
    if args.condition != "all":
        out_csv = os.path.join(IN_DIR, f"res_{args.task}_{args.condition}.csv")

    done_keys = set()
    if os.path.exists(out_csv):
        old = pd.read_csv(out_csv)
        done_keys = set(zip(old["backbone"], old["condition"], old["seed"].astype(int)))
        print(f"Memuat checkpoint dari {out_csv}: {len(done_keys)} run sudah selesai.")

    train_df = pd.read_csv(os.path.join(IN_DIR, "train.csv")).dropna(subset=["token"])
    val_df = pd.read_csv(os.path.join(IN_DIR, "val.csv")).dropna(subset=["token"])
    test_clean = pd.read_csv(os.path.join(IN_DIR, "test_clean.csv")).dropna(subset=["token"])
    noisy_400 = pd.read_csv(os.path.join(IN_DIR, "test_noisy_400_bio.csv")).dropna(subset=["token"])
    noisy_clean = pd.read_csv(os.path.join(IN_DIR, "test_noisy_clean_bio.csv")).dropna(subset=["token"])
    aug_v3 = pd.read_csv(os.path.join(IN_DIR, "train_entity_specific_v3.csv")).dropna(subset=["token"])

    noisy_sents = df_to_sents(noisy_400)
    test_sets = {
        "Clean": df_to_sents(test_clean),
        "Noisy400": noisy_sents,
        "NoisyClean": df_to_sents(noisy_clean),
        "NormFirst_Noisy400": normalize_sents(noisy_sents),
    }

    target_backbones = list(BACKBONES.keys()) if args.task == "all" else ([args.task] if args.task in BACKBONES else [])
    for bname in target_backbones:
        hf_name, mlen = BACKBONES[bname]
        if args.condition in ("all", "No_Augmentation"):
            print(f"\n[Cross-Backbone] {bname} - No Augmentation...")
            run_experiment(bname, hf_name, mlen, train_df, val_df, test_sets, "No_Augmentation", args.seeds, out_csv, done_keys)
        if args.condition in ("all", "Entity_Specific_v3"):
            print(f"\n[Cross-Backbone] {bname} - Entity-Specific v3...")
            run_experiment(bname, hf_name, mlen, aug_v3, val_df, test_sets, "Entity_Specific_v3", args.seeds, out_csv, done_keys)

    if args.task in ("all", "Extra"):
        print("\n[Extra] IndoNLU - Entity-Specific v3 (termasuk NormFirst_Noisy400)...")
        run_experiment("IndoNLU", "indobenchmark/indobert-base-p1", 128, aug_v3, val_df, test_sets, "Entity_Specific_v3", args.seeds, out_csv, done_keys)
        print("\n[Extra] IndoNLU - Entity-Specific v3 + O-Token Perturbation (10%)...")
        o_pert_df = build_o_token_perturbed_train(train_df, o_rate=0.10)
        run_experiment("IndoNLU", "indobenchmark/indobert-base-p1", 128, o_pert_df, val_df, test_sets, "Entity_Specific_v3_Plus_O_Noise", args.seeds, out_csv, done_keys)

    print(f"\nSelesai! Semua hasil tersimpan di '{out_csv}'.")

if __name__ == "__main__":
    main()
