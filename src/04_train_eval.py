"""Trains and evaluates IndoBERT, IndoBERTweet, and CANINE across multiple seeds."""

import os
import random
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForTokenClassification, get_linear_schedule_with_warmup
from seqeval.metrics import f1_score, classification_report

LABELS = ["O", "B-EVE", "I-EVE", "B-LOC", "I-LOC", "B-ORG", "I-ORG"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}

MODELS = {
    "IndoNLU": "indobenchmark/indobert-base-p1",
    "IndoLEM": "indolem/indobert-base-uncased",
    "IndoBERTweet": "indolem/indobertweet-base-uncased",
    "CANINE": "google/canine-c",
}

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def load_bio_csv(path):
    df = pd.read_csv(path).dropna(subset=["token"])
    sents = []
    for _, grp in df.groupby("text_id", sort=False):
        toks = grp["token"].astype(str).tolist()
        tags = grp["ner_tag"].astype(str).tolist()
        sents.append((toks, tags))
    return sents

class NERDataset(Dataset):
    def __init__(self, sents, tokenizer, max_len=128):
        self.encodings = []
        is_fast = getattr(tokenizer, "is_fast", False)
        if not is_fast:
            max_len = max(max_len, 256)
            cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else 57344
            sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else 57345
            pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

        for toks, tags in sents:
            if is_fast:
                enc = tokenizer(toks, is_split_into_words=True, truncation=True, max_length=max_len, padding="max_length")
                word_ids = enc.word_ids()
                label_ids = []
                prev_wid = None
                for wid in word_ids:
                    if wid is None:
                        label_ids.append(-100)
                    elif wid != prev_wid:
                        label_ids.append(LABEL2ID.get(tags[wid], 0))
                    else:
                        label_ids.append(-100)
                    prev_wid = wid
                enc["labels"] = label_ids
                self.encodings.append({k: torch.tensor(v) for k, v in enc.items()})
            else:
                # Character-level alignment for CANINE (Python-based tokenizer)
                ids = [cls_id]
                label_ids = [-100]
                for idx_w, (tok, tag) in enumerate(zip(toks, tags)):
                    if idx_w > 0:
                        ids.append(ord(" "))
                        label_ids.append(-100)
                    char_ids = tokenizer.encode(tok, add_special_tokens=False)
                    if not char_ids:
                        continue
                    ids.extend(char_ids)
                    label_ids.append(LABEL2ID.get(tag, 0))
                    label_ids.extend([-100] * (len(char_ids) - 1))
                ids = ids[:max_len - 1] + [sep_id]
                label_ids = label_ids[:max_len - 1] + [-100]
                attn = [1] * len(ids)
                pad_len = max_len - len(ids)
                if pad_len > 0:
                    ids.extend([pad_id] * pad_len)
                    attn.extend([0] * pad_len)
                    label_ids.extend([-100] * pad_len)
                self.encodings.append({
                    "input_ids": torch.tensor(ids, dtype=torch.long),
                    "attention_mask": torch.tensor(attn, dtype=torch.long),
                    "labels": torch.tensor(label_ids, dtype=torch.long),
                })

    def __len__(self):
        return len(self.encodings)

    def __getitem__(self, idx):
        return self.encodings[idx]

def evaluate_model(model, loader, device):
    model.eval()
    preds_all, golds_all = [], []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].cpu().numpy()
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits.cpu().numpy()
            pred_ids = np.argmax(logits, axis=-1)

            for p_seq, g_seq in zip(pred_ids, labels):
                p_tags, g_tags = [], []
                for p, g in zip(p_seq, g_seq):
                    if g != -100:
                        p_tags.append(ID2LABEL[p])
                        g_tags.append(ID2LABEL[g])
                preds_all.append(p_tags)
                golds_all.append(g_tags)

    macro_f1 = f1_score(golds_all, preds_all)
    rep = classification_report(golds_all, preds_all, output_dict=True, zero_division=0)
    return {
        "Macro_F1": macro_f1 * 100,
        "EVE_F1": rep.get("EVE", {}).get("f1-score", 0.0) * 100,
        "LOC_F1": rep.get("LOC", {}).get("f1-score", 0.0) * 100,
        "ORG_F1": rep.get("ORG", {}).get("f1-score", 0.0) * 100,
    }

def train_one_run(model_name, train_path, val_path, test_paths, seed=42, epochs=5, batch_size=16, lr=3e-5):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(model_name, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID).to(device)

    train_ds = NERDataset(load_bio_csv(train_path), tokenizer)
    val_ds = NERDataset(load_bio_csv(val_path), tokenizer)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)

    best_val_f1, best_state = -1.0, None
    for ep in range(epochs):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device)
            )
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        val_metrics = evaluate_model(model, val_loader, device)
        if val_metrics["Macro_F1"] > best_val_f1:
            best_val_f1 = val_metrics["Macro_F1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    results = {}
    for tname, tpath in test_paths.items():
        t_loader = DataLoader(NERDataset(load_bio_csv(tpath), tokenizer), batch_size=batch_size)
        results[tname] = evaluate_model(model, t_loader, device)
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="IndoNLU", choices=list(MODELS.keys()))
    parser.add_argument("--train_csv", default="output/train_entity_specific.csv")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456, 789, 2026])
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()

    test_sets = {
        "Clean": "output/test_clean.csv",
        "Noisy_400": "output/test_noisy_400_bio.csv",
        "Stress_5": "output/test_stress_5.csv",
        "Stress_10": "output/test_stress_10.csv",
        "Stress_20": "output/test_stress_20.csv",
    }

    all_runs = []
    for s in args.seeds:
        print(f"Running {args.model} | train={args.train_csv} | seed={s}")
        res = train_one_run(MODELS[args.model], args.train_csv, "output/val.csv", test_sets, seed=s, epochs=args.epochs)
        for tname, m in res.items():
            all_runs.append({"Model": args.model, "Train": args.train_csv, "Seed": s, "TestSet": tname, **m})

    df_out = pd.DataFrame(all_runs)
    summary = df_out.groupby(["Model", "Train", "TestSet"])[["Macro_F1", "EVE_F1", "LOC_F1", "ORG_F1"]].agg(["mean", "std"]).round(2)
    print("\n=== SUMMARY (MEAN +/- STD ACROSS SEEDS) ===")
    print(summary)
    os.makedirs("results", exist_ok=True)
    df_out.to_csv(f"results/runs_{args.model}_{os.path.basename(args.train_csv)}", index=False)