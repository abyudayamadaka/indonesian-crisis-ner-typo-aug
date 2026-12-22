"""
run_pooled_and_llm_baseline.py
1. Evaluasi Pooled Empirical v3 (3 seed pada IndoNLU) menggunakan total distribusi terfilter dari output_filtered_v3/.
2. Evaluasi Foundation Model / LLM Few-Shot Baseline (Qwen/Qwen2.5-3B-Instruct, 3-shot) pada Clean Test dan Noisy_400.
"""

import os
import re
import json
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    AutoModelForCausalLM,
    get_linear_schedule_with_warmup,
)
from seqeval.metrics import classification_report

IN_DIR = "output_gpu_v3"
COUNTS_PATH = "output_filtered_v3/filtered_error_counts_tokens.csv"
PROB_PATH = "output_filtered_v3/filtered_error_probabilities.csv"
OUT_CSV = os.path.join(IN_DIR, "pooled_and_llm_baseline_results.csv")

INDO_MODEL = "indobenchmark/indobert-base-p1"
LLM_MODEL = "Qwen/Qwen2.5-3B-Instruct"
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

def build_pooled_train(train_df):
    if os.path.exists(COUNTS_PATH):
        cnt_df = pd.read_csv(COUNTS_PATH, index_col=0)
        ops = list(cnt_df.index)
        pooled_vec = cnt_df.sum(axis=1).values.astype(float)
    else:
        prob_df = pd.read_csv(PROB_PATH, index_col=0)
        ops = list(prob_df.index)
        pooled_vec = prob_df.mean(axis=1).values.astype(float)
    pooled_p = pooled_vec / pooled_vec.sum()

    rng = random.Random(42)
    np_rng = np.random.default_rng(42)
    aug_rows = [train_df[["text_id", "id", "token", "ner_tag"]]]
    for copy_i in range(1, 3):
        new_recs = []
        for tid, grp in train_df.groupby("text_id", sort=False):
            for _, r in grp.iterrows():
                tok, tag = str(r["token"]), str(r["ner_tag"])
                if tag != "O" and rng.random() < 0.70:
                    tok = apply_op(tok, np_rng.choice(ops, p=pooled_p), rng)
                new_recs.append({"text_id": f"{tid}_pool{copy_i}", "id": r["id"], "token": tok, "ner_tag": tag})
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

def eval_indobert(model, sents, tokenizer, device):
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

def run_pooled_empirical(train_df, val_df, test_sets):
    print("[1/2] Menjalankan Pooled Empirical v3 (3 seed pada IndoNLU)...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(INDO_MODEL)
    pooled_df = build_pooled_train(train_df)
    tr_sents = df_to_sents(pooled_df)
    va_sents = df_to_sents(val_df)
    rows = []

    for seed in SEEDS:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        model = AutoModelForTokenClassification.from_pretrained(INDO_MODEL, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID).to(device)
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
            vm = eval_indobert(model, va_sents, tokenizer, device)
            if vm["macro_f1"] > best_val:
                best_val = vm["macro_f1"]
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        row = {"model": "IndoNLU_Pooled_Empirical_v3", "seed": seed, "val_macro_f1": round(best_val, 2)}
        for tname, tsents in test_sets.items():
            m = eval_indobert(model, tsents, tokenizer, device)
            for k, v in m.items():
                row[f"{tname}_{k}"] = round(v, 2)
        rows.append(row)
        print(f"    -> Pooled_v3 | seed={seed} | Clean={row['Clean_macro_f1']:.2f} | Noisy400={row['Noisy400_macro_f1']:.2f}")
    return rows

def align_llm_entities_to_bio(toks, parsed_json):
    tags = ["O"] * len(toks)
    toks_low = [t.lower().lstrip("#") for t in toks]
    spans = []
    for etype in ["EVE", "LOC", "ORG"]:
        items = parsed_json.get(etype, [])
        if isinstance(items, list):
            for phrase in items:
                p_toks = [t.lower().lstrip("#") for t in re.findall(r"#?\w+(?:[-/+]\w+)*|[^\w\s]", str(phrase))]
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

def run_llm_fewshot_baseline(test_sets):
    print(f"[2/2] Menjalankan Foundation Model 3-shot Baseline ({LLM_MODEL})...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(LLM_MODEL)
    model = AutoModelForCausalLM.from_pretrained(LLM_MODEL, torch_dtype=torch.float16 if device == "cuda" else torch.float32, device_map="auto")
    model.eval()

    sys_prompt = (
        "Extract Indonesian crisis NER entities into strict JSON with keys EVE (disaster/accident event), "
        "LOC (location), ORG (organization/agency). Return ONLY valid JSON.\n\n"
        "Example 1: 'Banjir bandang melanda Garut dan tim BPBD evakuasi warga'\n"
        '{"EVE": ["Banjir bandang"], "LOC": ["Garut"], "ORG": ["BPBD"]}\n'
        "Example 2: 'Kebakaran di Pasar Senen berhasil dipadamkan Damkar DKI'\n"
        '{"EVE": ["Kebakaran"], "LOC": ["Pasar Senen"], "ORG": ["Damkar DKI"]}\n'
        "Example 3: 'Kecelakaan beruntun di Tol Cipali melibatkan truk'\n"
        '{"EVE": ["Kecelakaan beruntun"], "LOC": ["Tol Cipali"], "ORG": []}'
    )

    row = {"model": f"LLM_3shot_{LLM_MODEL.split('/')[-1]}", "seed": 42}
    for tname, sents in test_sets.items():
        yt_all, yp_all = [], []
        for toks, tags in sents:
            text = " ".join(toks)
            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"Text: '{text}'\nJSON:"},
            ]
            prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tok(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=128, do_sample=False, pad_token_id=tok.eos_token_id)
            gen_txt = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            parsed = {}
            m = re.search(r"\{.*\}", gen_txt, flags=re.DOTALL)
            if m:
                try:
                    parsed = json.loads(m.group(0))
                except Exception:
                    parsed = {}
            yt_all.append(tags)
            yp_all.append(align_llm_entities_to_bio(toks, parsed))

        rep = classification_report(yt_all, yp_all, output_dict=True, zero_division=0)
        row[f"{tname}_macro_f1"] = round(rep["macro avg"]["f1-score"] * 100, 2)
        row[f"{tname}_EVE_f1"] = round(rep.get("EVE", {}).get("f1-score", 0.0) * 100, 2)
        row[f"{tname}_LOC_f1"] = round(rep.get("LOC", {}).get("f1-score", 0.0) * 100, 2)
        row[f"{tname}_ORG_f1"] = round(rep.get("ORG", {}).get("f1-score", 0.0) * 100, 2)
        print(f"    -> LLM 3-shot | {tname} Macro-F1 = {row[f'{tname}_macro_f1']:.2f}")
    return [row]

def main():
    for fn in ["train.csv", "val.csv", "test_clean.csv", "test_noisy_400_bio.csv", "test_noisy_clean_bio.csv"]:
        if not os.path.exists(os.path.join(IN_DIR, fn)):
            raise FileNotFoundError(f"File '{IN_DIR}/{fn}' belum ada. Jalankan run_gpu_revision_pipeline.py terlebih dahulu.")

    train_df = pd.read_csv(os.path.join(IN_DIR, "train.csv")).dropna(subset=["token"])
    val_df = pd.read_csv(os.path.join(IN_DIR, "val.csv")).dropna(subset=["token"])
    test_clean = pd.read_csv(os.path.join(IN_DIR, "test_clean.csv")).dropna(subset=["token"])
    noisy_400 = pd.read_csv(os.path.join(IN_DIR, "test_noisy_400_bio.csv")).dropna(subset=["token"])
    noisy_clean = pd.read_csv(os.path.join(IN_DIR, "test_noisy_clean_bio.csv")).dropna(subset=["token"])

    test_sets = {
        "Clean": df_to_sents(test_clean),
        "Noisy400": df_to_sents(noisy_400),
        "NoisyClean": df_to_sents(noisy_clean),
    }

    rows = []
    rows.extend(run_pooled_empirical(train_df, val_df, test_sets))
    rows.extend(run_llm_fewshot_baseline(test_sets))

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_CSV, index=False)
    print(f"\nSelesai! Hasil tersimpan di '{OUT_CSV}'.")
    print(out_df)

if __name__ == "__main__":
    main()
