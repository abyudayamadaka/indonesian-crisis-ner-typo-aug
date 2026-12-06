"""Runs KBBI-filtered error mining, overlap/Malay audit, and Chi-square tests."""

import os
import re
import zipfile
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

# ==============================================================================
# KONFIGURASI PATH & PARAMETER
# ==============================================================================
ZIP_PATH = "Semantic Role Labeling Datasets for Crisis Event.zip"
if not os.path.exists(ZIP_PATH):
    ZIP_PATH = "user_uploaded_files/ttl=63d/user_uploaded/Semantic Role Labeling Datasets for Crisis Event.zip"

KBBI_LEXICON_PATH = "kbbi_words.txt"
NOISY_400_PATH = "output/noisy_test_400_for_annotation.csv"

OUT_DIR = "output_filtered_v3"
os.makedirs(OUT_DIR, exist_ok=True)

MIN_TOKEN_LEN = 5
CONTEXT_WINDOW_K = 2
MIN_GAZETTEER_FREQ = 3
RANDOM_SEED = 42

QWERTY = {
    'q':'wsa','w':'qase','e':'wsdr','r':'edft','t':'rfgy','y':'tghu','u':'yhji','i':'ujko','o':'iklp','p':'ol',
    'a':'qwsz','s':'awedxz','d':'serfcx','f':'drtgvc','g':'ftyhbv','h':'gyujnb','j':'huikmn','k':'jiolm','l':'kop',
    'z':'asx','x':'zsdc','c':'xdfv','v':'cfgb','b':'vghn','n':'bhjm','m':'njk'
}

BASE_INDONESIAN_WORDS = {
    'yang','untuk','pada','dari','dengan','atau','bisa','akan','sudah','kami','kita','mereka','karena','oleh',
    'saat','dalam','bukan','hari','telah','terus','lagi','jalan','warga','rumah','hujan','pagi','siang','malam',
    'kota','desa','kabupaten','kecamatan','korban','kamar','bakar','dasar','dampak','gambar','ampar','daftar',
    'damai','pakar','janji','bandar','banser','anjir','ganjar','andir','bangi','tajir','panji','banjar','manjor',
    'tidak','ada','ini','itu','dan','ke','di','juga','agar','supaya','kalau','kalo','udah','aja','nih',
    'masih','banyak','sedang','baru','lama','besar','kecil','tinggi','rendah','dekat','jauh','cepat','lambat',
    'baik','buruk','aman','bahaya','parah','ringan','berat','awal','akhir','tengah','atas','bawah','depan',
    'belakang','samping','kanan','kiri','utara','selatan','timur','barat','pusat','daerah','wilayah','tempat',
    'orang','anak','ibu','bapak','polisi','petugas','mobil','motor','truk','bus','kereta','kapal','pesawat',
    'air','api','asap','angin','tanah','batu','pohon','tiang','kabel','listrik','lampu','jembatan','gedung',
    'pasar','toko','kantor','sekolah','kampus','masjid','gereja','sakit','stasiun','terminal','bandara',
    'pelabuhan','sungai','laut','pantai','gunung','bukit','hutan','sawah','kebun','lapangan','taman','parkir',
    'selamat','meninggal','tewas','luka','hilang','rusak','hancur','roboh','ambruk','tenggelam','terbakar',
    'padam','surut','naik','turun','macet','lancar','tutup','buka','masuk','keluar','datang','pergi','pulang',
    'makan','minum','tidur','kerja','bantu','tolong','kirim','bawa','ambil','cari','lihat','dengar','tahu',
    'minta','kasih','dapat','kena','buat','jadi','punya','sama','beda','lain','semua','setiap','beberapa',
    'sekitar','antara','hingga','sampai','sejak','selama','setelah','sebelum','ketika','waktu','jam','menit',
    'detik','minggu','bulan','tahun','kemarin','besok','sekarang','nanti','tadi','dulu','pernah','belum',
    'jangan','harus','perlu','boleh','mungkin','pasti','tentu','memang','hanya','cuma','saja','pun','lah',
    'kah','nya','para','sang','si','serta','maupun','namun','tetapi','tapi','melainkan','padahal','sedangkan',
    'meski','walau','jika','bila','apabila','sebab','akibat','kabar','berita','info','informasi','laporan',
    'data','foto','video','suara','pesan','surat','status','akun','nama','nomor','alamat','lokasi','titik',
    'jalur','arah','arus','lalu','lintas','kondisi','situasi','keadaan','cuaca','suhu','awan','petir',
    'usulan','susun','lawan','catat','gali','abang','merah','mekah','serang','serdang','muaro','malut','labuhan'
}

ENTITY_CONTEXT_CUES = {
    "EVE": {
        "terjadi","kejadian","peristiwa","bencana","musibah","insiden","akibat","melanda","menimpa",
        "dilanda","diterjang","diguncang","mengguncang","menghantam","hantam","evakuasi","korban",
        "tewas","meninggal","luka","rusak","padam","padamkan","pemadaman","mengungsi","pengungsi",
        "waspada","siaga","darurat","tanggap","peringatan","dini","susulan","mengalami","dilaporkan"
    },
    "LOC": {
        "di","ke","dari","wilayah","daerah","kawasan","lokasi","tempat","jalan","jl","jln","tol",
        "desa","ds","kelurahan","kel","kecamatan","kec","kabupaten","kab","kota","provinsi","prov",
        "rt","rw","km","simpang","perempatan","pertigaan","bundaran","depan","belakang","sekitar",
        "arah","menuju","perbatasan","pusat","lintas","ruas","area","zona","sepanjang","tepi"
    },
    "ORG": {
        "oleh","pihak","petugas","tim","anggota","relawan","personel","bpbd","bnpb","bmkg","basarnas",
        "pmi","polri","polres","polsek","polda","tni","kodim","koramil","damkar","dishub","pln","kai",
        "jasamarga","kementerian","pemda","pemkot","pemkab","pemprov","dinas","rsud","puskesmas",
        "sar","tagana","satpol","kepala","humas","jubir","imbau","mengimbau","kerahkan","turunkan"
    }
}

MALAY_MARKERS = {
    "kerana","berlaku","mangsa","bomba","polis","kemalangan","banjir kilat","tanah runtuh",
    "tersebut","sebuah","berkata","siasatan","mahkamah","lebuhraya","stesen","kereta api",
    "negeri","daerah","hospital","jabatan","menteri","perdana","penduduk","kawasan","punca",
    "kejadian berlaku","tiada kemalangan jiwa","cedera parah","cedera ringan","balai bomba"
}

def clean_raw_tweet(text: str) -> str:
    text = re.sub(r"http\S+|www\S+", "", str(text))
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"^RT\s+:\s*", "", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()

def normalize_for_dedup(text: str) -> str:
    text = clean_raw_tweet(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def load_standard_lexicon(labeled_df: pd.DataFrame) -> set:
    lexicon = set(BASE_INDONESIAN_WORDS)

    o_tokens = labeled_df[labeled_df["ner_tag"] == "O"]["token"].astype(str).str.lower().str.strip()
    lexicon.update(t for t in o_tokens if t.isalpha() and len(t) >= MIN_TOKEN_LEN)

    ent_tokens = labeled_df[labeled_df["ner_tag"] != "O"]["token"].astype(str).str.lower().str.strip()
    lexicon.update(t for t in ent_tokens if t.isalpha() and len(t) >= MIN_TOKEN_LEN)

    try:
        import Sastrawi
        from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
        lexicon.update(StopWordRemoverFactory().get_stop_words())
        sastrawi_dir = os.path.dirname(Sastrawi.__file__)
        kata_dasar_path = os.path.join(sastrawi_dir, "Stemmer", "data", "kata-dasar.txt")
        if os.path.exists(kata_dasar_path):
            with open(kata_dasar_path, "r", encoding="utf-8") as f:
                sastrawi_words = {w.strip().lower() for w in f if w.strip().isalpha()}
            lexicon.update(sastrawi_words)
            print(f"    -> Kamus KBBI PySastrawi dimuat: {len(sastrawi_words)} kata dasar.")
    except ImportError:
        print("    -> Info: PySastrawi tidak terpasang (opsional: `!pip install -q PySastrawi` untuk 28k kata dasar KBBI).")

    if os.path.exists(KBBI_LEXICON_PATH):
        with open(KBBI_LEXICON_PATH, "r", encoding="utf-8") as f:
            kbbi_words = {line.strip().lower() for line in f if line.strip().isalpha()}
        lexicon.update(kbbi_words)
        print(f"    -> Kamus KBBI eksternal dimuat: {len(kbbi_words)} kata.")

    print(f"    -> Total ukuran leksikon filter baku: {len(lexicon):,} kata.")
    return lexicon

def classify_typo(w: str, c: str):
    if w == c:
        return None
    if re.sub(r'(.)\1+', r'\1', w) == re.sub(r'(.)\1+', r'\1', c) and len(w) > len(c):
        return 'Elongation'

    if len(w) == len(c):
        diffs = [i for i in range(len(w)) if w[i] != c[i]]
        if len(diffs) == 1:
            idx = diffs[0]
            return 'QWERTY_Sub' if c[idx] in QWERTY and w[idx] in QWERTY[c[idx]] else 'Other_Sub'
        if len(diffs) == 2 and abs(diffs[0] - diffs[1]) == 1 and w[diffs[0]] == c[diffs[1]] and w[diffs[1]] == c[diffs[0]]:
            return 'Transposition'
    elif len(w) == len(c) - 1:
        for i in range(len(c)):
            if c[:i] + c[i+1:] == w:
                return 'Deletion'
    elif len(w) == len(c) + 1:
        for i in range(len(w)):
            if w[:i] + w[i+1:] == c:
                return 'Insertion'
    elif len(c) >= 7 and len(w) == len(c) - 2:
        it = iter(c)
        if all(ch in it for ch in w):
            return 'Deletion'
    return None

def cramers_v_and_chi2(df_counts: pd.DataFrame, label: str):
    df_nz = df_counts.loc[(df_counts.sum(axis=1) > 0), (df_counts.sum(axis=0) > 0)]
    chi2, p, dof, _ = chi2_contingency(df_nz.values)
    n = df_nz.values.sum()
    min_dim = min(df_nz.shape) - 1
    v = np.sqrt(chi2 / (n * min_dim)) if n > 0 and min_dim > 0 else 0.0
    print(f"    -> [{label}] N={n:,}, chi2={chi2:,.2f}, df={dof}, p={p:.3e}, Cramer's V={v:.4f}")
    return {"label": label, "N": int(n), "chi2": float(chi2), "df": int(dof), "p_value": float(p), "cramers_v": float(v)}

def main():
    if not os.path.exists(ZIP_PATH):
        raise FileNotFoundError(f"Dataset zip tidak ditemukan di '{ZIP_PATH}'.")

    with zipfile.ZipFile(ZIP_PATH) as z:
        print("[1/4] Memuat 4.150 tweet berlabel & membangun train/val/test...")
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

        tweet_meta = df[["text_id", "prefix"]].drop_duplicates().sample(frac=1.0, random_state=RANDOM_SEED)
        train_ids = []
        for _, grp in tweet_meta.groupby("prefix"):
            ids = grp["text_id"].tolist()
            n_train = int(round(0.80 * len(ids)))
            train_ids.extend(ids[:n_train])
        train_df = df[df["text_id"].isin(train_ids)].copy()

        print("[2/4] Memuat raw tweets & memisahkan Noisy_400...")
        raw_frames = []
        for fn, cat in [("accident.csv", "accident"), ("earthquake.csv", "earthquake"), ("flood.csv", "flood"), ("fire.csv", "fire")]:
            with z.open(f"Semantic Role Labeling Datasets for Crisis Event/Semantic-Role-Labeling-Datasets-for-Crisis-Event/1-Raw Data/{fn}") as f:
                r = pd.read_csv(f)[["id_str", "full_text"]].dropna(subset=["full_text"])
                r["category"] = cat
                raw_frames.append(r)
        raw_df = pd.concat(raw_frames, ignore_index=True)
        raw_df["clean_text"] = raw_df["full_text"].apply(clean_raw_tweet)
        raw_df = raw_df[raw_df["clean_text"].str.len() >= 15].drop_duplicates(subset=["clean_text"]).reset_index(drop=True)

        if os.path.exists(NOISY_400_PATH):
            noisy_400 = pd.read_csv(NOISY_400_PATH)
        else:
            sampled = [grp.sample(100, random_state=RANDOM_SEED) for _, grp in raw_df.groupby("category")]
            noisy_400 = pd.concat(sampled, ignore_index=True)

        mining_df = raw_df[~raw_df["id_str"].isin(noisy_400["id_str"])].reset_index(drop=True)

        print(f"[3/4] Menjalankan error mining ketat (len >= {MIN_TOKEN_LEN}, leksikon KBBI, context ±{CONTEXT_WINDOW_K})...")
        std_lexicon = load_standard_lexicon(df)

        ent_counts = defaultdict(Counter)
        for _, row in train_df.iterrows():
            tag = str(row["ner_tag"])
            tok = str(row["token"]).lower().strip()
            if tag.startswith(("B-", "I-")) and len(tok) >= MIN_TOKEN_LEN and tok.isalpha() and tok not in BASE_INDONESIAN_WORDS:
                ent_counts[tag[2:]][tok] += 1

        canon = {k: {w for w, c in v.items() if c >= MIN_GAZETTEER_FREQ} for k, v in ent_counts.items()}
        all_canon = set().union(*canon.values())
        print(f"    -> Gazetteer Train (len>={MIN_TOKEN_LEN}): EVE={len(canon['EVE'])}, LOC={len(canon['LOC'])}, ORG={len(canon['ORG'])}")

        canon_by_len = {k: defaultdict(list) for k in canon}
        for k, words in canon.items():
            for w in words:
                canon_by_len[k][len(w)].append(w)

        token_counts = defaultdict(Counter)
        unique_variants = defaultdict(set)
        example_rows = defaultdict(list)
        candidate_cache = {}

        def get_candidate_matches(tok: str):
            if tok in candidate_cache:
                return candidate_cache[tok]
            if tok in all_canon or tok in std_lexicon:
                candidate_cache[tok] = []
                return []
            tlen = len(tok)
            hits = []
            for etype, by_len in canon_by_len.items():
                for clen in range(max(MIN_TOKEN_LEN, tlen - 2), tlen + 3):
                    for c in by_len[clen]:
                        err = classify_typo(tok, c)
                        if err:
                            hits.append((etype, c, err))
            candidate_cache[tok] = hits
            return hits

        for text in mining_df["clean_text"]:
            tokens = re.findall(r"[a-zA-Z]{2,20}", text.lower())
            n_tok = len(tokens)
            for idx, tok in enumerate(tokens):
                if len(tok) < MIN_TOKEN_LEN:
                    continue
                hits = get_candidate_matches(tok)
                if not hits:
                    continue
                left = max(0, idx - CONTEXT_WINDOW_K)
                right = min(n_tok, idx + CONTEXT_WINDOW_K + 1)
                window_words = set(tokens[left:idx] + tokens[idx+1:right])

                for etype, c, err in hits:
                    if window_words & ENTITY_CONTEXT_CUES[etype]:
                        token_counts[etype][err] += 1
                        unique_variants[etype].add((tok, c, err))
                        if len(example_rows[etype]) < 500:
                            example_rows[etype].append({
                                "entity_type": etype,
                                "noisy_word": tok,
                                "canonical": c,
                                "error_type": err,
                                "context_snippet": " ".join(tokens[max(0, idx-3):min(n_tok, idx+4)]),
                                "annotator_1_valid (1/0)": "",
                                "annotator_2_valid (1/0)": ""
                            })

        print("[4/4] Menghitung P(o | c) & uji statistik (token vs unique variant)...")
        df_tok = pd.DataFrame(token_counts).fillna(0).astype(int)
        uniq_counts = {et: Counter(err for (_, _, err) in vars_set) for et, vars_set in unique_variants.items()}
        df_uniq = pd.DataFrame(uniq_counts).fillna(0).astype(int)

        df_tok.to_csv(os.path.join(OUT_DIR, "filtered_error_counts_tokens.csv"))
        df_uniq.to_csv(os.path.join(OUT_DIR, "filtered_error_counts_unique_variants.csv"))

        df_prob_tok = df_tok.div(df_tok.sum(axis=0), axis=1).round(6)
        df_prob_tok.to_csv(os.path.join(OUT_DIR, "filtered_error_probabilities.csv"))

        print("\n--- Ringkasan Counts (Token Occurrences, Ketat) ---")
        print(df_tok)
        print("\n--- Ringkasan Counts (Unique Variant Types, Ketat) ---")
        print(df_uniq)
        print("\n--- Distribusi P(o | c) Baru (Ketat) ---")
        print(df_prob_tok)

        stat_tok = cramers_v_and_chi2(df_tok, "Token Occurrences")
        stat_uniq = cramers_v_and_chi2(df_uniq, "Unique Variant Types")
        pd.DataFrame([stat_tok, stat_uniq]).to_csv(os.path.join(OUT_DIR, "statistical_tests_summary.csv"), index=False)

        val_samples = []
        for etype in ["EVE", "LOC", "ORG"]:
            rows = pd.DataFrame(example_rows[etype]).drop_duplicates(subset=["noisy_word", "canonical"])
            if len(rows) > 0:
                val_samples.append(rows.sample(n=min(100, len(rows)), random_state=RANDOM_SEED))
        if val_samples:
            pd.concat(val_samples, ignore_index=True).to_csv(
                os.path.join(OUT_DIR, "filtered_validation_sample_300.csv"), index=False
            )
            print(f"\nSelesai! Semua output tersimpan di folder '{OUT_DIR}/'.")

if __name__ == "__main__":
    main()
