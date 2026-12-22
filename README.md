# Indonesian Crisis NER — Empirical Noise Mining & Controlled Evaluation (V4 Final)

Repository resmi untuk proyek akhir *Statistical Machine Learning* (Department of Statistics, Institut Teknologi Sepuluh Nopember, 2026):
**"Why Entity-Specific Typo Augmentation Fails on Indonesian Crisis Tweets: Empirical Noise Mining and Controlled Evaluation for Named Entity Recognition"**

- **Authors**: Abyudaya Nafis Madaka, Faris Irsyad, Muhammad Lutfi
- **Ethics Notice**: Sesuai ketentuan Twitter/X, repository ini **tidak mendistribusikan teks mentah tweet**; seluruh skrip, konfigurasi, notebook, grafik, dan output CSV/PKL agregat disediakan untuk reproduksibilitas penuh.

## Struktur Repository
- `paper/Final_Project_SML_Kelompok_9_V4_IEEE.docx` — Naskah final 7 halaman format 2-kolom IEEE Access (44/44 referensi tersitasi berurutan).
- `notebooks_clean/` — 5 notebook Colab bersih hasil audit dari 5 akun paralel (tanpa cell error/obsolete):
  1. `01_near_duplicate_audit.ipynb` — Audit near-duplicate vs pool 269.213 tweet.
  2. `02_indobert_step_matched_5seed.ipynb` — Kontrol step-matched 5-seed IndoBERT (`NoAug_5ep`, `NoAug_15ep_StepMat`, `EntitySpecific_k2`).
  3. `03_normfirst_strong_baseline.ipynb` — Baseline Normalize-First (Raw, Salsabila 2018, KBBI Edit-1).
  4. `04_canine_lr_tuning_18runs.ipynb` — Tuning LR CANINE-c 18 run (Akun A → B → C → D).
  5. `05_generate_figures_v4.ipynb` — Generasi 3 grafik publikasi V4 (PNG/PDF/SVG).
- `figures_v4/` — Grafik publikasi final (`fig1_pipeline_v4`, `fig2_diff_and_normfirst_v4`, `fig3_canine_and_poc_v4`).
- `results/`:
  - `*.csv` & `v3_filtered/` — Hasil eksperimen dasar, cross-backbone, GLiNER zero-shot, sensitivitas, dan event held-out.
  - `v4_final/` — Seluruh output eksperimen final V4 (`near_duplicate_audit.csv`, `step_matched_*.csv`, `preds_noisy_*.pkl`, `normfirst_strong_baseline.csv`, `canine_all_AKUN_{A,B,C,D}.csv`, `canine_lr_tuning_results.csv`, `filtered_validation_210_merged.csv`).
- `src/` — Seluruh skrip pipeline Python (`src/v4/` berisi `build_v4_ieee.py` dan `generate_figures_v4.py`).
- `configs/experiment_config.yaml`, `requirements.txt`, `LICENSE`, `.gitignore`.
