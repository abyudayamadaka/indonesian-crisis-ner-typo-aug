# Entity-Specific Typo Augmentation from Raw Tweets for Robust Indonesian Crisis Named Entity Recognition

Final Project — Statistical Machine Learning (SML C), Department of Statistics, Institut Teknologi Sepuluh Nopember (ITS), 2026.

## Overview
Transformer-based Named Entity Recognition (NER) models degrade sharply on noisy Indonesian crisis tweets. This repository implements a high-precision, entity-conditioned empirical noise modeling and data augmentation pipeline mined from 241,046 deduplicated unlabelled Indonesian crisis tweets using a KBBI lexicon filter (37,348 standard words), minimum token length (>= 5), and entity context cues (±2 tokens). We evaluate across four pretrained encoders (`IndoNLU`, `IndoLEM`, `IndoBERTweet`, `CANINE`) and a zero-shot baseline (`GLiNER multi-v2.1`) over three shared random seeds (`42`, `123`, `456`).

## Group 9 Members & Contribution Statement
| Name | NRP | Contributions |
| :--- | :--- | :--- |
| **Abyudaya Nafis Madaka** | 5003241027 | Problem formulation, KBBI/context-filtered error mining, WordPiece/CANINE/GLiNER training & evaluation, sensitivity & O-noise ablations, statistical testing, and manuscript drafting |
| **Faris Irsyad** | 5003241081 | Data preprocessing, leakage-free stratified splitting, `Noisy_400` & filtered-mining independent annotation, and baseline comparisons |
| **Muhammad Lutfi** | 5003241115 | `Noisy_400` & filtered-mining independent annotation, Cohen's kappa validation, event-held-out & qualitative error analysis, and GitHub documentation |

## Dataset Sources & Audit
- **Primary Corpus**: Ariyanto et al., *"Annotated data for semantic role labeling of crisis events in Indonesian Tweets,"* *Data in Brief*, vol. 61, p. 111688, 2025. DOI: [`10.1016/j.dib.2025.111688`](https://doi.org/10.1016/j.dib.2025.111688) ([PMC12164043](https://pmc.ncbi.nlm.nih.gov/articles/PMC12164043/)).
  - 4,150 manually labeled tweets (99,206 tokens; 0 internal normalized duplicates) -> split 80/10/10 (`3,320` train / `416` val / `414` clean test).
  - 269,652 unlabelled raw crisis tweets -> deduplicated to 241,446 unique tweets (`400` held-out `Noisy_400` test set + `241,046` noise-mining pool).
  - Data audit on `Noisy_400`: 3 exact overlaps with labeled set and 2 Malay-language tweets identified (`NoisyClean`, `N = 395`).
- *Note*: Raw dataset archives and trained model checkpoints are excluded to keep the repository lightweight.

## Repository Structure
```text
├── configs/
│   └── experiment_config.yaml               # Shared seeds, hyperparameters, and model identifiers
├── src/
│   ├── step1_filtered_mining_and_checks.py  # KBBI + context-cue error mining, overlap/Malay audit, chi2/Cramer's V
│   ├── run_gpu_revision_pipeline.py         # End-to-end IndoNLU, Event-Held-Out (Fire->NonFire), error breakdown & GLiNER
│   ├── run_cross_backbone_and_ablations.py  # IndoLEM, IndoBERTweet, CANINE, Normalize-First, and O-token perturbation
│   ├── run_hyperparameter_sensitivity.py    # Corruption rate (0.30-0.90) and copy count (k=1-3) sensitivity sweep
│   ├── run_step1_step2_pipeline.py          # V1 baseline mining script (retained for comparison)
│   ├── 02b_validate_and_kappa.py            # Two-annotator BIO alignment & Cohen's kappa
│   ├── 03_augment_data.py                   # Augmentation & NERQual stress-test generator
│   ├── 04_train_eval.py                     # Legacy multi-backbone trainer
│   ├── 05_extra_evals.py                    # Legacy extra evaluations
│   └── generate_charts.py                   # Figure generation from CSV logs
├── results/
│   ├── v3_filtered/                         # High-precision mining, validation, IndoNLU, Cross-Backbone, Event-Held-Out, Sensitivity & GLiNER CSVs
│   └── ...                                  # Initial unfiltered run logs & figures
├── requirements.txt
├── LICENSE
├── .gitignore
└── README.md
```

## Exact Reproduction Commands
1. **Install dependencies**:
```bash
pip install -r requirements.txt
```

2. **Run high-precision error mining, data audit & statistical tests**:
```bash
python src/step1_filtered_mining_and_checks.py
```

3. **Run IndoNLU training, Event-Held-Out transfer, and GLiNER baseline**:
```bash
python src/run_gpu_revision_pipeline.py --stages all
```

4. **Run Cross-Backbone (IndoLEM, IndoBERTweet, CANINE), Normalize-First, and O-Token Perturbation**:
```bash
python src/run_cross_backbone_and_ablations.py --task all --seeds 42 123 456
```

5. **Run Hyperparameter Sensitivity Sweep**:
```bash
python src/run_hyperparameter_sensitivity.py --seeds 42 123 456
```

## Key Results Summary (High-Precision `P(o | c)` v3, Mean ± SD across 3 Seeds)
- **Filtered Error Mining Precision (`N = 210` samples)**: `54.8%` strict two-annotator consensus (`EVE: 82.2%`, `ORG: 67.7%`, `LOC: 34.0%`), Cohen's $\kappa = 0.8734$.
- **Class-Dependence Chi-Square**: Token occurrences ($N=1,518$, $\chi^2=67.83$, $p=1.16	imes10^{-10}$, $V=0.1495$); Unique variants ($N=784$, $\chi^2=36.71$, $p=6.34	imes10^{-5}$, $V=0.1530$).

| Model / Condition | Clean (414) | Noisy_400 | NoisyClean (395) |
| :--- | :---: | :---: | :---: |
| IndoNLU — No Augmentation | **81.61 ± 0.94** | **56.05 ± 0.45** | **55.81 ± 0.50** |
| IndoNLU — Entity-Specific v3 | 79.81 ± 0.66 | 53.13 ± 1.78 | 52.88 ± 1.80 |
| IndoNLU — ES v3 + O-Noise (10%) | 80.19 ± 0.36 | 54.13 ± 0.74 | 53.89 ± 0.70 |
| CANINE — No Augmentation | 74.77 ± 1.24 | 49.30 ± 1.43 | 49.33 ± 1.43 |
| CANINE — Entity-Specific v3 | **77.97 ± 0.81** | **49.79 ± 0.63** | **49.46 ± 0.66** |
| GLiNER `multi-v2.1` (Zero-Shot) | 46.08 | 54.18 | 54.37 |

## License
This project is released under the [MIT License](LICENSE).
