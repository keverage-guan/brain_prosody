# brain_prosody

Voxelwise encoding and decoding pipeline for prosodic features in naturalistic fMRI (Narratives dataset). See `paper/paper.pdf` for the full write-up.

---

## Repository layout

```
brain_prosody/
├── common_subjects.py        # Identify subjects who completed all four stories
├── common_subjects.txt       # Output: shared subject IDs
│
├── featurize/                # Feature extraction pipeline
│   ├── acoustics_annotation.py
│   ├── arpabet_to_ipa.py
│   ├── build_tr_features_csv.py
│   ├── feature_summary.py
│   ├── make_textgrid.py
│   ├── sentence_stress_annotation.py
│   ├── word_stress_annotation.py
│   └── (AuToBI / pytobi scripts)
│
├── project/                  # Core analysis pipeline
│   ├── main.py               # Entry point — all tasks run from here
│   ├── models.py             # SRM, ridge encoding, variance partitioning, decoding
│   ├── parcellation.py       # Atlas loading, parcel aggregation, permutation tests
│   ├── utils.py              # Data loading and preprocessing
│   ├── constants.py          # Story names, feature groups, paths
│   ├── count_tones.py        # Tone distribution diagnostics
│   ├── parcel_results.py     # Parcellation result summaries and plots
│   ├── viz.py                # SRM and encoding visualizations
│   └── unit_tests.py         # Synthetic-data unit tests
│
├── SPM/                      # Probabilistic language network mask
├── parcel_data/              # Schaefer parcellation atlases
└── paper/
    ├── paper.ipynb
    └── paper.pdf
```

---

## Feature extraction (`featurize/`)

Run in order to produce per-TR feature CSVs from raw BIDS audio/fMRI data.

```bash
python featurize/make_textgrid.py               # Praat TextGrids from Gentle alignment
python featurize/feature_summary.py             # Interpolate timings; add lexical stress
python featurize/word_stress_annotation.py      # Per-word stress labels
python featurize/sentence_stress_annotation.py  # Sentence-level stress (WhiStress)
python featurize/acoustics_annotation.py        # F0 + RMS per TR
python featurize/arpabet_to_ipa.py              # Phonological feature vectors
# Run AuToBI scripts for pitch accent / boundary tone labels
python featurize/build_tr_features_csv.py       # Assemble unified per-story CSVs
```

---

## Subject selection

```bash
python common_subjects.py
```

Writes the IDs of subjects who completed all four stories to `common_subjects.txt`.

---

## Analysis pipeline (`project/main.py`)

| Flag | Description |
|---|---|
| `--task` | `srm`, `encoding`, `parcellation`, `srm_encoding`, `tone_decoding`, `prosodic_contrast` |
| `--k` | SRM components (omit or 0 for voxel space) |
| `--n_sub` | Number of subjects (default: 10) |
| `--residualize` | Regress acoustic features out of brain data before fitting |
| `--n_rois` | Schaefer resolution: 100–1000 (default: 100) |
| `--pooled` | Pool all contour pairs into one contrast (`prosodic_contrast` only) |

### Tasks

**`srm`** — SRM cross-validation; reports mean ISC on a held-out story.

**`encoding`** — Ridge encoding from lagged PCA features to voxel activity, with variance partitioning across feature groups.

**`parcellation`** — Aggregates encoding results into Schaefer parcels with permutation testing. Requires `encoding` to have been run first.

**`srm_encoding`** — Fits SRM then characterizes each shared dimension by feature group.

**`tone_decoding`** — Decodes ToBI tone categories from BOLD; evaluates AUROC/AUPRC against permutation baselines.

**`prosodic_contrast`** — Tests whether the brain distinguishes phrase accents from boundary tones matched in pitch contour.

Passing `--k` with `encoding`, `parcellation`, `tone_decoding`, or `prosodic_contrast` first denoises brain data via SRM reconstruction (`W @ Wᵀ`) before running the task in voxel space.

---

## Results

All outputs are written to `project/results/{task}/`. Run `parcel_results.py` and `viz.py` to generate figures and summary tables.

---

## Testing

```bash
python project/unit_tests.py
```