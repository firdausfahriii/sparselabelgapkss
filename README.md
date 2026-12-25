# The Sparse-Label Gap: Ordinal Multiple-Instance Learning of KSS Progression from Facial Video on UL-DD

Final project, Statistical Machine Learning, Department of Statistics, Institut Teknologi Sepuluh Nopember (ITS) - **Kelompok 9**.

Muhammad Fahri Firdaus · Arya Putra Bagus Tri Sulistyo · Al Faruq Dhiya Ridho · Rizki Okytriyani

![Pipeline](results/figures/fig1_pipeline.png)

## Summary
Self-reported sleepiness on the nine-level **Karolinska Sleepiness Scale (KSS)** is collected only every four minutes in the University of Louisiana Drowsiness Dataset (UL-DD), so most of the facial video has no label. Instead of copying ratings forward, we attach each rating to a **causal bag** of 24 one-second face clips from the four minutes before it, embed the clips with a **frozen MARLIN** encoder, and train an **ordinal multiple-instance learning (MIL)** model with a **CORAL** head and a **soft temporal trend penalty** between consecutive bags. Models are evaluated with **leave-one-subject-out (LOSO)** cross-validation on 15 participants (25 sessions, 250 ratings).

| Research question | Answer |
|---|---|
| **RQ1** How do KSS ratings change? | Slowly: 58.2% of consecutive ratings are unchanged and 97.8% move by at most one level; drivers differ strongly in their baseline. |
| **RQ2** Is causal ordinal MIL better than copy-forward labels? | No. MIL-mean MAE 1.75, MIL-attn 1.74, CopyForward 1.70, TrainMean 1.78 (no significant difference, Holm-corrected Wilcoxon). SessionTypeMean, which knows the session condition, reaches 1.21. MIL follows changes within a session better than CopyForward (within-session Spearman 0.36 vs 0.08; exploratory test, Holm p = 0.003). |
| **RQ3** What if ratings come every 8 or 12 min? | MAE barely changes (1.75 → 1.73 → 1.78), because the full-label model is already close to a constant predictor. |
| **RQ4** Does video help forecast the next rating? | No. Persistence (repeat the current rating) is best (MAE 0.47); adding video features makes forecasts worse (0.70). |

## Method
| Step | Method |
|---|---|
| Face detection | RetinaFace (ResNet-50), 4 keyframes per clip with linear box interpolation, 224 × 224 square crop |
| Clip features | MARLIN ViT-Base (`marlin_vit_base_ytf`), frozen, 768-d per 16-frame clip (≈1 s) |
| Bag | 24 clips from the 240 s before each KSS anchor (one clip per 10-s window) |
| Pooling | Mean pooling and attention-based MIL pooling |
| Output | CORAL ordinal head (shared weight, 8 thresholds), soft ordinal targets for half-point ratings |
| Regularization | Squared-hinge penalty on \|Δŷ\| > τ = 1 between consecutive bags, weight λ ∈ {0, 0.1, 1} |
| Training | AdamW (lr 1e-3, wd 1e-4), nested 3-fold CV for λ and epochs, 3 seeds |
| Evaluation | 15-fold LOSO; MAE, QWK, ±1 accuracy, Spearman, within-session Spearman; Wilcoxon signed-rank with Holm correction and 10,000-sample bootstrap CIs |

## Repository layout

```
notebooks/
  Final_Project_SML_Kelompok_9.ipynb   # full pipeline, Steps 0–8 (outputs cleared)
results/
  tables/                              # aggregated results (no raw labels, no video data)
  figures/                             # figures used in the paper (no face images)
requirements.txt
```

### Notebook steps

| Step | Content |
|---|---|
| 0–1 | Environment, Google Drive, configuration, dataset audit, label and video inventory |
| 2 | RQ1: KSS change between anchors, trend over time, inter-subject variation |
| 3A–3B | Video selection, temporal windowing and bag manifest |
| 3C | RetinaFace face detection (with checkpointing) |
| 3D | MARLIN embedding extraction |
| 4 | Bag tensors (250 × 24 × 768), masks and sparse-label scenarios |
| 5 | Model, losses, training, nested tuning, metrics, one-fold trial |
| 6 | LOSO experiments: RQ2 (models, ablation, baselines), RQ3 (sparse labels), RQ4 (forecasting) |
| 7 | Result tables, statistical tests and figures; 7E pixelated photo figures |
| 8 | Exploratory analyses (confusion matrix, bias, inner-validation curves, phase offsets, within-session test) |

## How to run

1. Request access to UL-DD on [Zenodo](https://zenodo.org/records/17978727) and accept its Data Usage Agreement.
2. Put the dataset in Google Drive and open the notebook in Google Colab with a **T4 GPU**.
3. Set `CFG["ROOT"]` (dataset folder) and `CFG["OUT_DIR"]` (output folder) in Step 0D.
4. Run the steps in order. Step 3C (≈20 min on T4) and 3D (≈30 min) save their results per session, so an interrupted run resumes where it stopped. Step 6 takes about 1 hour.

For RetinaFace on GPU, run once per new runtime and then restart the session:

```
!pip uninstall -y onnxruntime onnxruntime-gpu
!pip install -q --force-reinstall --no-deps onnxruntime-gpu
!pip install -q coloredlogs flatbuffers protobuf sympy
```

## Data and privacy

UL-DD is distributed under a restricted Data Usage Agreement. **This repository contains no videos, frames, face crops, embeddings or per-anchor KSS labels**, only code and aggregated results. Face images in the paper are pixelated so that no participant can be identified. To reproduce the results, request the dataset from its authors.

## Citation

If you use this code, please also cite the dataset:

> M. Bodaghi, M. Hosseini, R. Gottumukkala, R. T. Bhupatiraju, I. Ahmad, and M. Gabbouj, "A multimodal drowsiness dataset using video, biometric, and behavioral data," *Sci. Data*, vol. 13, Art. no. 506, 2026, doi: 10.1038/s41597-025-06540-1.

## Authors
Muhammad Fahri Firdaus,  Arya Putra Bagus Tri Sulistyo, Al Faruq Dhiya Ridho, Rizki Okytriyani
Department of Statistics, Institut Teknologi Sepuluh Nopember, Surabaya, Indonesia
