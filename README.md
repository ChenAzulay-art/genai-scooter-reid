# Same Rider, New Camera

**GenAI-generated identities for cross-camera re-identification of e-scooter riders**

Course project · Deep Models for Generative AI · HIT – Holon Institute of Technology

> **Status:** interim report (week 9). Data generation, real test set, baseline, five experiments and error analysis are done. Next steps are listed in [Plan](#11-plan-until-the-final-presentation).

---

## 1. Project motivation

E-scooter riders move through streets covered by many traffic cameras. Traffic-safety analysts and city mobility teams sometimes need to find the same rider again in a different camera, for example after a crash or a hit-and-run, or when studying riding routes.

The need is growing: the U.S. Consumer Product Safety Commission reported that micromobility injuries rose 21% in 2022, and e-scooter injuries alone rose 22% (CPSC, October 2023).

Today this is done by watching hours of footage by hand, or with ReID models trained on pedestrians, cars or motorcycles, never on e-scooter riders.

## 2. Problem statement

Given a crop of an e-scooter rider from one camera, rank crops from other cameras so that **the same rider on the same scooter comes first**. The ReID model is trained **only on synthetic identities**, built from photos that show each rider once, with **no manual identity labels**.

Why it is hard:

- **No license plate.** A rider can only be matched by appearance: clothes, helmet, scooter color and shape.
- **A two-part identity.** Same rider + same scooter = same ID.
- **No training data.** Public e-scooter datasets mark where riders are, but none show the same rider in several cameras with identity labels.

**Novelty.** Prior work re-identifies rider + vehicle pairs only with manual labels (BPReID for bicycles, MoRe for motorcycles), and uses diffusion-generated ReID data only for pedestrians (DiVE). We build rider + scooter identities without labels, compare copy-paste with diffusion harmonization under identical training, and test on real e-scooter cameras.

## 3. Pipeline

```mermaid
flowchart LR
    A[Gilroy photos<br/>one photo per rider] --> B[YOLO-World<br/>detect rider + scooter]
    B --> C[SAM 2.1<br/>cut out rider + scooter]
    D[SDXL-Turbo<br/>60 empty streets] --> E
    C --> E[Copy-paste into<br/>15 streets per rider<br/>= E3]
    E --> F[SDXL Inpainting<br/>edges + shadow only<br/>= E4]
    F --> G[DINOv2 identity check]
    G --> H[Fine-tune ResNet-50<br/>ReID strong baseline]
    H --> I[Test on real<br/>IUPUI-CSRC cameras]
```

![Source, copy-paste (E3) and diffusion (E4) examples](visuals/examples_source_E3_E4.jpg)

## 4. Datasets

| Dataset | Contents | Role | Status |
|---|---|---|---|
| E-scooter riders, Gilroy et al. (2022) | 543 rider images from 75 base photos → 68 riders → **52 kept** | Training sources | Used |
| IUPUI-CSRC (2021) | 10,453 rider crops, 74 clips, 6 car-mounted cameras | **Real test set** | Used |
| ScooterDet (2024) | 2,013 images, 0 ridden scooters | Planned source | Dropped |
| MicroVision (2026) | 8,000+ images incl. e-scooter riders, Gothenburg | More training sources | Access requested |
| UCF-VRU (2025) | 8 intersection cameras | Second real test | Access requested |
| MoRe (2021) | 3,827 motorbike + rider IDs, 10 cameras | Extra transfer test | Access requested |

**Real test set (notebook 01).** Crops were grouped into tracklets (DINOv2 + Hungarian matching), clustered into identities with a cannot-link rule (same frame = different riders), and every tracklet was reviewed by hand. Overlapping clips gave 16% duplicate crops, which were removed.
Result: **70 riders seen in 2+ cameras, 1,829 crops, 182 queries (one per rider per camera), 1,647 gallery**. Nine riders wear the same uniform; for their queries the other uniform riders are ignored.

**Synthetic training set (notebook 02).** 52 riders × 15 streets = **780 images per experiment**. Identity similarity to the source (DINOv2, rider pixels on grey): E3 0.984, E4 0.967; 100% passed the 0.80 threshold.

### EDA of the test set

![EDA](visuals/eda_test_set.png)

- Most riders appear in only 2 cameras → few true matches per query, so we report mAP next to Rank-1/Rank-5.
- Night is 11% of crops (209 of 1,829) → scored as its own group.
- Crops per camera are balanced (238–360); crops per rider range from 7 to 51 (median 22).

**The test set is used only for final scoring.** All training settings were fixed in advance; nothing was tuned on it.

## 5. Data generation methods

| Method | What it does | Used in |
|---|---|---|
| Standard augmentation | Resize, flip, pad + crop, color jitter, random erasing | All trained runs |
| Copy-paste | Rider + scooter cut-out pasted into a generated street, with a matched scale and position | E3, E5 |
| Diffusion harmonization | SDXL Inpainting repaints only a band **outside** the rider plus a shadow; rider pixels are pasted back unchanged | E4, E5 |
| Identity filter | DINOv2 similarity of rider pixels to the source; keep ≥ 0.80. E3 and E4 use the same scenes (kept in both) | All synthetic sets |

Quality checks that changed the data: the first diffusion version repainted ~34% of rider pixels (band moved outside the rider); 14 cut-outs kept background pieces and 2 had hidden legs, so 16 riders were left out (see `visuals/cutouts_sheet.jpg`).

## 6. Models

| Step | Model | Training |
|---|---|---|
| Detect | YOLO-World v2-S (classes: person, electric scooter, kick scooter) | Zero-shot |
| Segment | SAM 2.1-B, box prompt; person and scooter segmented separately, then joined | Zero-shot |
| Backgrounds | SDXL-Turbo, 60 streets (sun, cloud, rain, sunset, night) | Frozen |
| Harmonize | SDXL 1.0 Inpainting | Frozen |
| Identity check | DINOv2-small | Frozen |
| **Re-identify** | **ResNet-50 (ImageNet)**, last stride 1, BNNeck | **Fine-tuned** |

## 7. Training

| Setting | Value |
|---|---|
| Losses | Cross-entropy with label smoothing 0.1 + batch-hard triplet (margin 0.3) |
| Optimizer | Adam, lr 3.5e-4, weight decay 5e-4, OneCycle schedule |
| Batches | P × K = 16 riders × 4 images |
| Input | 256 × 128 |
| Steps | 1,500 for every experiment (fair comparison) |
| Seeds | 3 per experiment; mean ± std reported |
| Test features | BNNeck output, averaged with the flipped image, L2-normalized |
| Compute | Google Colab, T4 GPU (~5 min per run) |

## 8. Metrics

Rank-1, Rank-5 and mAP on the real test set. Query and gallery always come from **different cameras** (same-camera matches of the same rider are ignored).

## 9. Results

| Exp. | Training data | Images | Rank-1 | Rank-5 | mAP |
|---|---|---|---|---|---|
| E1 | None: frozen ImageNet ResNet-50 | – | 30.2 | 45.6 | 17.3 |
| E2 | Source photos + augmentation | 52 | 27.5 ± 1.5 | 48.0 ± 3.7 | 20.6 ± 0.8 |
| E3 | + copy-paste scenes | 832 | 35.9 ± 1.9 | 55.1 ± 1.8 | 23.0 ± 1.4 |
| E4 | + diffusion-harmonized scenes | 832 | 37.0 ± 1.1 | 54.6 ± 1.1 | 23.0 ± 1.2 |
| E5 | + both | 1,612 | **37.9 ± 4.3** | **56.6 ± 6.2** | **24.1 ± 1.8** |
| Ref | Frozen CLIP ViT-B/32 (notebook 01) | – | 41.2 | 67.0 | 21.9 |

![Results](visuals/results_bars.png)

**Findings so far**

- New scenes help: E3–E5 beat E2 by 8–10 Rank-1 points in every seed.
- Diffusion adds nothing over copy-paste yet: E4 = E3 in mAP (23.0).
- Frozen CLIP has higher Rank-1 but lower mAP than our trained models.

## 10. Error analysis (E5, seed 0)

![Error groups](visuals/E5_error_groups.png)

| Group | Rank-1 |
|---|---|
| Day (160 queries) | 38.1 |
| Night (22 queries) | 18.2 |
| Cameras 1–6 | 39.1 / 30.3 / 50.0 / 20.7 / 32.4 / 40.7 |

117 of 182 queries are wrong at Rank-1. Each error is put in one cause, by rule in this order: night clip → wrong rider from the same clip → same camera as the query → other.

| Cause | Share | Why | Planned fix |
|---|---|---|---|
| Similar-looking rider | 32% | 52 training riders are too few to learn fine details | More identities; stronger backbone |
| Riders filmed together | 30% | Training never shows two riders in one scene | Paste 2+ riders per scene (hard negatives) |
| Same camera view | 22% | Background and viewpoint outweigh the rider | More varied scenes; background masking |
| Night image | 15% | Riders always keep their daytime lighting | Relight the rider for night scenes |

Examples: `visuals/E5_success_example.jpg` (correct match across cameras) and `visuals/E5_failures.jpg` (query · wrong top-1 · correct match).

## 11. Plan until the final presentation

| Step | Owner | Due | Expected outcome | Risk → fallback |
|---|---|---|---|---|
| More identities (MicroVision) | Chen | Week 10 | Hundreds of identities | No access → more Gilroy photos; generated riders |
| Stronger backbone (TransReID, CLIP fine-tuned) | Shir | Week 11 | Best model for final results | Too slow on T4 → smaller ViT or light head on CLIP |
| Error-driven ablations (2+ riders per scene, night relighting, 5/15/30 scenes) | Chen | Weeks 11–12 | Which part of the data helps | No gain → report as a finding |
| Test-set robustness (night and crowded scenes, UCF-VRU) | Shir | Week 12 | Trusted labels; second real test | No UCF access → day/night and per-camera only |
| Final presentation + GitHub repository | Both | Week 13 | Final slides; repo at semester end + 2 weeks | Freeze experiments at week 12 |

## 12. Repository structure

```
├── slides/                 # Proposal.pptx/.pdf (week 5), Interim_Report.pptx/.pdf (week 9)
├── code/notebooks/
│   ├── 01_iupui_test_set_and_baseline.ipynb   # real test set + frozen baselines (E1, CLIP, DINOv2)
│   ├── 02_gilroy_synthetic_generation.ipynb   # detect, segment, backgrounds, E3/E4, identity check
│   └── 03_reid_training_E1_E5.ipynb           # ReID training, evaluation, error analysis
├── data/
│   ├── iupui/              # test split, reviewed tracklets, crop → identity labels (CSV)
│   └── synthetic/          # metadata CSVs, the 60 generated backgrounds, E3/E4 samples
├── results/                # per-run results, tables, loss curves, per-group results (CSV)
├── visuals/                # figures used in the slides and this README
└── README.md
```

## 13. How to run

1. Download the Gilroy and IUPUI-CSRC datasets from their authors, zip them as `gilroy_sources.zip` and `iupui_riders.zip`, and place them in `MyDrive/genai-scooter-reid/` on Google Drive.
2. Open the notebooks in Google Colab with a **T4 GPU** and run them in order: 01 → 02 → 03. Each notebook finds its inputs in Drive and writes to `outputs/`.
3. Notebook 03 skips finished runs, so it can be restarted after a disconnect.

Third-party images are **not** redistributed here. `data/` holds only our own metadata, our generated backgrounds and a few synthetic samples; each source dataset keeps its own license.

## 14. Team

- Chen Azulay
- Shir Zehavi

---

### References

1. Yuan, Zhang, Wang. *Bike-Person Re-Identification: A Benchmark and a Comprehensive Evaluation.* IEEE Access, 2018.
2. Figueiredo et al. *MoRe: A Large-Scale Motorcycle Re-Identification Dataset.* WACV 2021.
3. He et al. *TransReID: Transformer-based Object Re-Identification.* ICCV 2021.
4. Dai, Lu, Li. *Diffusion-based Synthetic Data Generation for Visible-Infrared Person Re-Identification.* AAAI 2025.
5. Luo et al. *Bag of Tricks and a Strong Baseline for Deep Person Re-Identification.* CVPR Workshops 2019.
6. Rasch, Pai. *MicroVision: An Open Dataset and Benchmark Models for Detecting VRUs and Micromobility Vehicles.* 2026.
7. Chen et al. *Performance Evaluation of Real-Time Object Detection for Electric Scooters* (ScooterDet). arXiv:2405.03039, 2024.
8. Gilroy et al. *E-Scooter Rider Detection and Classification in Dense Urban Environments.* Results in Engineering, 2022.
9. Apurv et al. *Detection of E-scooter Riders in Naturalistic Scenes* (IUPUI-CSRC). arXiv:2111.14060, 2021.
10. *VRU-CIPI: Crossing Intention Prediction at Intersections* (UCF-VRU dataset). arXiv:2505.09935, 2025.
11. Cheng et al. *YOLO-World: Real-Time Open-Vocabulary Object Detection.* CVPR 2024.
12. Ravi et al. *SAM 2: Segment Anything in Images and Videos.* 2024.
13. U.S. CPSC. *Micromobility Products-Related Deaths, Injuries, and Hazard Patterns.* October 2023.
