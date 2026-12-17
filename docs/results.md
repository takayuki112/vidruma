# Results log

All numbers are measured on an RTX A500 Laptop GPU (4 GB). Inference uses fp16 and training uses bf16.

## Coralscapes test set (392 images, 5 unseen Red Sea sites)

| Model | Input | Test mIoU | Pixel acc. | Time per image | Peak VRAM | Notes |
|---|---|---|---|---|---|---|
| SegFormer B2 (EPFL-ECEO, published) | 1024x2048, 1024 windows | **55.35** | 81.4 | 0.60 s | 1.3 GB | paper: 54.68 |
| SegFormer B5 (EPFL-ECEO, published) | 1024x2048, 1024 windows | **58.21** | 83.0 | 1.04 s | 1.4 GB | paper: 57.80 |
| SegFormer B1 (ours, `configs/segformer_b1_coralscapes.yaml`) | 512x1024, 512 windows | **47.44** | 79.5 | **0.064 s** | 0.4 GB | 20k steps, 3.4 h local; best val mIoU 35.86 at step 19k |

Mean IoU per cover group (test):

| Group | B1 (ours) | B2 | B5 |
|---|---|---|---|
| live coral | 58.2 | 64.5 | 67.8 |
| bleached coral | 56.9 | 63.0 | 62.2 |
| dead coral | 18.3 | 22.7 | 30.9 |
| algae | 61.0 | 64.3 | 64.0 |
| other | 38.2 | 49.8 | 52.8 |

Takeaways:

* The half-resolution B1 is **9x faster than B2** and 8 mIoU behind it. On bleached coral it is 6 IoU behind.
* Dead coral is weak for every model (18-31 IoU). It is confused with hard substrate and rubble.
* Validation mIoU (35.9) is much lower than test mIoU (47.4). The validation split covers only 3 dive sites,
  so treat it as a noisy model-selection signal, not as an estimate of accuracy.

## Expert points on Indian Ocean reefs (CoralNet)

Models are compared with confirmed CoralNet point annotations at the labelled pixels
(`scripts/eval_points.py`, label mapping in `src/vidruma/eval/points.py`).

| Source | Photos | Points | Bleached share of coral (expert) |
|---|---|---|---|
| Chagos 2015 (6447) | 600 | 18,000 | 21.3% |
| Kenya 2024 (4963) | 900 | 27,000 | 64.8% |
| Mauritius (8436) | 344 | 10,320 | 23.7% |
| Oman 2024 (6625) | 260 | 7,800 | 0.1% |
| Seychelles (6712) | 273 | 8,190 | 0% (seagrass and sand, 86 coral points) |

Mapping choices that affect the numbers: "Healthy Tissue" is live coral; soft coral counts as coral;
crustose coralline algae is "other"; "Unknown" points (16% of Oman, 26% of Chagos and 27% of Kenya) are not scored.

### Models trained on Coralscapes only

| Source | Coral cover, expert | B1 / B2 / B5 | Bleached points found, B1 / B2 / B5 | Algae points found, B1 / B2 / B5 |
|---|---|---|---|---|
| Chagos | 63.4% | 51.6 / 55.8 / 57.6% | 22 / 12 / 23% | 23 / 19 / 7% |
| Kenya | 47.7% | 41.7 / 44.0 / 44.7% | 16 / 13 / 23% | 24 / 45 / 36% |
| Mauritius | 30.1% | 20.6 / 22.9 / 23.7% | 4 / 2 / 19% | 34 / 32 / 21% |
| Oman | 74.9% | 46.5 / 52.8 / 60.9% | (5 points only) | 16 / 18 / 10% |

Coral cover ranks photos well (per-photo r 0.62-0.89) but reads low. Bleaching is mostly missed and labelled live.

### Fine-tuning B1 on expert points

* **Kenya only:** `configs/b1_kenya_points.yaml`; **Kenya balanced:** live and bleached points get equal total weight.
* **Leave-one-out:** trained on the other three of Kenya, Chagos, Mauritius and Oman, and tested on the one left out
  (`configs/b1_leave_one_out.yaml`, `scripts/run_leave_one_out.sh`, about 17-19 min per run).

| Left-out source | Metric | B1 | Kenya balanced | Leave-one-out | Expert |
|---|---|---|---|---|---|
| Chagos | bleached points found | 22% | 77% | **68%** | |
| | live points called bleached | 1% | 19% | **12%** | |
| | bleached share of coral | 6.9% | 41.2% | **29.0%** | 21.3% |
| Mauritius | bleached points found | 4% | 75% | **70%** | |
| | live points called bleached | 1% | 30% | **21%** | |
| | bleached share of coral | 2.7% | 55.7% | **40.6%** | 23.7% |
| Oman | live points called bleached | 0% | 14% | **5%** | |
| | bleached share of coral | 0.0% | 19.2% | **6.2%** | 0.1% |
| Kenya | bleached points found | 16% | (trained on it) | **44%** | |
| | live points called bleached | 1% | (trained on it) | **3%** | |
| | bleached share of coral | 12.4% | (trained on it) | **31.6%** | 64.8% |

Change in live points called bleached, leave-one-out minus Kenya balanced, 95% bootstrap CI over sites or photos:
Chagos -7.0 points [-9.2, -4.9], Mauritius -9.4 [-12.6, -6.5], Oman -9.4 [-11.3, -7.7].

On Kenya reef areas kept out of training (203 photos), the Kenya-only model finds 90% of bleached points, against 26%
before. Mean bleached cover is 18.1% against the expert's 16.5%, and per-photo r is 0.93.

Takeaways:

* Labels from the same region work best. Labels from other regions help, but bleached share is still too high on
  Chagos, Mauritius and Oman and about half the true value on Kenya.
* More varied training reefs reduce false bleaching calls. Re-weighting the loss barely did.
* Soft coral is a common false alarm: 38% of live soft coral points on Mauritius and 15% on Oman are called bleached,
  against 14% and 2% of the other live coral points.
* Coralscapes validation mIoU did not drop (35.9 before, 36.3-37.7 after).

Limits: one annotator labelled Chagos, Kenya, Mauritius and Oman, so gains may partly be that person's labelling style.
Each configuration was run once with one seed. The left-out source is never used for training or checkpoint choice,
but the recipe was developed after seeing earlier results on these same sources.
