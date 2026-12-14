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

## Chagos 2015 (CoralNet source 6447), 20 sample images, B2

No ground truth yet (needs the CoralNet annotation export). Mean over 18 usable images: live coral 23.5%,
bleached 0.25%, dead 0.8%, algae 18.6%, other 56.8%. B5 gives algae 1.8% on the same images, so algae
vs. bare substrate is ambiguous on these photos. Speed: 0.57 s per image on the GPU and 14.4 s on the CPU.
