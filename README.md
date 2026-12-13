# vidruma

**Computer vision for coral cover and bleaching on Indian Ocean reefs.**

*Vidruma* (विद्रुम) is an old Sanskrit word for coral, roughly "the strange tree": something that looks like a plant but is an animal.

> Status: early setup (Phase 1). Nothing here is a validated scientific tool yet.

## Why

Coral cover in Lakshadweep (India) fell from about 37% in 1998 to about 19% in 2022, and the 2024 marine heatwave caused the worst bleaching on record across the Indian Ocean. Monitoring depends on experts annotating photoquadrats by hand, which is slow.

**Research question.** How well do coral models trained on global data (ReefNet, Coralscapes) transfer to under-represented Indian Ocean reefs? Can a lightweight model running offline on a field laptop give reliable estimates of coral cover and bleaching?

## Plan

1. Exploratory analysis of Coralscapes and ReefNet.
2. A polite, resumable crawler for public CoralNet sources from the Indian Ocean (Maldives, Chagos, Kenya, then Seychelles, Mauritius and Oman).
3. A baseline: evaluate the published Coralscapes SegFormer checkpoints, fine-tune a small SegFormer that fits in 4 GB of VRAM, and compute per-image % live coral, % bleached coral, % algae and % other.
4. A CLI that turns a folder of photoquadrats into a cover/bleaching CSV plus overlay images, running on CPU or a small GPU.

## Datasets and licences

| Dataset | Source | Licence |
|---|---|---|
| Coralscapes | [EPFL-ECEO/coralscapes](https://huggingface.co/datasets/EPFL-ECEO/coralscapes) | Apache-2.0 according to the Hugging Face metadata (to be confirmed against the dataset card and paper) |
| ReefNet | [ReefNet/ReefNet-1.0](https://huggingface.co/datasets/ReefNet/ReefNet-1.0) | CC-BY-NC-SA-4.0 (non-commercial, share-alike) |
| CoralNet sources | [coralnet.ucsd.edu](https://coralnet.ucsd.edu) | Set per source by each source's owners |

This repo contains **code only**. It does not redistribute images, annotations or model weights derived from non-commercial data. Data is stored outside git.

## Setup

Needs [uv](https://docs.astral.sh/uv/) and, for GPU use, an NVIDIA driver that supports CUDA 13.0 or later.

```bash
uv sync                          # Python 3.11 + pinned dependencies
uv run python scripts/check_gpu.py
uv run pytest
```

Training runs on Kaggle or Colab; every training script will have a matching notebook in `notebooks/`.

## Layout

```
configs/            YAML config per experiment
src/vidruma/
  data/             dataset loaders (Coralscapes, ReefNet, CoralNet, patches)
  models/           SegFormer and classifier wrappers
  train/            training entry points
  eval/             metrics and cover/bleaching estimation
scripts/            crawler, patch extraction, GPU check, power settings
notebooks/          EDA and baseline notebooks (Colab/Kaggle-ready)
tests/              small tests on tiny fixtures
```

## AI assistance

Parts of this codebase were developed with AI assistance (Claude Code). All code is reviewed by the maintainer.

## Privacy

This project does not collect any personal data. The CoralNet crawler sends a User-Agent with a contact address so that server admins can reach the maintainer.

## Licence

Code: [MIT](LICENSE). Datasets keep their own licences (see above).
