"""Generate the Colab/Kaggle-ready notebooks that are not hand-edited (run: uv run python tools/make_notebooks.py)."""
import nbformat as nbf

SETUP = '''# Setup: works locally (uv env), on Colab and on Kaggle (enable GPU + Internet in Kaggle settings).
import os, sys, subprocess, pathlib
IN_CLOUD = "google.colab" in sys.modules or os.path.exists("/kaggle")
if IN_CLOUD:
    if not pathlib.Path("vidruma").exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/takayuki112/vidruma"], check=True)
    os.chdir("vidruma")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", "."], check=True)
else:
    os.chdir(pathlib.Path.cwd().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd())
print("working dir:", os.getcwd())'''


def build(path, cells):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["accelerator"] = "GPU"
    for kind, src in cells:
        nb.cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
    nbf.write(nb, path)


TRAIN = [
    ("md", """# 03 · Fine-tune SegFormer B1 on Coralscapes

This trains `nvidia/mit-b1` on [Coralscapes](https://huggingface.co/datasets/EPFL-ECEO/coralscapes) (Apache-2.0) at half resolution (512×1024 images, 512×512 crops), with an effective batch of 8 and bf16/fp16 mixed precision. It uses about 1.1 GB of VRAM.

* **Kaggle:** turn on *Accelerator → GPU* and *Internet*, then *Run all*. The data (about 5.9 GB) comes straight from Hugging Face.
* **Colab:** *Runtime → Change runtime type → GPU*, then run all.
* **Locally:** `uv run python -m vidruma.train.train_seg --config configs/segformer_b1_coralscapes.yaml`

On an RTX A500 the full 20k steps take about 3.2 h. The best checkpoint (validation mIoU) is saved to `outputs/train/segformer_b1_coralscapes/best/`."""),
    ("code", SETUP),
    ("code", '''import torch, subprocess, sys
print(torch.__version__, torch.cuda.is_available() and torch.cuda.get_device_name(0))
DATA = "hf" if IN_CLOUD else "local"
MAX_STEPS = int(os.environ.get("MAX_STEPS", 20000))  # e.g. MAX_STEPS=300 for a quick smoke test
cmd = [sys.executable, "-m", "vidruma.train.train_seg", "--config", "configs/segformer_b1_coralscapes.yaml",
       "--data", DATA, "--max-steps", str(MAX_STEPS)]
print(" ".join(cmd))
subprocess.run(cmd, check=True)'''),
    ("md", "## Training curve"),
    ("code", '''import pandas as pd, matplotlib.pyplot as plt
log = pd.read_csv("outputs/train/segformer_b1_coralscapes/log.csv")
fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
log.dropna(subset=["loss"]).plot(x="step", y="loss", ax=ax[0], legend=False, title="train loss")
log.dropna(subset=["val_miou"]).plot(x="step", y="val_miou", ax=ax[1], marker="o", legend=False, title="val mIoU")
plt.tight_layout(); plt.show()'''),
    ("md", "## Test-set evaluation (same protocol as the published B2/B5 numbers, at half resolution)"),
    ("code", '''from pathlib import Path
if IN_CLOUD and not Path("data/coralscapes/data").exists():
    from huggingface_hub import snapshot_download
    snapshot_download("EPFL-ECEO/coralscapes", repo_type="dataset", local_dir="data/coralscapes")
subprocess.run([sys.executable, "scripts/eval_coralscapes.py", "outputs/train/segformer_b1_coralscapes/best",
                "--split", "test", "--short-side", "512", "--crop", "512"], check=True)'''),
    ("md", """## Save the checkpoint

On Kaggle, `outputs/` is kept as the notebook's output when you *Save Version*. On Colab, copy `outputs/train/segformer_b1_coralscapes/best` to Drive.

The weights derive from Coralscapes (Apache-2.0) and are fine to share, unlike models trained on ReefNet (CC-BY-NC-SA)."""),
]

if __name__ == "__main__":
    build("notebooks/03_train_segformer.ipynb", TRAIN)
