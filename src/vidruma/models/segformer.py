"""SegFormer wrapper: load Hugging Face checkpoints and run sliding-window inference.

Published Coralscapes checkpoints (Apache-2.0):
  EPFL-ECEO/segformer-b2-finetuned-coralscapes-1024-1024  (paper test mIoU 54.68)
  EPFL-ECEO/segformer-b5-finetuned-coralscapes-1024-1024  (paper test mIoU 57.80)
Their evaluation protocol: ImageNet normalisation, non-overlapping 1024x1024 windows.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import SegformerForSemanticSegmentation

CHECKPOINTS = {
    "b2": "EPFL-ECEO/segformer-b2-finetuned-coralscapes-1024-1024",
    "b5": "EPFL-ECEO/segformer-b5-finetuned-coralscapes-1024-1024",
}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load(name_or_path: str, device: str | None = None, fp16: bool = True) -> SegformerForSemanticSegmentation:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = SegformerForSemanticSegmentation.from_pretrained(CHECKPOINTS.get(name_or_path, name_or_path))
    model.eval().to(device)
    if fp16 and device == "cuda":
        model.half()
    return model


def _windows(size: int, crop: int, overlap: bool) -> list[int]:
    if size <= crop:
        return [0]
    if not overlap:  # non-overlapping tiles; the last one is shifted back to fit
        starts = list(range(0, size - crop + 1, crop))
        return starts if starts[-1] + crop == size else starts + [size - crop]
    n = int(np.round(1.5 * size / crop))
    return [round(i * (size - crop) / (n - 1)) for i in range(n)]


@torch.inference_mode()
def predict(model, image: Image.Image, *, short_side: int | None = 1024, crop: int = 1024,
            overlap: bool = False) -> np.ndarray:
    """Return a uint8 class-id mask at the input image's resolution.

    The image is resized so its short side is ``short_side`` (None keeps it), tiled into
    ``crop`` windows, and the averaged logits are upsampled back to full size.
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    w0, h0 = image.size
    if short_side:
        s = short_side / min(w0, h0)
        image = image.resize((round(w0 * s), round(h0 * s)), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(image.convert("RGB"))).permute(2, 0, 1)[None].float() / 255
    x = ((x - MEAN) / STD).to(device, dtype)
    _, _, h, w = x.shape
    ch, cw = min(crop, h), min(crop, w)
    n_cls = model.config.num_labels
    logits = torch.zeros((1, n_cls, h, w), device=device, dtype=torch.float32)
    count = torch.zeros((1, 1, h, w), device=device, dtype=torch.float32)
    for y in _windows(h, ch, overlap):
        for xx in _windows(w, cw, overlap):
            out = model(pixel_values=x[:, :, y:y + ch, xx:xx + cw]).logits.float()
            logits[:, :, y:y + ch, xx:xx + cw] += F.interpolate(out, size=(ch, cw), mode="bilinear",
                                                                 align_corners=False)
            count[:, :, y:y + ch, xx:xx + cw] += 1
    logits /= count
    if (h, w) != (h0, w0):
        logits = F.interpolate(logits, size=(h0, w0), mode="bilinear", align_corners=False)
    return logits.argmax(1)[0].to(torch.uint8).cpu().numpy()
