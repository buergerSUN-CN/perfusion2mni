"""CT skull-stripping by HU thresholding.

antspynet/SynthStrip have no readily-available CT brain-extraction model, so we
use a classical, fully deterministic Hounsfield-unit approach:

  1. HU window (-10..80): keeps the soft-tissue / parenchyma range, excluding
     air (< -500) and bone (> 200). Acute blood (~50-80 HU) is left in — it is
     intracranial and does not affect the strip.
  2. Per-slice opening + largest 2D component: severs orbital / sphenoid leaks
     without merging structures across slices.
  3. Largest 3D component, hole-fill, closing: recover cortex, fill ventricles.

No deep-learning weights, no GPU — works anywhere SimpleITK + SciPy run.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage


def brain_mask_hu(ct: np.ndarray, hu_low: int = -10, hu_high: int = 80,
                  min_brain_voxels: int = 100_000) -> np.ndarray:
    """Return a binary brain mask (uint8, z-y-x) from a CT HU volume."""
    raw = ((ct > hu_low) & (ct < hu_high)).astype(np.uint8)

    # per-slice opening: break orbit-to-brain bridges through skull-base foramina
    opened = np.stack([ndimage.binary_opening(s, iterations=3) for s in raw])

    # per-slice largest component: drop facial / orbital soft tissue
    slc = np.zeros_like(opened)
    for z in range(opened.shape[0]):
        lbl, n = ndimage.label(opened[z])
        if n == 0:
            continue
        sizes = ndimage.sum(opened[z], lbl, range(1, n + 1))
        if sizes.max() < 100:
            continue
        slc[z] = (lbl == int(np.argmax(sizes)) + 1)

    mask = _largest_cc(slc)
    mask = np.stack([ndimage.binary_fill_holes(s) for s in mask]).astype(np.uint8)
    mask = ndimage.binary_closing(mask, iterations=3).astype(np.uint8)
    mask = _largest_cc(mask)

    n_vox = int(mask.sum())
    if n_vox < min_brain_voxels:
        raise RuntimeError(
            f"brain mask too small ({n_vox} < {min_brain_voxels} vox); "
            "check the CT is in Hounsfield units and axially oriented")
    return mask


def _largest_cc(binary: np.ndarray) -> np.ndarray:
    lbl, n = ndimage.label(binary)
    if n == 0:
        return binary.astype(np.uint8)
    sizes = ndimage.sum(binary, lbl, range(1, n + 1))
    return (lbl == int(np.argmax(sizes)) + 1).astype(np.uint8)


def strip_ct(ct_path: str | Path, brain_path: str | Path | None = None,
             mask_path: str | Path | None = None,
             hu_low: int = -10, hu_high: int = 80,
             min_brain_voxels: int = 100_000) -> dict:
    """Skull-strip a CT volume, writing the masked brain and binary mask.

    Geometry (spacing / origin / direction) is preserved on every output.
    Returns a small dict with the mask volume in mL.
    """
    img = sitk.ReadImage(str(ct_path))
    arr = sitk.GetArrayFromImage(img).astype(np.float32)
    mask = brain_mask_hu(arr, hu_low, hu_high, min_brain_voxels)

    if brain_path is not None:
        _write_like(arr * mask, img, brain_path)
    if mask_path is not None:
        _write_like(mask, img, mask_path)

    voxel_ml = float(np.prod(img.GetSpacing())) / 1000.0
    return {"mask_voxels": int(mask.sum()),
            "mask_volume_mL": round(int(mask.sum()) * voxel_ml, 1),
            "hu_window": [hu_low, hu_high]}


def _write_like(arr: np.ndarray, ref: sitk.Image, out_path: str | Path) -> None:
    out = sitk.GetImageFromArray(arr)
    out.CopyInformation(ref)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(out, str(out_path))
