"""Quality-control helpers: Dice and a left/right orientation marker.

The L/R marker is the key safeguard against a silently flipped registration: a
small cube is placed in the patient's *right* frontal lobe before warping; after
warping into MNI it must still sit on the patient-right (LPS x < 0) side. A
high Dice with a flipped brain is a classic failure this catches.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def dice(a: np.ndarray, b: np.ndarray) -> float:
    """Dice overlap of two binary masks."""
    a, b = a > 0.5, b > 0.5
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else 0.0


def _lr_axis_is_lps(img: sitk.Image) -> bool:
    """True if index-x increases toward LPS +x, i.e. an LPS-ordered axial volume.

    `inject_lr_marker` seeds the marker at low index-x and calls it patient-right;
    that only holds when index-x runs patient-right -> left. A RAS-ordered NIfTI
    (direction[0, 0] ~ -1) would otherwise place the marker on the wrong side.
    """
    dxx = float(np.array(img.GetDirection()).reshape(3, 3)[0, 0])
    return dxx >= 0.9


def inject_lr_marker(brain_path: str | Path, mask_path: str | Path,
                     out_path: str | Path, cube: int = 5) -> dict:
    """Place a cube in the patient-right frontal lobe (native CT space).

    Assumes an LPS-oriented volume (the standard after IPP/IOP-aware reading),
    so low array-x is patient-right and low array-y is anterior.
    """
    img = sitk.ReadImage(str(brain_path))
    if not _lr_axis_is_lps(img):
        warnings.warn(
            "NCCT does not look LPS-ordered (index-x not increasing toward "
            "patient-left); the left/right flip check may be unreliable. Read the "
            "DICOM with IPP/IOP-aware orientation (LPS) for a dependable marker.",
            stacklevel=2)
    m = sitk.GetArrayFromImage(sitk.ReadImage(str(mask_path)))
    Z, Y, X = m.shape

    nz = np.argwhere(m > 0)
    if len(nz) == 0:
        raise ValueError("empty brain mask; cannot place L/R marker")
    cz, cy, cx = nz.mean(axis=0)
    span = nz.max(axis=0) - nz.min(axis=0)
    z = int(np.clip(cz + 0.15 * span[0], 0, Z - 1))   # slightly superior
    y = int(np.clip(cy - 0.20 * span[1], 0, Y - 1))   # anterior
    x = int(np.clip(cx - 0.25 * span[2], 0, X - 1))   # patient-right
    while not m[z, y, x] and (z, y, x) != (int(cz), int(cy), int(cx)):
        z, y, x = (z + int(cz)) // 2, (y + int(cy)) // 2, (x + int(cx)) // 2

    marker = np.zeros_like(m, dtype=np.uint8)
    h = cube // 2
    marker[max(0, z - h):z + h + 1,
           max(0, y - h):y + h + 1,
           max(0, x - h):x + h + 1] = 1

    out = sitk.GetImageFromArray(marker)
    out.CopyInformation(img)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(out, str(out_path))
    return {"marker_voxels": int(marker.sum()), "index_zyx": [z, y, x]}


def check_lr_marker(marker_in_mni_path: str | Path) -> dict:
    """Verify the warped marker still lands on patient-right (LPS x < 0)."""
    img = sitk.ReadImage(str(marker_in_mni_path))
    arr = sitk.GetArrayFromImage(img)
    nz = np.argwhere(arr > 0)
    if len(nz) == 0:
        return {"pass": False, "reason": "marker lost during warp", "lps_x": None}
    centroid_xyz = nz.mean(axis=0)[::-1]  # zyx -> xyz
    D = np.array(img.GetDirection()).reshape(3, 3)
    phys = D @ (centroid_xyz * np.array(img.GetSpacing())) + np.array(img.GetOrigin())
    lps_x = float(phys[0])
    ok = lps_x < 0
    return {"pass": bool(ok), "lps_x": lps_x,
            "reason": "patient-right OK" if ok else "FLIPPED to patient-left"}


def brain_dice_in_ref(warped_path: str | Path, ref_mask: np.ndarray) -> float:
    """Dice between a warped (intensity) brain's support and a reference mask."""
    arr = sitk.GetArrayFromImage(sitk.ReadImage(str(warped_path)))
    return dice((arr > 1e-3).astype(np.uint8), ref_mask)
