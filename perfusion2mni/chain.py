"""Compose the two stages and warp a lesion mask CTP -> NCCT -> MNI.

A single apply_transforms with all three transforms at once gave wrong z for
some cases; materialising the NCCT-space intermediate avoids that. Masks use
`genericLabel` interpolation so discrete labels survive.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import ants


def warp_mask_to_mni(mask_path: str | Path, out_path: str | Path,
                     ctp_to_ncct_mat: str | Path | None,
                     ncct_to_mni_mat: str | Path, ncct_to_mni_warp: str | Path,
                     ncct_ref: ants.ANTsImage, mni_ref: ants.ANTsImage,
                     interpolator: str = "genericLabel") -> dict:
    """Warp a lesion mask into MNI; returns the MNI volume in mL.

    If `ctp_to_ncct_mat` is None the mask is assumed already in NCCT space and
    only the NCCT->MNI step is applied.
    """
    moving = ants.image_read(str(mask_path))
    if ctp_to_ncct_mat is None:
        in_ncct = ants.apply_transforms(fixed=ncct_ref, moving=moving,
                                        transformlist=[], interpolator=interpolator)
    else:
        in_ncct = ants.apply_transforms(fixed=ncct_ref, moving=moving,
                                        transformlist=[str(ctp_to_ncct_mat)],
                                        interpolator=interpolator)
    # ANTs applies the list back-to-front: affine first, then SyN warp.
    warped = ants.apply_transforms(fixed=mni_ref, moving=in_ncct,
                                   transformlist=[str(ncct_to_mni_warp),
                                                  str(ncct_to_mni_mat)],
                                   interpolator=interpolator)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    ants.image_write(warped, str(out_path))
    arr = warped.numpy()
    return {"out": str(out_path), "voxels": int((arr > 0).sum()),
            "volume_mL": round(float((arr > 0).sum() * np.prod(warped.spacing)) / 1000, 2)}


def mni_to_ctp_zmap(ctp_ref: ants.ANTsImage,
                    ctp_to_ncct_mat: str | Path,
                    ncct_to_mni_mat: str | Path, ncct_to_mni_warp: str | Path,
                    ncct_ref: ants.ANTsImage, mni_ref: ants.ANTsImage) -> list[int]:
    """Return, for each MNI slice, the CTP slice index it came from (-1 if none).

    Built by warping a synthetic z-index volume through the same two-step chain,
    so a viewer can lock CTP and MNI panes to the same anatomy.
    """
    arr = ctp_ref.numpy()
    z_idx = np.zeros_like(arr, dtype="float32")
    for zi in range(z_idx.shape[2]):
        z_idx[:, :, zi] = zi + 1
    z_img = ants.from_numpy(z_idx, origin=ctp_ref.origin,
                            spacing=ctp_ref.spacing, direction=ctp_ref.direction)
    z_ncct = ants.apply_transforms(fixed=ncct_ref, moving=z_img,
                                   transformlist=[str(ctp_to_ncct_mat)],
                                   interpolator="nearestNeighbor")
    z_mni = ants.apply_transforms(fixed=mni_ref, moving=z_ncct,
                                  transformlist=[str(ncct_to_mni_warp),
                                                 str(ncct_to_mni_mat)],
                                  interpolator="nearestNeighbor").numpy()
    mapping = []
    for mz in range(z_mni.shape[2]):
        v = z_mni[:, :, mz]
        v = v[v > 0]
        mapping.append(int(round(float(np.median(v)) - 1)) if len(v) > 50 else -1)
    return mapping
