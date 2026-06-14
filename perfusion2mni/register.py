"""The two registration stages, both thin wrappers over ANTs.

  register_ctp_to_ncct : same-modality CT-CT, Rigid -> Affine (Mattes MI).
  register_ncct_to_mni : cross-modality CT->T1, Rigid -> Affine -> SyN, with a
                         left/right marker gate to catch flipped solutions.

Each returns the transform file paths plus QC metrics; nothing is hidden.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import SimpleITK as sitk
import ants

from .qc import dice, inject_lr_marker, check_lr_marker
from .skullstrip import strip_ct


def register_ctp_to_ncct(ctp_baseline_brain: str | Path, ncct_brain: str | Path,
                         outdir: str | Path, dice_min: float = 0.95) -> dict:
    """Rigid+Affine CTP baseline -> NCCT (fixed=NCCT). Returns affine .mat + Dice."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    fixed = ants.image_read(str(ncct_brain))
    moving = ants.image_read(str(ctp_baseline_brain))

    rigid = ants.registration(fixed=fixed, moving=moving, type_of_transform="Rigid",
                              aff_metric="mattes", outprefix=str(outdir / "0Rigid_"))
    affine = ants.registration(fixed=fixed, moving=moving, type_of_transform="Affine",
                               initial_transform=rigid["fwdtransforms"][0],
                               aff_metric="mattes", outprefix=str(outdir / "1Affine_"))
    ants.image_write(affine["warpedmovout"], str(outdir / "ctp_in_ncct.nii.gz"))

    warped = sitk.GetArrayFromImage(sitk.ReadImage(str(outdir / "ctp_in_ncct.nii.gz")))
    ref = sitk.GetArrayFromImage(sitk.ReadImage(str(ncct_brain)))
    d = dice((warped > 1e-3).astype(np.uint8), (ref > 1e-3).astype(np.uint8))
    affine_mat = next(outdir.glob("1Affine_*GenericAffine.mat"))
    return {"affine_mat": str(affine_mat), "dice": round(d, 4),
            "pass": bool(d >= dice_min)}


def register_ncct_to_mni(ncct_brain: str | Path, mni_brain: str | Path,
                         mni_mask: str | Path, outdir: str | Path,
                         lr_marker_native: str | Path | None = None,
                         dice_min: float = 0.90) -> dict:
    """Rigid+Affine+SyN NCCT -> MNI (fixed=MNI). Returns affine + warp + gates.

    If `lr_marker_native` is given it is warped along and checked for flips.
    """
    outdir = Path(outdir)
    af, sy = outdir / "02_affine", outdir / "03_syn"
    af.mkdir(parents=True, exist_ok=True)
    sy.mkdir(parents=True, exist_ok=True)
    fixed = ants.image_read(str(mni_brain))
    moving = ants.image_read(str(ncct_brain))

    rigid = ants.registration(fixed=fixed, moving=moving, type_of_transform="Rigid",
                              aff_metric="mattes", outprefix=str(af / "0Rigid_"))
    affine = ants.registration(fixed=fixed, moving=moving, type_of_transform="Affine",
                               initial_transform=rigid["fwdtransforms"][0],
                               aff_metric="mattes", outprefix=str(af / "1Affine_"))
    affine_mat = next(af.glob("1Affine_*GenericAffine.mat"))

    syn = ants.registration(fixed=fixed, moving=moving, type_of_transform="SyNOnly",
                            initial_transform=str(affine_mat), outprefix=str(sy / "2"))
    ants.image_write(syn["warpedmovout"], str(sy / "ncct_brain_in_mni.nii.gz"))
    warp = next(p for p in sy.glob("*Warp.nii.gz") if "Inverse" not in p.name)

    warped = sitk.GetArrayFromImage(sitk.ReadImage(str(sy / "ncct_brain_in_mni.nii.gz")))
    ref = sitk.GetArrayFromImage(sitk.ReadImage(str(mni_mask)))
    d = dice((warped > 1e-3).astype(np.uint8), ref)

    lr = {"pass": True, "reason": "no marker supplied"}
    if lr_marker_native is not None:
        m = ants.apply_transforms(fixed=fixed, moving=ants.image_read(str(lr_marker_native)),
                                  transformlist=syn["fwdtransforms"],
                                  interpolator="nearestNeighbor")
        ants.image_write(m, str(sy / "lr_marker_in_mni.nii.gz"))
        lr = check_lr_marker(sy / "lr_marker_in_mni.nii.gz")

    return {"affine_mat": str(affine_mat), "warp": str(warp),
            "dice": round(d, 4), "lr_marker": lr,
            "pass": bool(d >= dice_min and lr["pass"])}
