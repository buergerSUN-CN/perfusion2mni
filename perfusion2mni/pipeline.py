"""End-to-end pipeline: native CT + lesion mask(s) -> MNI-space mask(s).

    from perfusion2mni import Pipeline

    pipe = Pipeline(mni_brain="mni_t1_brain.nii.gz", mni_mask="mni_t1_brain_mask.nii.gz")
    res = pipe.run(
        ncct="ncct.nii.gz",
        masks={"tmax6": "tmax_gt6.nii.gz"},   # CTP-space masks
        ctp_baseline="ctp_baseline.nii.gz",   # omit if masks are already in NCCT space
        outdir="out/case01",
    )
    print(res["qc"])                  # Dice + L/R-marker gates
    print(res["masks"]["tmax6"])      # path + MNI volume (mL)

All intermediates (skull-stripped brains, transforms, warped masks) are written
under `outdir` so the result is fully inspectable / reproducible.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import ants

from .skullstrip import strip_ct
from .qc import inject_lr_marker
from .register import register_ctp_to_ncct, register_ncct_to_mni
from .chain import warp_mask_to_mni, mni_to_ctp_zmap


class Pipeline:
    def __init__(self, mni_brain: str | Path, mni_mask: str | Path):
        self.mni_brain = str(mni_brain)
        self.mni_mask = str(mni_mask)

    def run(self, ncct: str | Path, masks: dict[str, str | Path],
            outdir: str | Path, ctp_baseline: str | Path | None = None,
            zmap: bool = False, min_brain_voxels: int = 100_000) -> dict:
        out = Path(outdir)
        out.mkdir(parents=True, exist_ok=True)

        # 1. skull-strip NCCT + place the L/R orientation marker
        ncct_brain = out / "ncct_brain.nii.gz"
        ncct_mask = out / "ncct_brain_mask.nii.gz"
        strip_ct(ncct, ncct_brain, ncct_mask, min_brain_voxels=min_brain_voxels)
        lr_marker = out / "lr_marker_native.nii.gz"
        inject_lr_marker(ncct_brain, ncct_mask, lr_marker)

        # 2. NCCT -> MNI (Affine + SyN), gated by Dice + L/R marker
        n2m = register_ncct_to_mni(ncct_brain, self.mni_brain, self.mni_mask,
                                   out / "ncct_to_mni", lr_marker_native=lr_marker)

        # 3. CTP baseline -> NCCT (only if masks live in CTP space)
        ctp_mat = None
        c2n = None
        if ctp_baseline is not None:
            ctp_brain = out / "ctp_baseline_brain.nii.gz"
            strip_ct(ctp_baseline, ctp_brain, out / "ctp_baseline_mask.nii.gz",
                     min_brain_voxels=min_brain_voxels)
            c2n = register_ctp_to_ncct(ctp_brain, ncct_brain, out / "ctp_to_ncct")
            ctp_mat = c2n["affine_mat"]

        # 4. warp every mask into MNI
        ncct_ref = ants.image_read(str(ncct_brain))
        mni_ref = ants.image_read(self.mni_brain)
        warped = {}
        for name, mp in masks.items():
            warped[name] = warp_mask_to_mni(
                mp, out / f"{name}_mni.nii.gz", ctp_mat,
                n2m["affine_mat"], n2m["warp"], ncct_ref, mni_ref)

        result = {"qc": {"ncct_to_mni": n2m, "ctp_to_ncct": c2n},
                  "masks": warped}
        if zmap:
            if ctp_baseline is not None:
                ctp_ref = ants.image_read(str(out / "ctp_baseline_brain.nii.gz"))
                result["mni_z_to_ctp_z"] = mni_to_ctp_zmap(
                    ctp_ref, ctp_mat, n2m["affine_mat"], n2m["warp"], ncct_ref, mni_ref)
            else:
                warnings.warn("zmap=True but no ctp_baseline given; the CTP<->MNI "
                              "slice map needs CTP space — skipping it.", stacklevel=2)

        (out / "result.json").write_text(json.dumps(result, indent=2))
        return result
