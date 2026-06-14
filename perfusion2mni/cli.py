"""Command-line entry point.

    perfusion2mni \
        --ncct ncct.nii.gz \
        --ctp-baseline ctp_baseline.nii.gz \
        --mask tmax6=tmax_gt6.nii.gz --mask tmax10=tmax_gt10.nii.gz \
        --mni-brain mni_t1_brain.nii.gz --mni-mask mni_t1_brain_mask.nii.gz \
        --outdir out/case01 --zmap

Omit --ctp-baseline if the masks are already in NCCT space.
"""
from __future__ import annotations

import argparse
import json
import sys

from .pipeline import Pipeline


def _parse_mask(items: list[str]) -> dict[str, str]:
    masks = {}
    for it in items:
        if "=" not in it:
            sys.exit(f"--mask must be NAME=PATH, got: {it}")
        name, path = it.split("=", 1)
        masks[name] = path
    return masks


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="perfusion2mni",
                                description="Warp CTP lesion masks into MNI space.")
    p.add_argument("--ncct", required=True, help="native non-contrast CT (NIfTI)")
    p.add_argument("--mask", action="append", required=True, metavar="NAME=PATH",
                   help="lesion mask, repeatable; e.g. tmax6=tmax_gt6.nii.gz")
    p.add_argument("--mni-brain", required=True, help="MNI152 skull-stripped T1")
    p.add_argument("--mni-mask", required=True, help="MNI152 brain mask")
    p.add_argument("--ctp-baseline", default=None,
                   help="CTP baseline volume; omit if masks already in NCCT space")
    p.add_argument("--outdir", required=True)
    p.add_argument("--zmap", action="store_true",
                   help="also emit per-MNI-slice -> CTP-slice index mapping")
    p.add_argument("--min-brain-voxels", type=int, default=100_000,
                   help="reject a skull-strip smaller than this (default 100000; "
                        "lower it for downsampled / small-FOV volumes)")
    a = p.parse_args(argv)

    pipe = Pipeline(mni_brain=a.mni_brain, mni_mask=a.mni_mask)
    res = pipe.run(ncct=a.ncct, masks=_parse_mask(a.mask), outdir=a.outdir,
                   ctp_baseline=a.ctp_baseline, zmap=a.zmap,
                   min_brain_voxels=a.min_brain_voxels)

    qc = res["qc"]["ncct_to_mni"]
    print(f"NCCT->MNI  Dice={qc['dice']}  L/R={qc['lr_marker']['reason']}  "
          f"pass={qc['pass']}")
    if res["qc"]["ctp_to_ncct"]:
        c = res["qc"]["ctp_to_ncct"]
        print(f"CTP->NCCT  Dice={c['dice']}  pass={c['pass']}")
    for name, m in res["masks"].items():
        print(f"  {name}: {m['volume_mL']} mL (MNI)  -> {m['out']}")
    print(json.dumps(res["qc"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
