"""Minimal end-to-end example.

Replace the placeholder paths with your own NIfTI files, then run:

    python examples/run_example.py

It skull-strips the NCCT, registers NCCT->MNI (Affine+SyN) and CTP->NCCT
(Rigid+Affine), and warps each Tmax mask into MNI, printing the QC gates and the
resulting MNI-space lesion volumes.
"""
from perfusion2mni import Pipeline

# --- edit these paths -------------------------------------------------------
MNI_BRAIN = "MNI152_T1_1mm_brain.nii.gz"
MNI_MASK = "MNI152_T1_1mm_brain_mask.nii.gz"
NCCT = "case01/ncct.nii.gz"
CTP_BASELINE = "case01/ctp_baseline.nii.gz"   # set to None if masks are in NCCT space
MASKS = {
    "tmax6": "case01/tmax_gt6.nii.gz",
    "tmax10": "case01/tmax_gt10.nii.gz",
}
OUTDIR = "out/case01"
# ----------------------------------------------------------------------------


def main():
    pipe = Pipeline(mni_brain=MNI_BRAIN, mni_mask=MNI_MASK)
    res = pipe.run(ncct=NCCT, masks=MASKS, ctp_baseline=CTP_BASELINE,
                   outdir=OUTDIR, zmap=True)

    qc = res["qc"]["ncct_to_mni"]
    print(f"NCCT->MNI: Dice={qc['dice']}  L/R={qc['lr_marker']['reason']}  pass={qc['pass']}")
    for name, m in res["masks"].items():
        print(f"  {name}: {m['volume_mL']} mL in MNI  ({m['out']})")


if __name__ == "__main__":
    main()
