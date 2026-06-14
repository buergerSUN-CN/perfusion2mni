# perfusion2mni

![perfusion2mni — CTP Tmax map to NCCT lesion to MNI152 eloquent regions](docs/overview.png)

Register a CT-perfusion lesion mask (e.g. a Tmax threshold map) from native
perfusion space into the **MNI152** template, using the patient's non-contrast
CT (NCCT) as an anatomical bridge:

```
CTP lesion mask ──(Rigid + Affine, CT–CT)──▶ NCCT ──(Affine + SyN, CT→T1)──▶ MNI152
```

Built on [ANTs](https://github.com/ANTsX/ANTsPy). Fully deterministic — no GPU,
no deep-learning weights to fetch (skull-stripping is classical Hounsfield-unit
thresholding). Every intermediate is written to disk so the result is
inspectable and reproducible.

This is the registration engine from our middle-vessel-occlusion stroke study; it
is published so the lesion-to-atlas mapping can be reproduced and reused.

## Why a two-stage bridge

CTP-derived maps live in a low-resolution, often tilted perfusion geometry that
is hard to register cross-modally to a T1 template directly. The same-patient
NCCT is high-resolution and shares the CT intensity profile with CTP, so:

1. **CTP → NCCT** is an easy *same-modality* rigid+affine problem (Mattes MI).
2. **NCCT → MNI** is a *cross-modality* CT→T1 problem solved once, with affine
   then SyN, and guarded against left/right flips.

Composing the two warps moves any CTP-space mask into MNI with one clear path.

## Install

```bash
pip install -e .          # from this directory
# or: pip install -r requirements.txt
```

`antspyx` ships ANTs; no separate ANTs install is needed.

## MNI template

You supply the template (not bundled, to keep the repo light) — any
skull-stripped MNI152 T1 plus its brain mask, sharing geometry (LPS recommended).

**Simplest** — FSL ships ready-to-use files, already skull-stripped:

```bash
$FSLDIR/data/standard/MNI152_T1_1mm_brain.nii.gz
$FSLDIR/data/standard/MNI152_T1_1mm_brain_mask.nii.gz
```

**Or fetch with [`nilearn`](https://nilearn.github.io/)** — the template carries
the skull, so mask it before use:

```python
from nilearn.datasets import load_mni152_template, load_mni152_brain_mask
import nibabel as nib, numpy as np

t1   = load_mni152_template(resolution=1)     # T1 (with skull)
mask = load_mni152_brain_mask(resolution=1)   # brain mask, same geometry
nib.save(nib.Nifti1Image(
    np.asarray(t1.dataobj) * (np.asarray(mask.dataobj) > 0), t1.affine),
    "MNI152_T1_1mm_brain.nii.gz")
nib.save(mask, "MNI152_T1_1mm_brain_mask.nii.gz")
```

## Usage — command line

```bash
perfusion2mni \
    --ncct ncct.nii.gz \
    --ctp-baseline ctp_baseline.nii.gz \
    --mask tmax6=tmax_gt6.nii.gz --mask tmax10=tmax_gt10.nii.gz \
    --mni-brain MNI152_T1_1mm_brain.nii.gz \
    --mni-mask  MNI152_T1_1mm_brain_mask.nii.gz \
    --outdir out/case01 --zmap
```

Omit `--ctp-baseline` if your masks are **already in NCCT space** — the CTP→NCCT
step is then skipped.

## Usage — Python

```python
from perfusion2mni import Pipeline

pipe = Pipeline(mni_brain="MNI152_T1_1mm_brain.nii.gz",
                mni_mask="MNI152_T1_1mm_brain_mask.nii.gz")

res = pipe.run(
    ncct="ncct.nii.gz",
    masks={"tmax6": "tmax_gt6.nii.gz"},
    ctp_baseline="ctp_baseline.nii.gz",   # optional
    outdir="out/case01",
)
print(res["qc"]["ncct_to_mni"])     # Dice + L/R-marker gate
print(res["masks"]["tmax6"])        # MNI-space path + volume (mL)
```

Or compose the stages yourself: `register_ctp_to_ncct`,
`register_ncct_to_mni`, `warp_mask_to_mni`, `mni_to_ctp_zmap`.

## Inputs

| Input | Required | Notes |
|-------|----------|-------|
| NCCT | yes | non-contrast CT in Hounsfield units, axial |
| Lesion mask(s) | yes | binary/label NIfTI in CTP (or NCCT) space |
| CTP baseline | optional | a CT-like CTP frame (e.g. mean of first frames); needed only if masks are in CTP space |
| MNI brain + mask | yes | skull-stripped MNI152 T1 and its mask |

## Quality gates

The engine reports and gates on two checks (kept deliberately simple):

- **Dice** of the warped brain support vs the target mask — ≥ 0.95 for
  CTP→NCCT, ≥ 0.90 for NCCT→MNI.
- **Left/right marker**: a cube placed in the patient-right frontal lobe is
  warped along and must still land on the patient-right (LPS x < 0) side in MNI.
  This catches silently flipped registrations that Dice alone misses.

`pass` in the returned QC is the AND of both. Low-scoring cases are flagged, not
dropped — always eyeball them.

## Getting Tmax masks from vendor software

This package starts from a lesion mask already in NIfTI. Extracting Tmax
thresholds from the colour montages produced by commercial perfusion software
(RAPID, Shukun, NeuBrainCARE, …) is vendor-specific and **out of scope here** —
see [`examples/DATA_LAYOUT.md`](examples/DATA_LAYOUT.md) for how we did it and
how to plug your own masks in.

## Citation

If you use this, please cite the accompanying paper (details on publication).

## License

MIT — see [LICENSE](LICENSE).
