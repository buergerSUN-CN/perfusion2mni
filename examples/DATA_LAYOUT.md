# Preparing inputs

`perfusion2mni` operates on NIfTI volumes. This note covers how to get there
from raw DICOM and from commercial perfusion software output.

## Expected files per case

```
case01/
  ncct.nii.gz            # non-contrast CT, Hounsfield units, axial
  ctp_baseline.nii.gz    # optional: a CT-like CTP frame (mean of first frames)
  tmax_gt6.nii.gz        # lesion mask(s), binary or label, in CTP space
  tmax_gt10.nii.gz
```

- **NCCT**: read DICOM with IPP-sorted slices and an IOP-derived direction so
  orientation is correct (LPS recommended). Tools like `dcm2niix` work well.
- **CTP baseline**: CTP is 4-D (time × slices). Average the first few time
  points per slice to get a CT-like, contrast-free volume in the perfusion
  geometry. Only needed if your masks live in CTP space; if a mask is already in
  NCCT space, skip it and omit `--ctp-baseline`.

## Getting Tmax masks out of vendor software

Commercial perfusion packages (RAPID, Shukun/SK, NeuBrainCARE, …) export
**colour overlay montages** rather than label volumes. Each renders Tmax
thresholds as discrete colours (commonly blue 4 s / green 6 s / yellow or
orange 8 s / red 10 s) on a grid of slices. Recovering a label volume is
vendor-specific image processing — it is **not** part of this package because it
depends on each vendor's exact colour map and layout. The approach we used:

1. **Find the threshold frame** — OCR the montage to locate the panel that shows
   multiple `Tmax >` thresholds.
2. **Detect the slice grid** — row/column intensity projection to split the
   montage into individual slice cells.
3. **Classify by colour** — per-vendor colour rules map each pixel to a
   threshold (4/6/8/10 s).
4. **Brain-to-brain align** — register each montage cell's brain bounding box to
   the corresponding CTP slice's brain bbox (do **not** resize whole cells — it
   misaligns).
5. **Build the z-map over all CTP slices** — map montage panels back to the full
   CTP slice range so volumes are preserved.

Whatever route you take, the only contract with `perfusion2mni` is: produce a
binary/label NIfTI in CTP (or NCCT) space with correct geometry. Then point
`--mask name=path` at it.

## MNI template

Any skull-stripped MNI152 T1 plus its brain mask, sharing geometry. FSL ships
`MNI152_T1_1mm_brain.nii.gz` and `MNI152_T1_1mm_brain_mask.nii.gz`; `nilearn`
can fetch equivalents.
