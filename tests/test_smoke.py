"""Smoke tests on synthetic data — no real MNI / patient volumes required.

    python tests/test_smoke.py      # run directly
    pytest tests/                   # or under pytest

Covers skull-stripping, Dice, the L/R orientation marker, an end-to-end
register -> warp on two synthetic blobs, and the full Pipeline (incl. the
zmap-without-baseline warning).
"""
from __future__ import annotations

import os
import sys
import tempfile
import warnings

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from perfusion2mni import (  # noqa: E402
    Pipeline, strip_ct, brain_mask_hu, dice, inject_lr_marker, check_lr_marker,
    register_ctp_to_ncct, register_ncct_to_mni, warp_mask_to_mni,
)
from perfusion2mni.qc import _lr_axis_is_lps  # noqa: E402

LPS = (1, 0, 0, 0, 1, 0, 0, 0, 1)
RAS = (-1, 0, 0, 0, -1, 0, 0, 0, 1)   # how a plain RAS NIfTI reads in SimpleITK


def _ball(shape, c, r, val=1.0, bg=0.0):
    z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]
    a = np.full(shape, bg, "float32")
    a[(z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2 < r * r] = val
    return a


def _write(arr, path, spacing=(1, 1, 1), origin=(0, 0, 0), direction=LPS):
    img = sitk.GetImageFromArray(arr.astype("float32"))
    img.SetSpacing(spacing)
    img.SetOrigin(origin)
    img.SetDirection(direction)
    sitk.WriteImage(img, str(path))
    return str(path)


def test_dice():
    a = np.zeros((4, 4, 4)); a[:2] = 1            # 32 voxels
    b = np.zeros((4, 4, 4)); b[1:3] = 1           # 32 voxels, 1 slice overlap
    assert abs(dice(a, b) - 0.5) < 1e-9
    assert dice(np.zeros((2, 2, 2)), np.zeros((2, 2, 2))) == 0.0


def test_brain_mask_too_small_raises():
    air = np.full((20, 20, 20), -1000.0, "float32")
    try:
        brain_mask_hu(air, min_brain_voxels=1000)
    except RuntimeError:
        return
    raise AssertionError("expected RuntimeError on an empty (all-air) volume")


def test_strip_ct_excludes_bone_and_air():
    shape = (64, 64, 64)
    ct = np.full(shape, -1000.0, "float32")                    # air
    brain = _ball(shape, (32, 32, 32), 16)
    shell = _ball(shape, (32, 32, 32), 28) - _ball(shape, (32, 32, 32), 24)
    ct[brain > 0] = 30.0                                       # parenchyma
    ct[shell > 0] = 400.0                                      # bone
    with tempfile.TemporaryDirectory() as tmp:
        cp = _write(ct, os.path.join(tmp, "ct.nii.gz"))
        r = strip_ct(cp, os.path.join(tmp, "brain.nii.gz"),
                     os.path.join(tmp, "mask.nii.gz"), min_brain_voxels=5000)
        assert r["mask_voxels"] > 5000
        mask = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(tmp, "mask.nii.gz")))
        assert int(mask[shell > 0].sum()) == 0                 # bone excluded
        assert int(mask[0, 0, 0]) == 0                         # air excluded


def test_orientation_check_and_warning():
    lps = sitk.GetImageFromArray(np.zeros((4, 4, 4), "float32")); lps.SetDirection(LPS)
    ras = sitk.GetImageFromArray(np.zeros((4, 4, 4), "float32")); ras.SetDirection(RAS)
    assert _lr_axis_is_lps(lps) is True
    assert _lr_axis_is_lps(ras) is False

    shape = (40, 40, 40)
    with tempfile.TemporaryDirectory() as tmp:
        bp = _write(_ball(shape, (20, 20, 20), 14) * 30.0,
                    os.path.join(tmp, "b.nii.gz"), direction=RAS)
        mp = _write(_ball(shape, (20, 20, 20), 14),
                    os.path.join(tmp, "m.nii.gz"), direction=RAS)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            inject_lr_marker(bp, mp, os.path.join(tmp, "k.nii.gz"))
        assert any("LPS-ordered" in str(x.message) for x in w)


def test_check_lr_marker_sides():
    shape = (96, 96, 96); origin = (-48.0, -48.0, -48.0)
    with tempfile.TemporaryDirectory() as tmp:
        right = np.zeros(shape, "float32"); right[48, 48, 20] = 1      # LPS x = -28
        left = np.zeros(shape, "float32"); left[48, 48, 70] = 1        # LPS x = +22
        rp = _write(right, os.path.join(tmp, "r.nii.gz"), origin=origin)
        lp = _write(left, os.path.join(tmp, "l.nii.gz"), origin=origin)
        assert check_lr_marker(rp)["pass"] is True
        assert check_lr_marker(lp)["pass"] is False


def test_register_and_warp_end_to_end():
    import ants
    shape = (48, 48, 48)
    with tempfile.TemporaryDirectory() as tmp:
        ncct = _write(_ball(shape, (24, 24, 24), 14) * 40.0, os.path.join(tmp, "ncct.nii.gz"))
        ctp = _write(_ball(shape, (22, 26, 20), 12) * 40.0, os.path.join(tmp, "ctp.nii.gz"))
        c2n = register_ctp_to_ncct(ctp, ncct, os.path.join(tmp, "c2n"))
        assert {"affine_mat", "dice", "pass"} <= set(c2n)
        assert 0.0 <= c2n["dice"] <= 1.0

        mnib = _write(_ball(shape, (24, 24, 24), 14) * 1.0, os.path.join(tmp, "mnib.nii.gz"))
        mnim = _write(_ball(shape, (24, 24, 24), 14), os.path.join(tmp, "mnim.nii.gz"))
        n2m = register_ncct_to_mni(ncct, mnib, mnim, os.path.join(tmp, "n2m"))
        assert {"affine_mat", "warp", "dice", "lr_marker", "pass"} <= set(n2m)

        lesion = _write(_ball(shape, (22, 26, 20), 5), os.path.join(tmp, "les.nii.gz"))
        out = warp_mask_to_mni(lesion, os.path.join(tmp, "les_mni.nii.gz"),
                               c2n["affine_mat"], n2m["affine_mat"], n2m["warp"],
                               ants.image_read(ncct), ants.image_read(mnib))
        assert out["volume_mL"] > 0


def test_pipeline_zmap_without_baseline_warns():
    # Exercises the full Pipeline, the min_brain_voxels passthrough, and the
    # zmap-without-baseline warning. The passthrough lets us use a small blob.
    shape = (48, 48, 48)
    les = _ball(shape, (22, 26, 20), 5)                       # NCCT-space lesion
    with tempfile.TemporaryDirectory() as tmp:
        ncct = _write(_ball(shape, (24, 24, 24), 14) * 40.0, os.path.join(tmp, "ncct.nii.gz"))
        mnib = _write(_ball(shape, (24, 24, 24), 14) * 1.0, os.path.join(tmp, "mnib.nii.gz"))
        mnim = _write(_ball(shape, (24, 24, 24), 14), os.path.join(tmp, "mnim.nii.gz"))
        lesion = _write(les, os.path.join(tmp, "les.nii.gz"))
        pipe = Pipeline(mnib, mnim)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            res = pipe.run(ncct=ncct, masks={"les": lesion},
                           outdir=os.path.join(tmp, "out"),
                           ctp_baseline=None, zmap=True,
                           min_brain_voxels=5000)             # zmap w/o baseline -> warn
        assert any("zmap" in str(x.message) for x in w)
        assert res["masks"]["les"]["volume_mL"] >= 0
        assert os.path.exists(os.path.join(tmp, "out", "result.json"))


def main():
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ✓ {t.__name__}")
    print(f"\n{len(tests)} smoke tests passed.")


if __name__ == "__main__":
    main()
