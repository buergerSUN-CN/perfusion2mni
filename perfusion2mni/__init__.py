"""perfusion2mni — register CT perfusion lesion masks into MNI space.

A small, deterministic pipeline that warps a CTP-derived lesion mask (e.g. a
Tmax threshold map) from native CT perfusion space into the MNI152 template, via
the patient's non-contrast CT (NCCT) as an anatomical bridge:

    CTP lesion mask --(Rigid+Affine)--> NCCT --(Affine+SyN)--> MNI152

Built on ANTs. See `Pipeline` for the high-level entry point, or compose the
stage functions (`register_ctp_to_ncct`, `register_ncct_to_mni`,
`warp_mask_to_mni`) directly.
"""
from .pipeline import Pipeline
from .skullstrip import strip_ct, brain_mask_hu
from .register import register_ctp_to_ncct, register_ncct_to_mni
from .chain import warp_mask_to_mni, mni_to_ctp_zmap
from .qc import dice, inject_lr_marker, check_lr_marker

__version__ = "0.1.0"
__all__ = [
    "Pipeline", "strip_ct", "brain_mask_hu",
    "register_ctp_to_ncct", "register_ncct_to_mni",
    "warp_mask_to_mni", "mni_to_ctp_zmap",
    "dice", "inject_lr_marker", "check_lr_marker",
]
