use super::*;

pub(super) const ENTRIES: &[SemEntry] = &[
    // ── AVX-512F 128-bit block shuffles (vextract_insert_blocks.asem) ──
    SemEntry::native("VSHUFF32X4"),
    SemEntry::native("VSHUFF64X2"),
    SemEntry::native("VSHUFI32X4"),
    SemEntry::native("VSHUFI64X2"),
    // ── AVX-512F scatters (vector_memory.asem). VPSCATTERQD's program and
    //    tests existed, but its row was never added beside VPSCATTERDD/DQ/QQ;
    //    the FP-element scatters had no program at all. ──
    SemEntry::native("VPSCATTERQD"),
    SemEntry::native("VSCATTERDPS"),
    SemEntry::native("VSCATTERDPD"),
    SemEntry::native("VSCATTERQPS"),
    SemEntry::native("VSCATTERQPD"),
    // ── AVX-512BW word variable shifts, AVX-512F VPABSQ
    //    (avx_variable_shift_abs.asem) ──
    SemEntry::native("VPSLLVW"),
    SemEntry::native("VPSRLVW"),
    SemEntry::native("VPSRAVW"),
    SemEntry::native("VPABSQ"),
    // ── AVX-512DQ 32x2 block broadcasts (avx512_blend_broadcast.asem) ──
    SemEntry::native("VBROADCASTF32X2"),
    SemEntry::native("VBROADCASTI32X2"),
    // ── AVX512_VP2INTERSECT (avx512_conflict_broadcast.asem) ──
    SemEntry::native("VP2INTERSECTD"),
    SemEntry::native("VP2INTERSECTQ"),
    // ── AVX512_4FMAPS, AVX512_4VNNIW, AVX512ER, AVX512PF
    //    (avx512_knights.asem) ──
    SemEntry::native("V4FMADDPS"),
    SemEntry::native("V4FNMADDPS"),
    SemEntry::native("V4FMADDSS"),
    SemEntry::native("V4FNMADDSS"),
    SemEntry::native("VP4DPWSSD"),
    SemEntry::native("VP4DPWSSDS"),
    SemEntry::native("VEXP2PS"),
    SemEntry::native("VEXP2PD"),
    SemEntry::native("VRCP28PS"),
    SemEntry::native("VRCP28PD"),
    SemEntry::native("VRCP28SS"),
    SemEntry::native("VRCP28SD"),
    SemEntry::native("VRSQRT28PS"),
    SemEntry::native("VRSQRT28PD"),
    SemEntry::native("VRSQRT28SS"),
    SemEntry::native("VRSQRT28SD"),
    SemEntry::native("VGATHERPF0DPS"),
    SemEntry::native("VGATHERPF0DPD"),
    SemEntry::native("VGATHERPF0QPS"),
    SemEntry::native("VGATHERPF0QPD"),
    SemEntry::native("VGATHERPF1DPS"),
    SemEntry::native("VGATHERPF1DPD"),
    SemEntry::native("VGATHERPF1QPS"),
    SemEntry::native("VGATHERPF1QPD"),
    SemEntry::native("VSCATTERPF0DPS"),
    SemEntry::native("VSCATTERPF0DPD"),
    SemEntry::native("VSCATTERPF0QPS"),
    SemEntry::native("VSCATTERPF0QPD"),
    SemEntry::native("VSCATTERPF1DPS"),
    SemEntry::native("VSCATTERPF1DPD"),
    SemEntry::native("VSCATTERPF1QPS"),
    SemEntry::native("VSCATTERPF1QPD"),
    // ── AMX-COMPLEX (amx_tile.asem) ──
    SemEntry::native("TCMMIMFP16PS"),
    SemEntry::native("TCMMRLFP16PS"),
];
