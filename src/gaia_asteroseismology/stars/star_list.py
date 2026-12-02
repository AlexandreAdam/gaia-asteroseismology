"""The December 2 star list: DR3's superset of T1's domain refined by each star's parallax zero point and SFD's bound on
its extinction (T1.7, T1.14a; study 50; lab notebook A34).

Study 50 queried DR3 for a superset of T1 with wide margins (G 7.5–13.5, G_BP − G_RP > 0.85, ϖ/σ_ϖ > 2, bright-end
M_G < 2.7 without extinction). The refinement keeps a star if, at the bright end of its corrected parallax and with the
most extinction SFD allows along its line of sight, it could be as luminous as T1's faintest:

    ϖ_c = ϖ − ZP,       G + 5 log₁₀(ϖ_c − 2σ_ϖ) − 10 − min(k_G A₀^SFD, A_G,max) < M_domain,

with ZP each star's DR3 zero point (Lindegren et al. 2021, the ``gaiadr3_zeropoint`` package; their mean −0.017 mas where
the correction is undefined), k_G = 0.8 the largest A_G/A₀ of T1's giants (MARCS), A_G,max = 2 mag (the query's
allowance), M_domain = +0.7 (T1's faintest M_G, +0.2 at log L = 2.5 and 3300 K, plus 0.5). A non-positive bright end
(the star could be at any distance) is kept. **DR3 only**: the zero point is DR3's (design/dr4_assumptions.md C1); DR4's
final cut uses DR4's own values (the December 2 checklist).

**The DR4 pre-cut** (``precut_dr4``, decided 2026-11-28: before the list's epochs are fetched, so that DataLink serves
only stars that can be in T1). Each listed star with a DR4 identity keeps if its DR4 G is in T1's range,
G_lo ≤ G ≤ G_hi (``G_T1``, the final cut's own quantity), and the bound above holds with DR4's parallax and error and a
stated zero point ZP (DR4's is unknown before its paper: register C2), A₀^SFD the list's own (SFD at the star's
position). A ZP of 0 keeps more stars than any negative one (DR3's mean was −0.017 mas): a superset.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``zp``              ZP          the parallax zero point [mas]
``parallax_c``      ϖ_c         the corrected parallax [mas]
``a0_sfd``          A₀^SFD      SFD's whole column (recalibrated) in A₀ [mag]
``m_bright``        —           the bright-end M_G less SFD's bound [mag]
``M_DOMAIN``        M_domain    the cut [mag]
``G_T1``            G_lo, G_hi  T1's G range (``amortized.domain.T1.g``), the DR4 pre-cut's
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A34, "The fit: temperature and extinction together"; PLAN
T1.7.
"""
from __future__ import annotations

import numpy as np

M_DOMAIN = 0.7          # T1's faintest M_G (+0.2) plus 0.5 mag
A_G_MAX = 2.0           # the query's extinction allowance, and the cap on SFD's bound
A_G_PER_A0 = 0.8        # the largest A_G/A₀ of T1's giants (MARCS: 0.62 at 3300 K, 0.82 at 5200 K)
ZP_MEAN = -0.017        # mas, Lindegren et al. 2021's mean, where the per-star correction is undefined
ZP_COLUMNS = ("phot_g_mean_mag", "nu_eff_used_in_astrometry", "pseudocolour", "ecl_lat", "astrometric_params_solved")


G_T1 = (8.0, 13.0)      # T1's G range: amortized.domain.T1.g (a test keeps them equal; stars cannot import amortized)
QUERY_G_RANGE = (7.5, 13.5)      # study 50's query (DR3), and the mirror's selection on DR4 (study 102)
QUERY_BP_RP_MIN = 0.85
QUERY_PARALLAX_SNR_MIN = 2.0
M_QUERY = M_DOMAIN + A_G_MAX     # the query's bright-end bound, before the refinement's extinction


def query_mask(z: dict) -> np.ndarray:
    """Study 50's query cuts on any release's gaia_source columns: G in ``QUERY_G_RANGE``, BP − RP above
    ``QUERY_BP_RP_MIN``, ϖ/σ_ϖ above ``QUERY_PARALLAX_SNR_MIN``, and ϖ − 2σ_ϖ < 10^{(M_query + 10 − G)/5} (the bright end
    could be as luminous as T1's faintest with ``A_G_MAX`` of extinction). Missing values fail."""
    G = np.asarray(z["phot_g_mean_mag"], float)
    plx, err = np.asarray(z["parallax"], float), np.asarray(z["parallax_error"], float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((G >= QUERY_G_RANGE[0]) & (G <= QUERY_G_RANGE[1]) & (np.asarray(z["bp_rp"], float) > QUERY_BP_RP_MIN)
                & (plx / err > QUERY_PARALLAX_SNR_MIN) & (plx - 2 * err < 10 ** ((M_QUERY + 10 - G) / 5)))


def zero_points_dr3(z: dict) -> np.ndarray:
    """Each star's DR3 parallax zero point [mas] (Lindegren et al. 2021), the mean where it is undefined. DR3 only."""
    from zero_point import zpt
    zpt.load_tables()
    ok = np.isin(z["astrometric_params_solved"], (31, 95))
    zp = np.full(len(z["source_id"]), ZP_MEAN)
    if ok.any():
        val = zpt.get_zpt(*(np.asarray(z[c])[ok] for c in ZP_COLUMNS), _warnings=False)
        zp[ok] = np.where(np.isfinite(val), val, ZP_MEAN)
    return zp


def refine_mask(z: dict, a0_sfd, zp):
    """Kept stars (module docstring): (mask, the bright-end M_G less SFD's bound, ϖ_c)."""
    plx_c = np.asarray(z["parallax"], float) - zp
    bright = plx_c - 2 * np.asarray(z["parallax_error"], float)
    with np.errstate(invalid="ignore", divide="ignore"):
        m_bright = np.asarray(z["phot_g_mean_mag"], float) + 5 * np.log10(np.where(bright > 0, bright, np.nan)) - 10
    m = m_bright - np.minimum(A_G_PER_A0 * np.asarray(a0_sfd, float), A_G_MAX)
    keep = ~(m >= M_DOMAIN)                       # a non-positive bright end (NaN) could be anything: kept
    return keep, m, plx_c


def refine(z: dict, sfd) -> tuple[dict, dict]:
    """The refined list from the query's columns ``z`` and an SFD reader ``sfd(l, b) → (A₀, σ)``: (the kept stars with
    every column, ``parallax_corrected``, ``zero_point``, ``a0_sfd``, ``m_g_bright``; a summary)."""
    a0_sfd, _ = sfd(z["l"], z["b"])
    zp = zero_points_dr3(z)
    keep, m, plx_c = refine_mask(z, a0_sfd, zp)
    out = {k: np.asarray(v)[keep] for k, v in z.items()}
    out.update({"parallax_corrected": plx_c[keep], "zero_point": zp[keep], "a0_sfd": np.asarray(a0_sfd)[keep],
                "m_g_bright": m[keep]})
    epoch = np.asarray(out["has_epoch_photometry"]).astype(str)
    summary = {"query": int(len(z["source_id"])), "kept": int(keep.sum()), "zero_point_median": float(np.median(zp)),
               "epoch_photometry_share": float(np.mean(np.char.lower(epoch) == "true"))}
    return out, summary


def precut_dr4(sources: dict, a0_sfd, zero_point: float) -> tuple[np.ndarray, dict, np.ndarray]:
    """The DR4 pre-cut (module docstring) on DR4's ``phot_g_mean_mag``, ``parallax``, ``parallax_error``: (kept mask,
    counts of each reason, the bright-end M_G less SFD's bound)."""
    if not np.isfinite(zero_point):
        raise ValueError("precut_dr4 needs a stated zero point (register C2)")
    G = np.asarray(sources["phot_g_mean_mag"], float)
    in_g = (G >= G_T1[0]) & (G <= G_T1[1])
    bright, m, _ = refine_mask(sources, a0_sfd, float(zero_point))
    keep = in_g & bright
    return keep, {"outside_g": int((~in_g).sum()), "too_faint": int((in_g & ~bright).sum()), "kept": int(keep.sum())}, m
