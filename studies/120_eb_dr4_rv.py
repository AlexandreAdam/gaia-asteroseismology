"""
Study 120: DR4's radial velocities and binary tables for the eclipse candidates, read on the mirror (2026-12-03).

#51 is an F-type main-sequence star (DR3's parallax, GSP-Phot, FLAME; study 113) eclipsed every 9.2196 d by a companion
TESS puts at about 0.3 R☉ (study 116): an M dwarf, which would swing the F star's radial velocity by

    K₁ = (2π G M☉ / P)^⅓ M₂ / (M₁ + M₂)^⅔ ≈ 22 km/s        (circular, edge-on; masses in M☉)

every orbit. DR3 gives no velocity scatter at its G_RVS (12.3, above DR3's limit of 12). DR4's own tables say more:
its source table's radial velocity and scatter, its non-single-star solutions (an SB1 orbit would give K₁ and the mass
function f(M) = P K₁³ / 2πG = (M₂ sin i)³ / (M₁ + M₂)², with sin i ≈ 1 for an eclipsing binary, hence M₂), its flags,
its eclipsing-binary and variability tables, and its epoch radial velocities where the mirror holds them
(``EPOCH_RV``). The same for every shortlisted candidate (#15's DR3 velocity varied by 45 km/s), HS Cet and #362
(ASAS-SN's detached eclipsing binary): 36 source_ids (``stars``) named in the bundle itself.

   =======  ==================  ===============================================================================
   stage    task                what it does
   =======  ==================  ===============================================================================
   match    mirror-match        ``MATCH_TASKS`` tasks, each a share of the DR4 cells holding the stars (pyia's
                                table: no listing); in each table only the files holding some (every column)
   merge    mirror-match-merge  one ``<table>.npz`` per table, ``summary.json`` (rows and stars per table)
   =======  ==================  ===============================================================================

What DR4 says (run 2026-12-03, ``main``): six of the 36 have a two-body orbit (``orbits``, the book's Table
kv-orbits). #51's is an SB1 at TESS's period, K₁ ≈ 23.6 km/s; with M₁ from FLAME and sin i ≈ 1 (it eclipses) the mass
function gives

    (M₂ sin i)³ / (M₁ + M₂)² = f(M) = P K₁³ (1 − e²)^{3/2} / 2πG   ⇒   M₂ ≈ 0.32 M☉        (``companion_mass``)

an M dwarf, as TESS's depth says (0.30 R☉). #362's (ASAS-SN's 11.21 d) gives M₂ ≈ 0.81 M☉. #66's astrometric and
spectroscopic orbit (68.6 d) is edge-on within its error: it eclipses if cos i < (R₁+R₂)/r at conjunction,
r = a (1 − e²)/(1 + e sin ω) (``eclipse_inclination``; R₁+R₂ = ``SUM_RADII`` assumed, no FLAME radius), and TESS has
never observed it. #362's Gaia dimmings fall at the mid-eclipse ASAS-SN's epoch and DR4's period predict (``fold_362``,
figure ebo01): no free parameter. ebo02 draws #51 and #362: each orbit to scale (``draw_orbit``), Gaia's and
TESS's photometry, and both folded on TESS's ephemeris; ``--fetch`` downloads #362's TESS light curves (MAST).
TESS times each of #362's eclipses with a symmetric dimming −d exp(−|(t − t₀)/w|^s) (``eclipse_time``) and fits one period
through both eclipses, t = t₀,k + n P (``tess_eclipses``); DR4's e and ω predict the second eclipse's phase and length
ratio, (1 + e sin ω)/(1 − e sin ω) (``eclipse_spacing``), checked against TESS's; Gaia's dimmings are set against TESS's
eclipse shape at their hours (``tess_numbers``). M₂'s range draws K₁ and e from DR4's errors and M₁ with ``M1_SPREAD`` (assumed). Numbers ``ebo…``.

   ======  =========================================================================================
   symbol  meaning
   ======  =========================================================================================
   P       the orbital period [d]
   K₁      the brighter star's radial-velocity semi-amplitude [km/s]
   e, ω    eccentricity; argument of periastron [deg]
   i       inclination [deg] (90°: edge-on)
   M₁, M₂  the brighter star's mass (FLAME, DR3) and its companion's [M☉]
   f(M)    the mass function [M☉]
   a, r    the semi-major axis; the separation at the primary conjunction [R☉]
   ======  =========================================================================================

CPU on genx, one core each (study 111's task and tables; 36 stars in 35 of DR4's 1 788 cells, ~one file a cell
and table). Writes ~1 MB on ceph (``MATCH_TASKS`` shards, one merged file a table).

Usage (Alexandre; on the laptop, offline):

    gaia-seismo-jobs plan studies/120_eb_dr4_rv.py --machine rusty
    gaia-seismo-jobs submit dr4-eb-rv-v0 --context --resources

Then fetch ``dr4-eb-rv-v0/merge/`` (small; by rsync: ``rsync -a rusty:/mnt/home/aadam/ceph/gaia-seismo/dr4-eb-rv-v0/merge
data/runs/dr4-eb-rv-v0/``), look with ``python studies/120_eb_dr4_rv.py --read`` and write the table and numbers with
``python studies/120_eb_dr4_rv.py``.

Reference: the lab notebook (notes/lab_notebook), Chapter A72, "The eclipse candidates"; the DR4 book's section "The
eclipse candidates".
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study_support as support  # noqa: E402

_spec = importlib.util.spec_from_file_location("eb_known", Path(__file__).resolve().parent / "113_eb_known.py")
known = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(known)

NAME = "dr4-eb-rv-v0"
MIRROR = "/mnt/home/gaia/ceph/dr4"
EPOCH_RV = ""           # the mirror's epoch radial-velocity table, relative to MIRROR: from Alexandre's listing
TABLES = (              # the mirror's tables (study 111's listing, 2026-12-03; GaiaSource seen the same day)
    "GaiaSource",                                       # DR4's radial velocity, its scatter, the RVS transits
    "All-source/AllSourceFlags",                        # non_single_star, phot_variable_flag, sea_env_flag
    "Non-single_stars/NssTwoBodyOrbit", "Non-single_stars/NssMultiplicity", "Non-single_stars/NssNonLinearSpectro",
    "Variability/VariSummary", "Variability/VariClassifierResult", "Variability/VariEclipsingBinary",
)
MATCH_TASKS = 4
RES = {"match": {"partition": "genx", "cpus_per_task": 1, "mem": "8G", "time": "01:00:00"},
       "merge": {"partition": "genx", "cpus_per_task": 1, "mem": "4G", "time": "00:15:00"}}
ASASSN_EA = 736661662350315648                          # #362: ASAS-SN's EA, P = 11.21 d (study 113)


def stars() -> np.ndarray:
    """The shortlist (study 113), the eclipsing binaries (HS Cet, #15, #51, #4) and #362, as DR4 source_ids."""
    c = known.candidates()
    pick, _ = known.shortlist(c)
    return np.unique(np.r_[c["source_id"][pick], np.asarray(known.ECLIPSING, np.int64), ASASSN_EA]).astype(np.int64)


def tables() -> tuple[str, ...]:
    return (*TABLES, EPOCH_RV) if EPOCH_RV else TABLES


def run(local: bool = False):
    from gaia_asteroseismology.tasks import Run, Stage
    res = (lambda name: {}) if local else (lambda name: RES[name])
    ids = ",".join(str(x) for x in stars())
    paths = ",".join(f"{MIRROR}/{t}" for t in tables())
    return Run(NAME, (
        Stage("match", "mirror-match", {"source_ids": ids, "tables": paths}, count=MATCH_TASKS, resources=res("match")),
        Stage("merge", "mirror-match-merge", {"from_stage": "match", "from_count": MATCH_TASKS},
              resources=res("merge"), depends_on=("match",)),
    ), description="Study 120: DR4's radial velocities and binary tables for the eclipse candidates")


RV_WORDS = ("radial_velocity", "rv_")                   # GaiaSource's velocity columns, by name


def read(root=support.DATA / "runs" / NAME / "merge") -> dict:
    """Each table's rows for the named binaries; GaiaSource's velocity columns for each eclipsing binary."""
    summary = json.loads((root / "summary.json").read_text())
    c = known.candidates()
    rank = dict(zip(c["source_id"].tolist(), c["rank"].tolist(), strict=True))
    out = {}
    for name in summary:
        with np.load(root / f"{name}.npz", allow_pickle=False) as f:
            out[name] = {k: f[k] for k in f.files}
        sid = out[name].get("source_id", np.zeros(0, np.int64))
        named = sorted(rank.get(int(s), -1) for s in np.unique(sid) if int(s) in (*known.ECLIPSING, ASASSN_EA))
        print(f"{name}: {summary[name]['rows']} rows, {summary[name]['stars']} stars; named: {named}")
    src = out.get("GaiaSource", {})
    for sid in (*known.ECLIPSING, ASASSN_EA):
        at = np.flatnonzero(src.get("source_id", np.zeros(0, np.int64)) == sid)
        cols = {k: src[k][at[0]] for k in src if at.size and any(w in k for w in RV_WORDS)}
        print(f"#{rank.get(sid, '?')} GaiaSource:", cols if at.size else "no row")
    return out


G_SUN, DAY = 1.32712e20, 86400.0                       # m³ s⁻² (G M☉), s
M1_SPREAD = 0.1                                         # M☉: FLAME's mass uncertainty assumed (not fetched)
DRAWS = 4000                                            # Monte Carlo draws for each companion mass's range
SEED = 120
SUM_RADII = 3.0                                         # R☉: #66's two radii summed, assumed (no FLAME radius)
SUM_MASS = 2.5                                          # M☉: #66's pair, assumed (a ∝ M^⅓: weak)
TESS_CSV = support.DATA / "eb_candidates" / "tess" / "tess.csv"
ORBIT_TABLE = support.NOTES / "dr4_book" / "kv_eb_orbits.tex"
NAMED = {"FiftyOne": 144687350735493632, "ThreeSixtyTwo": ASASSN_EA, "SixtySix": 4540802432227809280,
         "EightySeven": 5632955337917234816, "Twenty": 6204944067194128640, "Two": 4650494144633272320,
         "Fifteen": 330070440016090368}                 # the book's named stars, by source_id

_spec116 = importlib.util.spec_from_file_location("eb_tess", Path(__file__).resolve().parent / "116_eb_tess.py")
eb_tess = importlib.util.module_from_spec(_spec116)
_spec116.loader.exec_module(eb_tess)


def mass_function(period, k1, e) -> np.ndarray:
    """f(M) = P K₁³ (1 − e²)^{3/2} / 2πG [M☉] for ``period`` [d], ``k1`` [km/s] (module docstring)."""
    return period * DAY * (np.asarray(k1) * 1e3) ** 3 * (1 - np.asarray(e) ** 2) ** 1.5 / (2 * np.pi * G_SUN)


def companion_mass(f, m1, sin_i=1.0) -> float:
    """M₂ [M☉] solving (M₂ sin i)³ / (M₁ + M₂)² = f(M) (monotonic in M₂, so bisection)."""
    lo, hi = 0.0, 50.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if (mid * sin_i) ** 3 / (m1 + mid) ** 2 < f else (lo, mid)
    return 0.5 * (lo + hi)


def mass_range(row: dict, m1: float, seed=SEED) -> np.ndarray:
    """M₂'s 16th, 50th and 84th percentiles [M☉] for an edge-on orbit: K₁ and e drawn from DR4's errors, M₁ from
    FLAME with ``M1_SPREAD``."""
    rng = np.random.default_rng(seed)
    k1 = rng.normal(row["semi_amplitude_primary"], row["semi_amplitude_primary_error"], DRAWS)
    e = np.clip(rng.normal(row["eccentricity"], row["eccentricity_error"], DRAWS), 0, 0.95)
    m1s = rng.normal(m1, M1_SPREAD, DRAWS)
    f = mass_function(row["period"], k1, e)
    return np.percentile([companion_mass(a, b) for a, b in zip(f, m1s, strict=True)], [16, 50, 84])


def eclipse_inclination(period, e, omega_deg, radii=SUM_RADII, mass=SUM_MASS) -> float:
    """The least inclination [deg] for an eclipse at the primary conjunction: cos i < (R₁+R₂)/r, with
    r = a (1 − e²)/(1 + e sin ω) the separation there and a from Kepler's law (study 116's ``orbit_radius``)."""
    r = eb_tess.orbit_radius(period, mass) * (1 - e ** 2) / (1 + e * np.sin(np.radians(omega_deg)))
    return float(np.degrees(np.arccos(radii / r)))


def eclipse_chance(inclination, error, needed) -> float:
    """The share of a normal inclination (DR4's value and error) beyond ``needed`` on either side of 90°."""
    from math import erf, sqrt
    cdf = lambda x: 0.5 * (1 + erf((x - inclination) / (error * sqrt(2))))  # noqa: E731
    return cdf(180 - needed) - cdf(needed)


def tess_periods() -> dict:
    """Study 116's TESS period for each shortlisted star it detected: source_id → (period [d], suspect)."""
    import csv
    with open(TESS_CSV) as f:
        return {int(r["source_id"]): (float(r["period"]), r["suspect"] == "True")
                for r in csv.DictReader(f) if r["detected"] == "True"}


def orbits(out: dict) -> list[dict]:
    """Each star's DR4 two-body orbit with DR3's FLAME mass, rank and its companion's mass (edge-on), by rank."""
    c = known.candidates()
    rank = dict(zip(c["source_id"].tolist(), c["rank"].tolist(), strict=True))
    nss = out["NssTwoBodyOrbit"]
    ph = known.physics(c, known.fetched(), [int(s) for s in nss["source_id"]])
    rows = []
    for k, sid in enumerate(nss["source_id"].tolist()):
        row = {key: nss[key][k] for key in nss if nss[key].ndim == 1}
        row.update(source_id=sid, rank=rank.get(sid, -1), m1=float(ph[sid]["mass_flame"]), M_G=float(ph[sid]["M_G"]))
        sb1 = np.isfinite(row["semi_amplitude_primary"])
        row["f"] = float(mass_function(row["period"], row["semi_amplitude_primary"], row["eccentricity"])) if sb1 \
            else np.nan
        row["m2"] = mass_range(row, row["m1"]) if sb1 and np.isfinite(row["m1"]) else np.full(3, np.nan)
        rows.append(row)
    return sorted(rows, key=lambda r: r["rank"])


def _num(v, fmt) -> str:
    return "--" if not np.isfinite(v) else f"{v:{fmt}}"


ECLIPSING = (NAMED["FiftyOne"], NAMED["ThreeSixtyTwo"])  # known to eclipse (TESS, ASAS-SN): sin i ≈ 1


def orbit_table(rows: list[dict], eclipse: dict) -> None:
    """The book's Table kv-orbits: each DR4 two-body orbit among the 36 stars, with the light curve's period (TESS, or
    ASAS-SN for #362; † TESS's suspect detections) and its companion's mass: edge-on for the two known to eclipse, a
    minimum (sin i = 1) for the others."""
    head = [r"\begin{tabular}{rlrrrrrrr}", r"\toprule",
            r"\# & solution & $P$ [d] & $e$ & $K_1$ [km/s] & $f(M)$ [$M_\odot$] & $i$ [deg] & $M_2$ [$M_\odot$] "
            r"& light-curve $P$ [d] \\", r"\midrule"]
    body = []
    for r in rows:
        m2 = r["m2"]
        mass = "--" if not np.isfinite(m2[1]) else (f"{m2[1]:.2f}" if r["source_id"] in ECLIPSING
                                                    else rf"$\geq${m2[1]:.2f}")
        p_ecl, mark = eclipse.get(r["source_id"], (np.nan, ""))
        cells = (str(r["rank"]), str(r["solution_type"]), f"{r['period']:.4f}",
                 _num(r["eccentricity"], ".2f"), _num(r["semi_amplitude_primary"], ".1f"), _num(r["f"], ".3f"),
                 _num(r["inclination"], ".1f"), mass, (p_ecl if isinstance(p_ecl, str) else _num(p_ecl, ".4f")) + mark)
        body.append(" & ".join(cells) + r" \\")
    ORBIT_TABLE.write_text("\n".join(["% generated by studies/120_eb_dr4_rv.py -- do not edit", *head, *body,
                                       r"\bottomrule", r"\end{tabular}"]) + "\n")


def numbers(out: dict, rows: list[dict], tess: dict) -> dict:
    """The book's numbers (prefix ``ebo``): counts over the 36 stars, the named stars' orbits and companions."""
    by = {r["source_id"]: r for r in rows}
    flags = out["AllSourceFlags"]
    n = {"eboStars": len(stars()), "eboOrbits": len(rows),
         "eboSbOne": sum(str(r["solution_type"]).endswith("SB1") for r in rows),
         "eboPairs": len(np.unique(out["NssMultiplicity"]["source_id"])),
         "eboEpochRv": int(np.sum(flags["has_epoch_rv"])),
         "eboNonVariable": int(np.sum(flags["phot_variable_flag"] == "NON_VARIABLE")),
         "eboMOneSpread": f"{M1_SPREAD:.1f}"}
    for name, sid in NAMED.items():
        r = by.get(sid)
        if r is None:
            continue
        n.update({f"ebo{name}Period": f"{r['period']:.4f}", f"ebo{name}PeriodError": f"{r['period_error']:.4f}",
                  f"ebo{name}Ecc": _num(r["eccentricity"], ".2f"),
                  f"ebo{name}EccError": _num(r["eccentricity_error"], ".2f"),
                  f"ebo{name}K": _num(r["semi_amplitude_primary"], ".1f"),
                  f"ebo{name}KError": _num(r["semi_amplitude_primary_error"], ".1f"),
                  f"ebo{name}MassFunction": _num(r["f"], ".3f"), f"ebo{name}Inclination": _num(r["inclination"], ".1f"),
                  f"ebo{name}InclinationError": _num(r["inclination_error"], ".1f"),
                  f"ebo{name}Solution": str(r["solution_type"]),
                  f"ebo{name}Good": f"{r['rv_n_good_obs_primary']:.0f}", f"ebo{name}Obs": f"{r['rv_n_obs_primary']:.0f}",
                  f"ebo{name}MOne": _num(r["m1"], ".2f"), f"ebo{name}MG": _num(r["M_G"], ".2f")})
        lo, mid, hi = r["m2"]
        n.update({f"ebo{name}MTwo": _num(mid, ".2f"), f"ebo{name}MTwoLow": _num(lo, ".2f"),
                  f"ebo{name}MTwoHigh": _num(hi, ".2f")})
        if sid in tess:
            n[f"ebo{name}TessPeriod"] = f"{tess[sid][0]:.4f}"
    fo = by[NAMED["FiftyOne"]]
    n["eboFiftyOnePeriodSigma"] = f"{abs(tess[NAMED['FiftyOne']][0] - fo['period']) / fo['period_error']:.1f}"
    n["eboFiftyOneEccSigma"] = f"{fo['eccentricity'] / fo['eccentricity_error']:.1f}"
    ss = by[NAMED["SixtySix"]]
    need = eclipse_inclination(ss["period"], ss["eccentricity"], ss["arg_periastron"])
    hours = 24 * ss["period"] / np.pi * SUM_RADII / eb_tess.orbit_radius(ss["period"], SUM_MASS)
    n.update({"eboSixtySixNeeded": f"{need:.1f}", "eboSixtySixHours": f"{hours:.0f}",
              "eboSixtySixChance": f"{eclipse_chance(ss['inclination'], ss['inclination_error'], need):.1f}",
              "eboSumRadii": f"{SUM_RADII:.0f}", "eboSumMass": f"{SUM_MASS:.1f}"})
    return n


MARGIN_HOURS = 1.0                                      # h: added to each side of the eclipse's predicted half-length


def asassn_ephemeris() -> tuple[float, float]:
    """#362's mid-eclipse time in Gaia's time [TCB d since 2010.0] and period [d], as ASAS-SN gives them (HJD; the
    HJD–BJD_TCB difference, under a minute, is neglected)."""
    a = known.fetched()["asassn"]
    k = int(np.flatnonzero(a["source_id"] == ASASSN_EA)[0])
    from gaia_asteroseismology.conventions import TIME_REFERENCE_JD
    return float(a["HJD"][k]) - TIME_REFERENCE_JD, float(a["Per"][k])


def eclipse_hours(row: dict, r1: float, m1: float, m2: float) -> float:
    """A central eclipse's length [h]: P/π (R₁+R₂)/a · √(1−e²)/(1 + e sin ω), with R₂ ≈ M₂ (in solar units: a
    main-sequence companion below a solar mass) and a from Kepler's law."""
    e, w = row["eccentricity"], np.radians(row["arg_periastron"])
    a = eb_tess.orbit_radius(row["period"], m1 + m2)
    return 24 * row["period"] / np.pi * (r1 + m2) / a * np.sqrt(1 - e ** 2) / (1 + e * np.sin(w))


def fold_362(row: dict, m2: float) -> dict:
    """#362's Gaia light curve against ASAS-SN's mid-eclipse time and DR4's period (both from outside Gaia's
    photometry: no free parameter). An epoch is in eclipse within half the predicted length, plus ``MARGIN_HOURS``,
    plus the period's error times the cycles from ASAS-SN's epoch. The chance that the dimmings fall there regardless: the
    windows' mean share of the period, raised to the number of dimmings in them (binomial)."""
    from scipy import stats

    from gaia_asteroseismology.observations.common_dimming import in_common_windows
    (t, y), = known.curves(np.array([ASASSN_EA]))
    t0, p_asassn = asassn_ephemeris()
    ph = known.physics(known.candidates(), known.fetched(), [ASASSN_EA])[ASASSN_EA]
    hours = eclipse_hours(row, float(ph["radius_flame"]), float(ph["mass_flame"]), m2)
    period, sigma = row["period"], row["period_error"]
    dt = 24 * known.f_period(t, t0, period)                             # h from the nearest predicted mid-eclipse
    cycles = np.abs(np.round((t - t0) / period))
    half = hours / 2 + MARGIN_HOURS + 24 * sigma * cycles
    _, _, dimming = known._dimmed_epochs(1e3 * y, in_common_windows(t))
    inside = np.abs(dt) <= half
    share = float(np.mean(2 * half[dimming] / (24 * period))) if dimming.any() else 0.0
    n_in = int((dimming & inside).sum())
    return {"t": t, "y": y, "dt": dt, "dip": dimming, "inside": inside, "half": half, "hours": hours, "t0": t0,
            "p_asassn": p_asassn, "cycles": cycles, "n_in": n_in, "n_dip": int(dimming.sum()),
            "chance": float(stats.binom.sf(n_in - 1, int(dimming.sum()), share)) if n_in else 1.0}


def draw_fold_362(f: dict) -> None:
    """ebo01: #362's Gaia light curve (left) and its epochs against hours from the mid-eclipse ASAS-SN's epoch and
    DR4's period predict (right; grey, the predicted eclipse)."""
    import matplotlib.pyplot as plt
    import plot_style as ps
    with ps.style():
        fig, (a, b) = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.0), gridspec_kw={"width_ratios": (1.6, 1)}, sharey=True)
        known.draw_light_curve(a, None, f["t"], f["y"])
        a.set_xlabel(ps.TIME_LABEL)
        a.set_ylabel(ps.FLUX_LABEL)
        a.set_title(r"\#362: Gaia", loc="left", fontsize=12)
        yy = ps.PPT * f["y"]
        b.axvspan(-f["hours"] / 2, f["hours"] / 2, color="0.88", zorder=0)
        b.plot(f["dt"][~f["dip"]], yy[~f["dip"]], "o", ms=3, color=ps.COLOURS[0])
        b.plot(f["dt"][f["dip"]], yy[f["dip"]], "o", ms=5, color=ps.COLOURS[3], zorder=3)
        b.set_xlim(-12, 12)
        b.xaxis.set_major_locator(plt.FixedLocator([-12, -6, 0, 6, 12]))
        b.set_xlabel("Hours from predicted eclipse")
        b.set_title("ASAS-SN's time, DR4's period", loc="left", fontsize=12)
        ps.save(fig, "ebo01_362_fold.pdf")


def fold_numbers(f: dict) -> dict:
    """The fold's numbers for the book (``eboThreeSixtyTwo…``)."""
    dimmings = np.flatnonzero(f["dip"])
    near = np.flatnonzero(f["inside"] & ~f["dip"])
    offsets = ", ".join(f"${f['dt'][i]:+.1f}$" for i in dimmings[np.argsort(f["dt"][dimmings])])
    return {"eboThreeSixtyTwoEpochs": len(f["t"]), "eboThreeSixtyTwoDips": f["n_dip"],
            "eboThreeSixtyTwoInEclipse": f["n_in"], "eboThreeSixtyTwoOffsets": offsets,
            "eboThreeSixtyTwoDeepest": f"{-1e3 * f['y'][dimmings].min():.0f}" if dimmings.size else "--",
            "eboThreeSixtyTwoHours": f"{f['hours']:.1f}", "eboThreeSixtyTwoFoldChance": known.support.sci(f["chance"]),
            "eboThreeSixtyTwoCycles": f"{f['cycles'][dimmings].max():.0f}" if dimmings.size else "--",
            "eboThreeSixtyTwoFlatInside": len(near),
            "eboThreeSixtyTwoFlatCycles": ", ".join(dict.fromkeys(f"{f['cycles'][i]:.0f}" for i in near)) or "--",
            "eboThreeSixtyTwoFlatSlack": ", ".join(dict.fromkeys(f"{f['half'][i] - f['hours'] / 2 - MARGIN_HOURS:.1f}" for i in near))
            or "--",
            "eboThreeSixtyTwoSpan": f"{f['dt'][dimmings].max() - f['dt'][dimmings].min():.1f}" if dimmings.size else "--",
            "eboThreeSixtyTwoDriftHours": f"{f['half'][dimmings].max() - f['hours'] / 2 - MARGIN_HOURS:.1f}"
            if dimmings.size else "--",
            "eboMarginHours": f"{MARGIN_HOURS:.0f}"}


TESS_TIC = support.DATA / "eb_candidates" / "dr4" / "tic.npz"   # #362's TIC entry (``fetch``)
MASS_AREA = 260.0                                       # points² per M☉: each star's symbol, its area ∝ its mass
SYSTEMS = ("FiftyOne", "ThreeSixtyTwo")                 # the eclipsing binaries with a DR4 orbit (ebo02's rows)
ECLIPSE_WINDOW = 0.4                                    # d around each TESS eclipse its mid-time is fitted in


def fetch() -> None:
    """#362's TIC entry (by position, its Gaia id checked: ``tess.tic_match``) and every TESS sector's light curve,
    into study 116's folder (``eb_tess.LC``). Alexandre runs it: it reaches MAST."""
    from gaia_asteroseismology.observations import tess
    with np.load(support.DATA / "runs" / NAME / "merge" / "GaiaSource.npz") as f:
        k = int(np.flatnonzero(f["source_id"] == ASASSN_EA)[0])
        ra, dec = f["ra"][k:k + 1], f["dec"][k:k + 1]
    tic = tess.tic_match(np.array([ASASSN_EA]), ra, dec)
    TESS_TIC.parent.mkdir(parents=True, exist_ok=True)
    np.savez(TESS_TIC, **tic)
    for i, ok in zip(tic["ID"], tic["confirmed"], strict=True):
        files = tess.download_light_curves(int(i), eb_tess.LC / str(int(i))) if ok else []
        print(f"TIC {int(i)}: Gaia id {'confirmed' if ok else 'not confirmed'}, {len(files)} light curves", flush=True)


def tess_light(sid: int):
    """A star's TESS light curve (BJD_TDB − 2 450 000, relative flux, error), every sector together; None without."""
    for path in (eb_tess.OUT / "tic.npz", TESS_TIC):
        if not path.exists():
            continue
        with np.load(path) as z:
            hit = np.flatnonzero(z["source_id"] == sid)
            tic = int(z["ID"][hit[0]]) if hit.size else None
        lcs = eb_tess.load(tic) if tic else []
        if lcs:
            return tuple(np.concatenate([x[k] for x in lcs]) + (7000.0 if k == "t" else 0.0) for k in ("t", "y", "err"))
    return None


def dimming_shape(x, t0, d, w, s):
    """A symmetric eclipse: −d exp(−|(x − t₀)/w|^s) (depth d, width w, shape s: 2 a Gaussian, larger flatter)."""
    return -d * np.exp(-np.abs((x - t0) / w) ** s)


def eclipse_time(t, y, e, guess: float):
    """One eclipse's mid-time [d] and its error, depth, width and shape (``dimming_shape``)
    fitted within ``ECLIPSE_WINDOW`` of ``guess`` (started at the faintest point); None unless TESS covers both
    sides."""
    from scipy.optimize import curve_fit
    k = np.abs(t - guess) < ECLIPSE_WINDOW
    if k.sum() < 10:
        return None
    start = float(t[k][np.argmin(y[k])])
    if min((t[k] < start - 0.03).sum(), (t[k] > start + 0.03).sum()) < 4:
        return None
    try:
        p, c = curve_fit(dimming_shape, t[k], y[k],
                         p0=[start, -float(y[k].min()), 0.08, 2.0], sigma=e[k], maxfev=20000)
    except RuntimeError:
        return None
    return float(p[0]), float(np.sqrt(c[0, 0])), float(p[1]), abs(float(p[2])), float(p[3])


def tess_eclipses(light, period: float) -> dict:
    """Both eclipses in a TESS light curve and one period through all of them: the deeper eclipse from a box search
    at ``period``, the other from a second search with it masked; each covered eclipse timed (``eclipse_time``);
    then t = t₀,k + n P by weighted least squares (errors scaled up by √(χ²/dof) when it exceeds 1)."""
    from gaia_asteroseismology.observations import tess
    t, y, e = light
    first = eb_tess._t0_at(t, y, e, period, tess.DURATIONS)
    away = np.abs(known.f_period(t, first, period)) > 2 * ECLIPSE_WINDOW
    second = eb_tess._t0_at(t[away], y[away], e[away], period, tess.DURATIONS)
    fits = []
    for kind, ref in enumerate((first, second)):
        for n in range(int(np.floor((t.min() - ref) / period)), int(np.ceil((t.max() - ref) / period)) + 1):
            if (f := eclipse_time(t, y, e, ref + n * period)) is not None:
                fits.append((kind, n, *f))
    kind, n, tm, sig, depth, width, shape = (np.array(c) for c in zip(*fits, strict=True))
    design = np.vstack([kind == 0, kind == 1, n]).T.astype(float) / sig[:, None]
    coef, *_ = np.linalg.lstsq(design, tm / sig, rcond=None)
    chi2 = float(np.sum((tm / sig - design @ coef) ** 2))
    cov = np.linalg.inv(design.T @ design) * max(1.0, chi2 / max(len(tm) - 3, 1))
    deep = 0 if depth[kind == 0].mean() >= depth[kind == 1].mean() else 1
    return {"period": float(coef[2]), "period_error": float(np.sqrt(cov[2, 2])), "t0": (float(coef[0]), float(coef[1])),
            "depth": tuple(float(depth[kind == k].mean()) for k in (0, 1)),
            "width": tuple(float(width[kind == k].mean()) for k in (0, 1)),
            "shape": tuple(float(shape[kind == k].mean()) for k in (0, 1)),
            "t0_error": tuple(float(np.sqrt(cov[k, k])) for k in (0, 1)), "deep": deep, "count": len(tm)}


def eclipse_spacing(e, omega_deg):
    """What an orbit (e, ω, the primary's) predicts for its two eclipses: the phase from the primary's eclipse
    (θ = ν + ω = 90°, the primary behind) to the companion's (θ = 270°), from Kepler's equation
    M = E − e sin E, tan(E/2) = √((1−e)/(1+e)) tan(ν/2); and the second's length over the first's,
    (1 + e sin ω)/(1 − e sin ω) (each ∝ 1/the transverse speed, ∝ 1/(1 + e cos ν))."""
    e, w = np.asarray(e, float), np.radians(omega_deg)

    def mean_anomaly(theta):
        nu = np.radians(theta) - w
        big_e = 2 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(nu / 2))
        return (big_e - e * np.sin(big_e)) / (2 * np.pi)
    return (mean_anomaly(270.0) - mean_anomaly(90.0)) % 1, (1 + e * np.sin(w)) / (1 - e * np.sin(w))


def tess_numbers(row: dict, fold: dict, light) -> dict:
    """#362 in TESS (``eboThreeSixtyTwoTess…``): its two eclipses and one period (``tess_eclipses``), against DR4's
    period and what DR4's e and ω predict for the eclipses' spacing and lengths (``eclipse_spacing``, ``DRAWS``
    draws of e and ω within their errors: 16th–84th percentiles); and Gaia's dimmings on TESS's ephemeris, the eclipse
    ASAS-SN's epoch marks, each dimming's depth against TESS's eclipse shape at its hour."""
    t0, period, _ = ephemeris("ThreeSixtyTwo", row, light)
    ecl = tess_eclipses(light, float(row["period"]))
    deep = ecl["deep"]
    gaia_kind = int(np.argmin([abs(x - t0) for x in ecl["t0"]]))
    second = (ecl["t0"][1 - deep] - ecl["t0"][deep]) / ecl["period"] % 1
    rng = np.random.default_rng(SEED)
    es = np.clip(rng.normal(row["eccentricity"], row["eccentricity_error"], DRAWS), 0.0, 0.95)
    ws = rng.normal(row["arg_periastron"], row["arg_periastron_error"], DRAWS)
    phase, ratio = eclipse_spacing(es, ws)
    from gaia_asteroseismology.conventions import TIME_REFERENCE_JD
    tb = fold["t"] + TIME_REFERENCE_JD - 2_450_000.0
    dt = known.f_period(tb, t0, period)
    dimmings = np.flatnonzero(fold["dip"])
    dimmings = dimmings[np.argsort(dt[dimmings])]
    cycles = np.abs(np.round((tb[dimmings] - t0) / period))
    k = gaia_kind
    model = -1e3 * dimming_shape(dt[dimmings], 0.0, ecl["depth"][k], ecl["width"][k], ecl["shape"][k])
    drift = 1440 * np.hypot(ecl["period_error"] * cycles.max(), ecl["t0_error"][k])
    q = lambda x: "--".join(f"{v:.2f}" for v in np.percentile(x, [16, 84]))  # noqa: E731
    return {"eboThreeSixtyTwoTessPeriod": f"{ecl['period']:.6f}",
            "eboThreeSixtyTwoTessPeriodError": f"{ecl['period_error']:.6f}",
            "eboThreeSixtyTwoTessEclipses": ecl["count"],
            "eboThreeSixtyTwoTessPeriodSigma": f"{abs(row['period'] - ecl['period']) / row['period_error']:.1f}",
            "eboThreeSixtyTwoTessDeepDepth": f"{1e3 * ecl['depth'][deep]:.0f}",
            "eboThreeSixtyTwoTessOtherDepth": f"{1e3 * ecl['depth'][1 - deep]:.0f}",
            "eboThreeSixtyTwoTessPhase": f"{second:.3f}",
            "eboThreeSixtyTwoTessRatio": f"{ecl['width'][1 - deep] / ecl['width'][deep]:.2f}",
            "eboThreeSixtyTwoOrbitPhase": f"{np.median(phase):.2f}", "eboThreeSixtyTwoOrbitPhaseRange": q(phase),
            "eboThreeSixtyTwoOrbitRatio": f"{np.median(ratio):.2f}", "eboThreeSixtyTwoOrbitRatioRange": q(ratio),
            "eboThreeSixtyTwoGaiaEclipse": "shallower" if k != deep else "deeper",
            "eboThreeSixtyTwoTessOffsets": ", ".join(f"${24 * x:+.1f}$" for x in dt[dimmings]),
            "eboThreeSixtyTwoTessCycles": f"{cycles.min():.0f}--{cycles.max():.0f}",
            "eboThreeSixtyTwoTessMinutes": f"{max(drift, 1.0):.0f}",
            "eboThreeSixtyTwoGaiaDepths": ", ".join(f"{-1e3 * fold['y'][i]:.0f}" for i in dimmings),
            "eboThreeSixtyTwoTessModelDepths": ", ".join(f"{x:.0f}" for x in model)}


def ephemeris(name: str, row: dict, light) -> tuple[float, float, str]:
    """The mid-eclipse time (BJD − 2 450 000) and period [d] each fold uses, and where they come from: #51 TESS's own
    (its period, a box search's time); #362 TESS's own period and the time of the TESS eclipse ASAS-SN's epoch falls
    on (``tess_eclipses``), or without TESS, ASAS-SN's time and DR4's period. Gaia's photometry fixes neither."""
    from gaia_asteroseismology.conventions import TIME_REFERENCE_JD
    from gaia_asteroseismology.observations import tess
    if name == "FiftyOne":
        period = tess_periods()[NAMED[name]][0]
        t, y, e = light
        return eb_tess._t0_at(t, y, e, period, tess.DURATIONS), period, "TESS"
    t_asassn = asassn_ephemeris()[0] + TIME_REFERENCE_JD - 2_450_000.0
    if light is None:
        return t_asassn, float(row["period"]), "ASAS-SN + DR4"
    ecl = tess_eclipses(light, float(row["period"]))
    p = ecl["period"]
    t0 = min(ecl["t0"], key=lambda x: abs(((t_asassn - x) / p + 0.5) % 1 - 0.5))
    return t0, p, "TESS"


def orbit_paths(row: dict, m1: float, m2: float, nu):
    """Each star's position in the orbital plane [R☉] at true anomaly ``nu`` [rad]: x across the sky, z away from
    us, the primary at r₁ (cos θ, sin θ) with θ = ν + ω and r₁ = a₁ (1 − e²)/(1 + e cos ν), the companion opposite
    at a₂/a₁ the distance (a₁ = a M₂/(M₁+M₂), a₂ = a M₁/(M₁+M₂)). The primary is eclipsed at θ = 90°."""
    e, w = row["eccentricity"], np.radians(row["arg_periastron"])
    a = eb_tess.orbit_radius(row["period"], m1 + m2)
    r = (1 - e ** 2) / (1 + e * np.cos(nu))
    th = nu + w
    unit = np.array([np.cos(th), np.sin(th)])
    return a * m2 / (m1 + m2) * r * unit, -a * m1 / (m1 + m2) * r * unit


def draw_orbit(ax, row: dict, m1: float, m2: float, theta_deg: float = 0.0) -> None:
    """One system seen from above its orbit, us below: both orbits about the barycentre (+), the stars at
    θ = ``theta_deg`` (0: side by side, the largest velocity), symbols' areas ∝ mass, each mass written by its star."""
    import plot_style as ps
    nu = np.linspace(0, 2 * np.pi, 400)
    (x1, z1), (x2, z2) = orbit_paths(row, m1, m2, nu)
    ax.plot(x1, z1, color=ps.COLOURS[2], lw=1)
    ax.plot(x2, z2, color=ps.COLOURS[3], lw=1)
    now = np.radians(theta_deg - row["arg_periastron"])
    (p1, q1), (p2, q2) = orbit_paths(row, m1, m2, np.array([now]))
    ax.scatter(p1, q1, s=MASS_AREA * m1, color=ps.COLOURS[2], zorder=3, edgecolor="k", lw=0.5)
    ax.scatter(p2, q2, s=MASS_AREA * m2, color=ps.COLOURS[3], zorder=3, edgecolor="k", lw=0.5)
    ax.plot(0, 0, "+", color="k", ms=6)
    span = 1.18 * np.max(np.hypot(x2, z2))
    for (px, pz), m in (((p1[0], q1[0]), m1), ((p2[0], q2[0]), m2)):
        ax.annotate(rf"{m:.2f} $M_\odot$", (px, pz), xytext=(0, 11), textcoords="offset points", ha="center",
                    fontsize=10)
    ax.annotate("", xy=(-0.55 * span, -span), xytext=(-0.55 * span, -0.7 * span),
                arrowprops={"arrowstyle": "->", "color": "0.4"})
    ax.text(-0.5 * span, -0.9 * span, "to us", fontsize=9, color="0.4")
    ax.text(-span, span, rf"$P$ = {row['period']:.3f} d" + "\n" + rf"$e$ = {row['eccentricity']:.2f}", fontsize=10,
            va="top")
    bar = 5.0 if span < 30 else 10.0
    ax.plot([span - bar, span], [-span, -span], color="k", lw=1.5)
    ax.text(span - bar / 2, -0.93 * span, rf"{bar:.0f} $R_\odot$", ha="center", fontsize=9)
    ax.set_xlim(-span, span)
    ax.set_ylim(-1.05 * span, span)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_systems(rows: list[dict]) -> None:
    """ebo02: each eclipsing binary with a DR4 orbit, one row each: its orbit (``draw_orbit``), Gaia's and TESS's
    light curves on one time axis (TESS in 30-minute bins), and both folded on one ephemeris (``ephemeris``; TESS in
    10-minute bins of phase), in hours from mid-eclipse."""
    import matplotlib.pyplot as plt
    import plot_style as ps

    from gaia_asteroseismology.observations.common_dimming import in_common_windows
    by = {r["source_id"]: r for r in rows}
    names = [n for n in SYSTEMS if NAMED[n] in by]
    gaia = dict(zip(names, known.curves(np.array([NAMED[n] for n in names])), strict=True))
    with ps.style():
        fig, axes = plt.subplots(len(names), 3, figsize=(ps.WIDTH, 2.6 * len(names) + 0.3),
                                 gridspec_kw={"width_ratios": (1.15, 1.4, 1.0)}, squeeze=False)
        for (o, a, b), name in zip(axes, names, strict=True):
            sid, row = NAMED[name], by[NAMED[name]]
            draw_orbit(o, row, row["m1"], float(row["m2"][1]))
            o.set_title(rf"\#{row['rank']}", loc="left", fontsize=12)
            tg, yg = gaia[name]
            xg, yy, win = ps.bjd(tg), ps.PPT * yg, in_common_windows(tg)
            _, _, red = known._dimmed_epochs(yy, win)
            light = tess_light(sid)
            t0, period, source = ephemeris(name, row, light)
            low = yy.min()
            if light is not None:
                xb, yb = eb_tess._binned(light[0], ps.PPT * light[1], 30 / 1440)
                a.plot(xb, yb, ".", ms=1.5, color=ps.COLOURS[6], rasterized=True, label="TESS")
                hx, hy = eb_tess._binned(24 * known.f_period(light[0], t0, period), ps.PPT * light[1], 1 / 6)
                b.plot(hx, hy, "-", lw=1.4, color=ps.COLOURS[6], label="TESS")
                low = min(low, np.nanmin(yb))
            known._points(a, xg, yy, win, red)
            known._points(b, 24 * known.f_period(xg, t0, period), yy, win, red)
            ylim = (1.12 * low, 0.15 * abs(low) + 5)
            a.set_ylim(ylim)
            b.set_ylim(ylim)
            b.set_xlim(-12, 12)
            b.xaxis.set_major_locator(plt.FixedLocator([-12, -6, 0, 6, 12]))
            a.set_title("Gaia" + (" and TESS" if light is not None else " (TESS to fetch)"), loc="left", fontsize=12)
            b.set_title("TESS's ephemeris" if source == "TESS" else source, loc="left", fontsize=12)
            a.set_ylabel(ps.FLUX_LABEL)
        from matplotlib.lines import Line2D
        axes[0, 1].legend(handles=[Line2D([], [], ls="", marker="o", ms=4, color=ps.COLOURS[0], label="Gaia"),
                                   Line2D([], [], ls="", marker="o", ms=5, color=ps.COLOURS[3], label="Gaia dimmings"),
                                   Line2D([], [], ls="", marker=".", ms=6, color=ps.COLOURS[6], label="TESS")],
                          loc="center", bbox_to_anchor=(0.5, 0.45), frameon=False, fontsize=9,
                          handletextpad=0.2)
        axes[-1, 1].set_xlabel(ps.TIME_LABEL)
        axes[-1, 2].set_xlabel("Hours from eclipse")
        ps.save(fig, "ebo02_systems.pdf")


def main() -> dict:
    out = read()
    rows = orbits(out)
    tess = tess_periods()
    asassn = json.loads(support.NUMBERS_JSON.read_text())["kvSurveyAsassnEaPeriod"]   # study 113's
    eclipse = {sid: (p, r"$^\dagger$" if suspect else "") for sid, (p, suspect) in tess.items()}
    eclipse[NAMED["ThreeSixtyTwo"]] = (str(asassn), "$^a$")             # as ASAS-SN gives it
    orbit_table(rows, eclipse)
    nums = numbers(out, rows, tess)
    r362 = next(r for r in rows if r["source_id"] == ASASSN_EA)
    fold = fold_362(r362, float(r362["m2"][1]))
    draw_fold_362(fold)
    nums.update(fold_numbers(fold))
    light = tess_light(ASASSN_EA)
    if light is not None:
        nums.update(tess_numbers(r362, fold, light))
    draw_systems(rows)
    for r in rows:
        print(f"#{r['rank']} {r['solution_type']}: P {r['period']:.4f} d, K1 {r['semi_amplitude_primary']:.1f} km/s, "
              f"f(M) {r['f']:.4f}, M1 {r['m1']:.2f}, M2 {np.round(r['m2'], 3)}")
    print(nums)
    support.replace_numbers("ebo", nums)
    return nums


if __name__ == "__main__":
    if "--read" in sys.argv[1:]:
        read()
    elif "--fetch" in sys.argv[1:]:
        fetch()
    else:
        main()
