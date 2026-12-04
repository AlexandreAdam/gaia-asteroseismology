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
never observed it. #362's Gaia dips fall at the mid-eclipse ASAS-SN's epoch and DR4's period predict (``fold_362``,
figure ebo01): no free parameter. M₂'s range draws K₁ and e from DR4's errors and M₁ with ``M1_SPREAD`` (assumed). Numbers ``ebo…``.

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
    plus the period's error times the cycles from ASAS-SN's epoch. The chance that the dips fall there regardless: the
    windows' mean share of the period, raised to the number of dips in them (binomial)."""
    from scipy import stats

    from gaia_asteroseismology.observations.common_dips import in_common_windows
    (t, y), = known.curves(np.array([ASASSN_EA]))
    t0, p_asassn = asassn_ephemeris()
    ph = known.physics(known.candidates(), known.fetched(), [ASASSN_EA])[ASASSN_EA]
    hours = eclipse_hours(row, float(ph["radius_flame"]), float(ph["mass_flame"]), m2)
    period, sigma = row["period"], row["period_error"]
    dt = 24 * known.f_period(t, t0, period)                             # h from the nearest predicted mid-eclipse
    cycles = np.abs(np.round((t - t0) / period))
    half = hours / 2 + MARGIN_HOURS + 24 * sigma * cycles
    _, _, dip = known._dips(1e3 * y, in_common_windows(t))
    inside = np.abs(dt) <= half
    share = float(np.mean(2 * half[dip] / (24 * period))) if dip.any() else 0.0
    n_in = int((dip & inside).sum())
    return {"t": t, "y": y, "dt": dt, "dip": dip, "inside": inside, "half": half, "hours": hours, "t0": t0,
            "p_asassn": p_asassn, "cycles": cycles, "n_in": n_in, "n_dip": int(dip.sum()),
            "chance": float(stats.binom.sf(n_in - 1, int(dip.sum()), share)) if n_in else 1.0}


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
    dips = np.flatnonzero(f["dip"])
    near = np.flatnonzero(f["inside"] & ~f["dip"])
    offsets = ", ".join(f"${f['dt'][i]:+.1f}$" for i in dips[np.argsort(f["dt"][dips])])
    return {"eboThreeSixtyTwoEpochs": len(f["t"]), "eboThreeSixtyTwoDips": f["n_dip"],
            "eboThreeSixtyTwoInEclipse": f["n_in"], "eboThreeSixtyTwoOffsets": offsets,
            "eboThreeSixtyTwoDeepest": f"{-1e3 * f['y'][dips].min():.0f}" if dips.size else "--",
            "eboThreeSixtyTwoHours": f"{f['hours']:.1f}", "eboThreeSixtyTwoFoldChance": known.support.sci(f["chance"]),
            "eboThreeSixtyTwoCycles": f"{f['cycles'][dips].max():.0f}" if dips.size else "--",
            "eboThreeSixtyTwoFlatInside": len(near),
            "eboThreeSixtyTwoFlatCycles": ", ".join(dict.fromkeys(f"{f['cycles'][i]:.0f}" for i in near)) or "--",
            "eboThreeSixtyTwoFlatSlack": ", ".join(dict.fromkeys(f"{f['half'][i] - f['hours'] / 2 - MARGIN_HOURS:.1f}" for i in near))
            or "--",
            "eboThreeSixtyTwoSpan": f"{f['dt'][dips].max() - f['dt'][dips].min():.1f}" if dips.size else "--",
            "eboThreeSixtyTwoDriftHours": f"{f['half'][dips].max() - f['hours'] / 2 - MARGIN_HOURS:.1f}"
            if dips.size else "--",
            "eboMarginHours": f"{MARGIN_HOURS:.0f}"}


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
    for r in rows:
        print(f"#{r['rank']} {r['solution_type']}: P {r['period']:.4f} d, K1 {r['semi_amplitude_primary']:.1f} km/s, "
              f"f(M) {r['f']:.4f}, M1 {r['m1']:.2f}, M2 {np.round(r['m2'], 3)}")
    print(nums)
    support.replace_numbers("ebo", nums)
    return nums


if __name__ == "__main__":
    if "--read" in sys.argv[1:]:
        read()
    else:
        main()
