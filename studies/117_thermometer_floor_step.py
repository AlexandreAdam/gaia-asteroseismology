"""
Study 117: the step at 3 800 K in the thermometer's temperatures, and its cause (2026-12-03).

On DR4 (thermometer v1 and v2) the number of fitted stars per kelvin halves across 3 790–3 800 K: a vertical edge on
the HR diagram, stars pushed from just above 3 800 K to just below it. The thermometer's likelihood for a star's
magnitudes m_b in bands b, at a grid node (T, A₀), with c = M_bol + μ the one offset common to every band (module
docstring of ``stars.thermometer``), is

    m_b = c − t_b(T, A₀) + ε_b,      ε_b ~ N(0, σ_b²),      σ_b² = e_b² + f_b(T)² + (v_b rms_G)²,

e_b the reported error, f_b the model's floor, v_b the variability term. With c integrated out under a flat prior, and
r_b = m_b + t_b, w_b = 1/σ_b²,

    L(T, A₀) = (2π)^{−(n−1)/2} (Π_b σ_b)^{−1} (Σ_b w_b)^{−1/2} exp(−χ²/2),
    χ² = Σ_b w_b r_b² − (Σ_b w_b r_b)² / Σ_b w_b.

The code keeps −χ²/2 − ½ log Σ_b w_b and drops −Σ_b log σ_b. That is exact when the σ_b do not depend on (T, A₀); but
the floors do: below ``COOL`` = 3 800 K they are larger for G, BP and RP (0.05, 0.08, 0.03 mag against 0.02, 0.03,
0.02). Every star is then given Σ_b log(σ_b,cool/σ_b,warm) more log likelihood below 3 800 K than it should have
(≈ 2.3 nats for a bright star, ≈ 2.0 once the −½ log Σ w term is counted), on top of the smaller χ² the larger floors
give: a star whose fit is about as good either side lands below the boundary.

What it measures:

  (a) the step on DR4: thermometer v2's fitted stars per 5 K bin from 3 500 to 4 100 K, the mean density 3 740–3 790 K
      and 3 800–3 850 K, and their ratio;
  (b) a simulation with the answer known (three arms: as the code is; with −Σ_b log σ_b(T) restored; restored and the
      floors ramped linearly over 3 600–4 000 K, the code since 2026-12-03, ``thermometer.floors``): ``N_SIM`` giants with T_eff uniform over 3 650–3 950 K (log g 1.0, [Fe/H]
      −0.2, A₀ 0.3, log L 2.6, reported errors 5 mmag), their magnitudes drawn from the thermometer's own tables and
      scattered at its own floors, fitted (``stars.thermometer.fit_star``) as the code is and with −Σ_b log σ_b(T)
      restored: the share fitted below 3 800 K against the true share, and, for the stars truly at 3 810–3 900 K, the
      share fitted below 3 800 K and the median bias.

Outputs: ``figures/tf01_floor_step.pdf`` (the two panels), numbers ``tfl``. Reads thermometer v2's slim copy
(``data/runs/dr4-thermometer-v2/slim/thermometer.npz``) and MARCS's tables (``data/bc_marcs``). Laptop, a minute.

Reference: the DR4 book, the thermometer chapter, "A step at 3 800 K"; the model book's B12.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study_support as support  # noqa: E402

N_SIM = 1000
SIM = {"logg": 1.0, "feh": -0.2, "a0": 0.3, "ell": 2.6, "mu": 10.0, "err": 0.005, "t_lo": 3650.0, "t_hi": 3950.0}
SLIM = support.DATA / "runs" / "dr4-thermometer-v2" / "slim" / "thermometer.npz"


STEP_AT = 3800.0              # K: where the floors jumped before 2026-12-03 (the old ``COOL``)


def step_floors(teff) -> dict:
    """The floors as they were before 2026-12-03: ``FLOORS_COOL`` below ``STEP_AT``, ``FLOORS`` above (the jump)."""
    from gaia_asteroseismology.stars import thermometer as th
    cool = np.asarray(teff, float) < STEP_AT
    return {b: np.where(cool, th.FLOORS_COOL[b], th.FLOORS[b]) for b in th.BANDS}


def arms():
    """The three versions of the fit (module docstring), each as (floors function, posterior function) to put in the
    thermometer for the fit: as the code was; the term restored, the floors still stepped; the code now (the term
    restored and the floors ramped, ``thermometer.floors``)."""
    import functools

    from gaia_asteroseismology.stars import thermometer as th
    return {"as_is": (step_floors, functools.partial(th._posterior, normalise=False)),
            "fixed": (step_floors, th._posterior),
            "ramped": (th.floors, th._posterior)}


def simulate(seed: int = 117) -> dict:
    """(b) of the module docstring: the fitted T_eff of the simulated giants, as the code is and with the term."""
    from gaia_asteroseismology.stars import thermometer as th
    from gaia_asteroseismology.stars.synthetic_photometry import SyntheticPhotometry
    model = th.PhotometricModel(SyntheticPhotometry(support.DATA / "bc_marcs"))
    rng = np.random.default_rng(seed)
    t_true = rng.uniform(SIM["t_lo"], SIM["t_hi"], N_SIM)
    tab = model.tables(SIM["logg"], SIM["feh"])
    ia = int(np.argmin(abs(model.a0 - SIM["a0"])))
    c = th.MBOL_SUN - 2.5 * SIM["ell"] + SIM["mu"]
    plx = 1000 / 10 ** (SIM["mu"] / 5 + 1)
    original = (th.floors, th._posterior)
    versions = arms()
    out = {name: np.zeros(N_SIM) for name in versions}
    try:
        for k, t in enumerate(t_true):
            i = int(np.argmin(abs(model.teff - t)))
            scatter = {b: float(v) for b, v in step_floors(t).items()}     # the data as before (the same draws)
            mags = {b: c - tab[b][i, ia] + rng.normal(0, scatter[b]) for b in th.BANDS}
            errs = {b: SIM["err"] for b in th.BANDS}
            for name, (fl, post) in versions.items():
                th.floors, th._posterior = fl, post
                f = th.fit_star(model, mags, errs, plx, 0.02 * plx, th.ExtinctionPrior(SIM["a0"], 0.1),
                                feh=SIM["feh"], photometric_system="Gaia DR3", zero_point_applied=True)
                out[name][k] = f.teff
    finally:
        th.floors, th._posterior = original
    return {"t_true": t_true, **out}


def main():
    import matplotlib.pyplot as plt
    import plot_style as ps
    nums = {}
    with np.load(SLIM) as z:
        ok = z["status"] == 0
        teff = np.asarray(z["teff"], float)[ok]
    edges = np.arange(3500, 4105, 5)
    h, _ = np.histogram(teff, edges)
    below = np.mean(h[(edges[:-1] >= 3740) & (edges[:-1] < 3790)])
    above = np.mean(h[(edges[:-1] >= 3800) & (edges[:-1] < 3850)])
    nums.update(tflBelow=f"{below:,.0f}".replace(",", r"\,"), tflAbove=f"{above:,.0f}".replace(",", r"\,"),
                tflRatio=f"{below / above:.1f}")
    sim = simulate()
    t = sim["t_true"]
    hot = (t > 3810) & (t < 3900)
    nums.update(tflSimStars=f"{N_SIM:,}".replace(",", r"\,"), tflSimTrueBelow=f"{np.mean(t < 3800):.2f}")
    for name, word in (("as_is", "AsIs"), ("fixed", "Fixed"), ("ramped", "Ramped")):
        v = sim[name]
        nums.update({f"tfl{word}Below": f"{np.mean(v < 3800):.2f}",
                     f"tfl{word}Pulled": f"{100 * np.mean(v[hot] < 3800):.0f}",
                     f"tfl{word}Bias": f"{np.median((v - t)[hot]):+.0f}"})
    with ps.style():
        fig, ax = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.3))
        ax[0].stairs(h / 1e3, edges, color=ps.COLOURS[0], lw=1.6)
        ax[0].axvline(STEP_AT, color=ps.COLOURS[3], ls="--", lw=1.2, label="Floors' step, 3 800 K")
        ax[0].set(xlabel=r"Fitted $T_{\rm eff}$ [K]", ylabel=r"Stars per 5 K [$10^3$]", xlim=(4100, 3500))
        ax[0].set_title("(a) DR4, thermometer v2", fontsize=12)
        ax[0].legend(fontsize=9, loc="upper right")
        bins = np.arange(3640, 3965, 20)
        ax[1].hist(t, bins, histtype="stepfilled", color="0.85", label="True")
        ax[1].hist(sim["as_is"], bins, histtype="step", color=ps.COLOURS[3], lw=1.8, label="Fitted, as is")
        ax[1].hist(sim["fixed"], bins, histtype="step", color=ps.COLOURS[0], lw=1.8, ls="--",
                   label=r"With $-\sum_b\log\sigma_b$")
        ax[1].hist(sim["ramped"], bins, histtype="step", color=ps.COLOURS[1], lw=2.0,
                   label=r"With $-\sum_b\log\sigma_b$, floors ramped")
        ax[1].axvline(3800, color="0.4", ls=":", lw=1)
        ax[1].set(xlabel=r"$T_{\rm eff}$ [K]", ylabel="Simulated giants", xlim=(3960, 3640), ylim=(0, 150))
        ax[1].set_title("(b) Simulated giants", fontsize=12)
        ax[1].legend(fontsize=8, loc="upper left", ncol=2)
        ps.save(fig, "tf01_floor_step.pdf")
    support.replace_numbers("tfl", nums)
    print(nums)
    return nums


if __name__ == "__main__":
    main()
