"""The population models of the law's fit: each a named set of declared assumptions, swappable on the same per-star
output (design T1_production_rehearsal_and_dr4_first_look.md §2b; T1_model_simplification.md WP6, WP13; lab notebook
A63, test (c)).

The fit (``exponent_fit``) maximises Σ_n log Z_n(θ) + log p(θ). A population model M may change three things and
nothing else, so that every star's stored output (grid cells, Gaussian mixtures, weighted draws) serves every model:

* **parameters held fixed** (``fixed``): e.g. the Δν relation at the textbook's (option A), or no metallicity terms;
* **the star's term in y** (``contamination``): a share ε of the stars drawn from a broad component, the law's
  prediction for the star widened by W dex in both log ν_max and log Δν,

      Z_n = (1 − ε) ∫ L_n(y) N(y; m_n, C_n) dy + ε ∫ L_n(y) N(y; m_n, C_n + W² I) dy,

  with (m_n, C_n) the law's prediction given star n's measurements (``exponent_fit``'s), so that a star far off the law
  (an LSP's capture, a misclassified star, a wrong luminosity) is explained by the broad component instead of widening
  the law (A59: σ_M from 0.08 to 1.4 dex). ε is fitted (as logit ε, after ``exponent_fit.NAMES``, under a weak prior
  N(logit ε₀, w_ε²)) or held fixed. The cut on the measured (l̂, τ̂) is unchanged: the component is in y alone;
* **priors on θ** (``mass_spread_prior``): the mass spread's, ln σ_M ~ N(ln σ₀, w²) (isochrones and Kepler's masses).

Every model states its assumptions in words, keyed (``BASELINE_ASSUMPTIONS``; a model replaces the baseline's by key
and adds its own), so that what each model assumes, and how it differs from the baseline, is printed by ``describe`` and
tabulated in the model book by ``latex_table`` (``docs/update_population_models.py``). ``MODELS`` is the menu for DR4.

Symbols
-------
=====================  ==========  ===============================================================
code                   math        meaning
=====================  ==========  ===============================================================
``share``              ε           the contaminants' share (None: fitted)
``width``              W           the broad component's widening of the law's prediction [dex]
``share_prior``        ε₀, w_ε     the fitted share's prior: logit ε ~ N(logit ε₀, w_ε²)
``mass_spread_prior``  σ₀, w       ln σ_M ~ N(ln σ₀, w²) (σ₀ in dex, w in e-folds)
``fixed``              —           parameters of θ held at given values
=====================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B6, "The population", section "The population models".
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .exponent_fit import NAMES, NO_METALLICITY, TEXTBOOK

BASELINE_ASSUMPTIONS = {
    "relations": "ν_max and Δν are power laws of g, ρ̄ and T_eff (and [Fe/H] where measured), offset from the solar "
                 "values by f; exponents and offsets fitted.",
    "scatter": "Each relation has a Gaussian intrinsic scatter s, the same for every star, fitted.",
    "membership": "Every star follows the law: no contaminants (an LSP's capture, a misclassified star, a wrong "
                  "luminosity).",
    "mass": "log M Gaussian, its mean linear in [Fe/H] (slope k); its spread σ_M fitted under a flat prior.",
    "luminosity": "log L Gaussian (μ_l, σ_l): the kept stars' parent population.",
    "temperature": "log T_eff linear in log L along the giant branch, with Gaussian scatter.",
    "metallicity": "[Fe/H] Gaussian, linear in log L; its terms (γ_ν, γ_Δ, k) fitted where [Fe/H] is measured, zero "
                   "where no star has it.",
    "measurements": "L̂, T̂ and [Fe/H] measured with Gaussian errors (each star's covariance where given); a share η of "
                    "luminosity outliers with extra variance.",
    "selection": "The cut on the measured (L̂, T̂) modelled when the survey gives its box; a cut depending on ν_max "
                 "through the amplitude (ŝ_G) is not.",
    "priors": "Weak Gaussian priors on the exponents, offsets and scatters about the textbook law.",
}


@dataclass(frozen=True)
class Contamination:
    """The broad component (module docstring): ``share`` ε (None: fitted under ``share_prior``), ``width`` W [dex]."""

    share: float | None = None
    width: float = 1.0
    share_prior: tuple = (0.05, 1.5)            # logit ε ~ N(logit 0.05, 1.5²): ε from ~1 % to ~25 % within 1σ

    def __post_init__(self):
        if self.share is not None and not 0.0 < self.share < 1.0:
            raise ValueError(f"contamination share {self.share}: must be in (0, 1)")
        if self.width <= 0:
            raise ValueError(f"contamination width {self.width}: must be > 0 dex")


@dataclass(frozen=True)
class LawModel:
    """One population model (module docstring): ``name``, a one-line ``summary``, ``assumptions`` replacing or adding
    to the baseline's by key, ``fixed`` parameters, the ``contamination`` component, the ``mass_spread_prior``."""

    name: str
    summary: str
    assumptions: dict = field(default_factory=dict)
    fixed: dict = field(default_factory=dict)
    contamination: Contamination | None = None
    mass_spread_prior: tuple | None = None       # (σ₀ [dex], w [e-folds of σ_M])

    def __post_init__(self):
        unknown = [k for k in self.fixed if k not in NAMES]
        if unknown:
            raise ValueError(f"model {self.name}: unknown parameters {unknown} in fixed")

    @property
    def extra_names(self) -> tuple:
        """The parameters this model adds after ``exponent_fit.NAMES``."""
        return ("logit_eps",) if self.contamination is not None and self.contamination.share is None else ()

    def extra_start(self) -> list:
        c = self.contamination
        return [float(np.log(c.share_prior[0] / (1 - c.share_prior[0])))] if self.extra_names else []

    def log_shares(self, th):
        """(log(1 − ε), log ε) from θ (JAX-traceable), or None without contamination."""
        import jax.numpy as jnp
        from jax.nn import log_sigmoid
        c = self.contamination
        if c is None:
            return None
        if c.share is not None:
            return jnp.log1p(-c.share), jnp.log(c.share)
        t = th[len(NAMES)]
        return log_sigmoid(-t), log_sigmoid(t)

    def log_prior(self, th):
        """The model's own priors on θ (JAX-traceable): the fitted share's and the mass spread's."""
        import jax.numpy as jnp
        lp = jnp.asarray(0.0)
        if self.extra_names:
            e0, w = self.contamination.share_prior
            lp = lp - 0.5 * ((th[len(NAMES)] - np.log(e0 / (1 - e0))) / w) ** 2
        if self.mass_spread_prior is not None:
            s0, w = self.mass_spread_prior
            lp = lp - 0.5 * ((th[NAMES.index("log_sig_M")] - np.log(s0)) / w) ** 2
        return lp

    def all_assumptions(self) -> dict:
        """The baseline's assumptions with this model's replacing or adding by key."""
        return {**BASELINE_ASSUMPTIONS, **self.assumptions}


def contaminated(model: LawModel, share: float | None = None, width: float = 1.0) -> LawModel:
    """``model`` with the broad component (module docstring), ε fitted unless ``share`` is given."""
    c = Contamination(share=share, width=width)
    how = f"a share ε = {share:g}" if share is not None else (f"a share ε fitted (prior: logit ε ~ N(logit "
                                                               f"{c.share_prior[0]:g}, {c.share_prior[1]:g}²))")
    return replace(model, name=f"{model.name}+contamination" + ("" if share is None else f"{share:g}"),
                   summary=f"{model.summary}; {how} of contaminants",
                   assumptions={**model.assumptions,
                                "membership": f"Most stars follow the law; {how} are drawn from a broad component, the "
                                              f"law's prediction widened by {width:g} dex in log ν_max and log Δν "
                                              "alike (symmetric: one-sided contaminants, such as an LSP's captures "
                                              "pulling ν_max low, are only covered by its width)."},
                   contamination=c)


def with_mass_prior(model: LawModel, sigma0: float = 0.1, width: float = 0.5) -> LawModel:
    """``model`` with a prior on the mass spread, ln σ_M ~ N(ln σ0, width²) (study 76's test (a): 0.1 dex, a factor
    e^0.5 ≈ 1.65)."""
    return replace(model, name=f"{model.name}+mass_prior", summary=f"{model.summary}; the mass spread held near "
                   f"{sigma0:g} dex", mass_spread_prior=(sigma0, width),
                   assumptions={**model.assumptions,
                                "mass": f"log M Gaussian, its mean linear in [Fe/H]; its spread σ_M near {sigma0:g} dex "
                                        f"(isochrones and Kepler's masses): ln σ_M ~ N(ln {sigma0:g}, {width:g}²)."})


def dnu_textbook(model: LawModel) -> LawModel:
    """``model`` with the Δν relation out of the law (T1_model_simplification.md option A): its exponents and offset
    held at the textbook's, its scatter fitted, Δν a nuisance tied to ν_max."""
    held = {k: TEXTBOOK[k] for k in ("a_rho", "b_dnu", "f_dnu")}
    return replace(model, name=f"{model.name}+dnu_textbook", summary=f"{model.summary}; Δν's relation held at the "
                   "textbook's", fixed={**model.fixed, **held, "gamma_dnu": 0.0},
                   assumptions={**model.assumptions,
                                "dnu": "The Δν relation is not measured: a_ρ = ½, b_Δ = 0, f_Δ = 0, γ_Δ = 0 (the "
                                       "textbook's, to be replaced by Kepler's calibration), its scatter fitted."})


def without_metallicity(model: LawModel) -> LawModel:
    """``model`` with no metallicity terms even where [Fe/H] is measured (a control on the metallicity's effect)."""
    return replace(model, name=f"{model.name}+no_feh", summary=f"{model.summary}; no metallicity terms",
                   fixed={**model.fixed, **NO_METALLICITY},
                   assumptions={**model.assumptions,
                                "metallicity": "[Fe/H] plays no part: γ_ν = γ_Δ = k = 0 even where it is measured."})


BASELINE = LawModel("baseline", "the law")
MODELS = {m.name: m for m in (
    BASELINE,
    contaminated(BASELINE),
    contaminated(BASELINE, share=0.05),
    with_mass_prior(BASELINE),
    with_mass_prior(contaminated(BASELINE)),
    with_mass_prior(contaminated(BASELINE, share=0.05)),          # study 76's test (c), as run on the rehearsal
    dnu_textbook(contaminated(BASELINE)),
    without_metallicity(contaminated(BASELINE)),
)}


def describe(model: LawModel) -> str:
    """The model's assumptions in words, those differing from the baseline marked."""
    lines = [f"{model.name}: {model.summary}"]
    for k, v in model.all_assumptions().items():
        mark = "*" if k in model.assumptions else " "
        lines.append(f" {mark} {k}: {v}")
    if model.fixed:
        lines.append("   fixed: " + ", ".join(f"{k} = {v:g}" for k, v in model.fixed.items()))
    return "\n".join(lines)


def _tex(s: str) -> str:
    out = s.replace("&", r"\&").replace("%", r"\%")
    for a, b in (("ν_max", r"$\nu_{\max}$"), ("Δν", r"$\Delta\nu$"), ("ρ̄", r"$\bar\rho$"), ("T_eff", r"$T_{\rm eff}$"),
                 ("σ_M", r"$\sigma_M$"), ("ε", r"$\varepsilon$"), ("γ_ν", r"$\gamma_\nu$"), ("γ_Δ", r"$\gamma_\Delta$"),
                 ("a_ρ", r"$a_\rho$"), ("b_Δ", r"$b_\Delta$"), ("f_Δ", r"$f_\Delta$"), ("μ_l", r"$\mu_l$"),
                 ("σ_l", r"$\sigma_l$"), ("L̂", r"$\hat L$"), ("T̂", r"$\hat T$"), ("ŝ_G", r"$\hat s_G$"),
                 ("η", r"$\eta$"), ("ln", r"$\ln$"), ("≈", r"$\approx$"), ("²", r"$^2$"), ("½", r"$\frac12$")):
        out = out.replace(a, b.replace("_", "\0"))            # math's subscripts kept apart from text's
    return out.replace("_", r"\_").replace("\0", "_")


def latex_table(models=None) -> str:
    """The menu as two LaTeX tables for the model book: the baseline's assumptions, and each model's changes."""
    models = list((models or MODELS).values()) if isinstance(models or MODELS, dict) else list(models)
    rows = [r"\begin{tabularx}{\textwidth}{l X}", r"\toprule", r"assumption & the baseline \\", r"\midrule"]
    rows += [f"{k} & {_tex(v)} \\\\" for k, v in BASELINE_ASSUMPTIONS.items()]
    rows += [r"\bottomrule", r"\end{tabularx}", "", r"\medskip", "",
             r"\begin{tabularx}{\textwidth}{l X}", r"\toprule", r"model & what it changes \\", r"\midrule"]
    for m in models:
        if not m.assumptions:
            continue
        change = "; ".join(f"\\emph{{{k}}}: {_tex(v)}" for k, v in m.assumptions.items())
        rows.append(f"\\code{{{_tex(m.name)}}} & {change} \\\\")
    rows += [r"\bottomrule", r"\end{tabularx}"]
    return "% generated by docs/update_population_models.py from population_inference.law_models: do not edit\n" + \
        "\n".join(rows) + "\n"
