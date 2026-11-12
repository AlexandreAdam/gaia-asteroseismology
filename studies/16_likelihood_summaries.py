"""
Step 16: can a mixture summarise one star's one-mode likelihood well enough? (M5c, design D12)

Realistic stars (the self-challenge set's Gaia sampling, Gaussian noise, the inference's own likelihood with
the amplitude by Laplace) are analysed under the one-mode class. The class lives in three regions, each in
the coordinates where the interim prior p₀ (the simulator's generator) is flat:

    coherent      u = ln P,              (ν, Γ) = (e^{−u}, 0)                   p₀ = f_c / Δ_P
    red noise     u = ln t,              (ν, Γ) = (0, 1/(π e^{u}))              p₀ = f_r / Δ_P
    resolved      u = (ln P, ln Q),      ν = e^{−u₁}, Γ = ν / √(e^{2u₂} − ¼)     p₀ = f_s / (Δ_P Δ_Q)

with (f_c, f_r, f_s) = (0.125, 0.75, 0.125), P and t in [5, 1000] d, Q in [1.5, 100].

Reference: importance sampling, independent of what the summaries are fitted to, from a proposal that is piecewise constant on a three-level scan of every region
(a coarse alias-complete scan, ln Q in steps of 0.2; a zoom into the 15 best cells of each region, which finds peaks narrower than
the scan's step and re-tiles their cells at a quarter of the peak's width; then the cells holding 99.9 % of
the mass split again), mixed with p₀:
N_ref = 2^15 points, weights w = L p₀ / q, log Z₀ = log mean w. The per-star step's own output, to which the
summaries are fitted and from which the points are resampled, is a second, independent draw of 2^13 points
from the same proposal, with its own estimate of Z₀ (so its Monte Carlo error is part of what is tested).
Population priors whose reweighted reference has N_eff < 300 are left out for that star. Its evidence under any population prior is
Z(Λ) = Z₀ Σ w r / Σ w with r = p(u | Λ) / p₀(u).

Summaries q̂ of the posterior under p₀, fitted to the per-star set by EM:

    q̂ = a p₀ + (1 − a) Σ_r m_r q_r,

a prior component of weight a (it follows a flat posterior and covers every tail), and per region a mixture
q_r with one component per peak (peaks: the heaviest scan cells at least 0.05 apart in u, up to 6 per
region), a, m_r and the mixtures fitted jointly; a is set to 0 unless the prior component improves the
weighted log-likelihood by 2 nats. Three families for q_r: Gaussian, Student-t with ν chosen per region from
{3, 6, 12, ∞} by weighted likelihood, and the adaptive histogram (``HistogramSummary``: a piecewise-constant
density with bins at weighted quantiles merged with equal-width bins, autoregressive in (ln P, ln Q); its
E_q̂[r] is exact, a sum of normal-CDF differences over bins). The adaptive estimator takes,
per star and draw, the family whose control-variate weights are most efficient (N_eff/M, which the
per-star step knows). Estimators of log Z(Λ):

  points        1000 posterior points resampled from the per-star set, log Z₀ + log mean r + Var(r)/(2 M r̄²)
  summary       log Z₀ + log((1 − a) E_peaks[r] + a)     (a variational approximation; E_p₀[r] = 1)
  + CV, M       the control variate, by stratum (unbiased; M likelihood calls): M(1 − a') draws from the
                peaks, M a' from p₀ with a' = max(a, 0.05), w = L p₀ / (Z₀ q̂), and
                Z/Z₀ = (1 − a)[mean(w r) − β(mean(r) − E_peaks[r])] + a mean_p₀(w r),
                β = Cov(w r, r)/Var(r) over the peak draws (the regression coefficient: it falls back to
                plain importance sampling where the summary does not help)

E_q̂[r] is a mean over 2^13 draws from q̂ (free: no likelihood). Population priors Λ: truncated normals in
ln P (coherent, resolved) and ln t (red noise), a truncated normal in ln Q, regime fractions; a family of 9.
Each estimator is repeated with 6 seeds: its mean error against the reference is its bias, the scatter
its noise. The efficiency of the CV weights, N_eff/M, measures how well q̂ fits the posterior.

Cache: data/likelihood_summaries.pkl (--rerun; --quick: 2 stars, small sets). Figures d01 (the summaries
against the reference posterior), d02 (bias and noise of each estimator); write-up in
notes/archive/compression.tex, Sec. "Realistic stars".
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import importlib.util
import multiprocessing as mp
import pickle
import sys
import time
import zlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gammaln, logsumexp
from scipy.stats import norm
from study_support import DATA, FIGURES, apply_style, replace_numbers

CACHE = DATA / "likelihood_summaries.pkl"
SEED = 1600
P_BOX = (np.log(5.0), np.log(1000.0))
Q_BOX = (np.log(1.5), np.log(100.0))
FRACTIONS = (0.125, 0.75, 0.125)
REGIONS = ("coherent", "red noise", "resolved")
DIM = (1, 1, 2)
N_REF, N_FIT, N_POINTS, K_FREE, N_SEEDS = 2**15, 2**13, 1000, 2**13, 6
CV_M = (100, 300)
DEFENSIVE_REF = 0.05
PRIOR_STRATUM = 0.05      # the control variate's prior draws: at least 5 % of M
FAMILIES = ("Gaussian", "Student-t", "adaptive histogram")
METHODS = (["points 1000"] + list(FAMILIES) + [f"{fam} + CV {m}" for fam in FAMILIES for m in CV_M]
           + ["adaptive + CV 300"])


def load_study13():
    spec = importlib.util.spec_from_file_location("s13", Path(__file__).with_name("13_evidence_checks.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- stars
def star_rows():
    """Eight stars on one realistic Gaia sampling, with chosen signals (module docstring)."""
    from gaia_asteroseismology.simulation.waveforms import ModeSignal, SolarLikeSignal
    from gaia_asteroseismology.stars.solar_like import SolarLikeStar
    s13 = load_study13()
    s13.make_set()
    base = s13.set_rows()[0]
    t, band, sigma = base["t"], base["band"], base["sigma"]
    s_g = float(np.median(sigma[band == 0]))

    def resolved(a, nu, q):
        return ModeSignal(a * s_g, nu, nu / np.sqrt(q**2 - 0.25))
    signals = {"coherent, strong": ModeSignal(5 * s_g, 0.0437, 0.0),
               "coherent, weak": ModeSignal(1.0 * s_g, 0.013, 0.0),
               "resolved, Q = 20": resolved(2.0, 0.021, 20.0),
               "resolved, Q = 3": resolved(2.0, 0.03, 3.0),
               "red noise, strong": ModeSignal(2.0 * s_g, 0.0, 0.004),
               "red noise, weak": ModeSignal(0.7 * s_g, 0.0, 0.01),
               "no signal": None,
               "solar-like star": SolarLikeSignal(SolarLikeStar(numax=0.02, amp=2 * s_g, Q=20.0))}
    rng = np.random.default_rng(SEED)
    rows = []
    for label, sig in signals.items():
        y = sigma * rng.standard_normal(t.size) + (0 if sig is None else sig.draw(t, band, rng))
        rows.append(dict(base, label=label, y=y, outliers=False))
    return rows


# ---------------------------------------------------------------- regions and priors
def to_theta(region, u):
    """(ν, Γ) for points u (n, d) of a region."""
    if region == 0:
        return np.exp(-u[:, 0]), np.zeros(len(u))
    if region == 1:
        return np.zeros(len(u)), 1.0 / (np.pi * np.exp(u[:, 0]))
    nu = np.exp(-u[:, 0])
    return nu, nu / np.sqrt(np.exp(2 * u[:, 1]) - 0.25)


def box(region):
    return [P_BOX] if region < 2 else [P_BOX, Q_BOX]


def volume(region):
    return float(np.prod([b - a for a, b in box(region)]))


def log_p0(region):
    return np.log(FRACTIONS[region]) - np.log(volume(region))


def inside(region, u):
    ok = np.ones(len(u), bool)
    for j, (a, b) in enumerate(box(region)):
        ok &= (u[:, j] >= a) & (u[:, j] <= b)
    return ok


def log_truncnorm(x, mu, s, lo, hi):
    return norm.logpdf(x, mu, s) - np.log(norm.cdf((hi - mu) / s) - norm.cdf((lo - mu) / s))


def log_pop(region, u, lam):
    """log p(u | Λ) in a region (module docstring); −inf outside the box."""
    out = np.log(lam["fractions"][region]) + log_truncnorm(u[:, 0], lam["mu"], lam["s"], *P_BOX)
    if region == 2:
        out = out + log_truncnorm(u[:, 1], lam["mu_q"], lam["s_q"], *Q_BOX)
    return np.where(inside(region, u), out, -np.inf)


def lambdas():
    out = []
    for mu in np.log([15.0, 50.0, 150.0, 500.0]):
        for s in (0.25, 0.8):
            out.append(dict(mu=mu, s=s, mu_q=np.log(10.0), s_q=0.4, fractions=(1 / 3, 1 / 3, 1 / 3)))
    out.append(dict(mu=np.log(50.0), s=0.8, mu_q=np.log(10.0), s_q=0.4, fractions=(0.6, 0.2, 0.2)))
    return out


# ---------------------------------------------------------------- the likelihood
def make_loglike(row):
    import jax
    import jax.numpy as jnp

    from gaia_asteroseismology.population_inference.evidence_priors import class_priors
    from gaia_asteroseismology.population_inference.population_model import default_population
    from gaia_asteroseismology.star_inference.class_evidence import _laplace
    from gaia_asteroseismology.star_inference.signal_models import MODELS
    s13 = load_study13()
    star = s13.star_data(row)
    _, one = class_priors(default_population(), row["L"], row["Teff"])
    model = MODELS["mode"]
    f = jax.jit(lambda th: _laplace(star, model, (th[0], th[1]), one.amplitude, lambda _: None, 6)[0])

    def loglike(region, u):
        nu, gamma = to_theta(region, u)
        th = jnp.asarray(np.stack([nu, gamma], 1), float)
        return np.asarray(jax.lax.map(f, th, batch_size=512), float)
    return loglike, star.T


# ---------------------------------------------------------------- scan and reference
def scan_cells(T, quick):
    """Level-1 cells of every region: (region, lo (d,), hi (d,)); frequency steps ≤ 1/(4T)."""
    cells = []
    nu_edges = np.arange(1 / 1000, 1 / 5 + 1 / (4 * T), 1 / (4 * T) * (4 if quick else 1))
    u_edges = np.sort(-np.log(np.clip(nu_edges, 1 / 1000, 1 / 5)))
    u_edges = np.unique(np.concatenate([[P_BOX[0]], u_edges, [P_BOX[1]]]))
    cells += [(0, np.array([a]), np.array([b])) for a, b in zip(u_edges[:-1], u_edges[1:])]
    t_edges = np.arange(P_BOX[0], P_BOX[1] + 0.02, 0.02 * (3 if quick else 1)).clip(*P_BOX)
    cells += [(1, np.array([a]), np.array([b])) for a, b in zip(t_edges[:-1], t_edges[1:]) if b > a]
    q_edges = np.arange(Q_BOX[0], Q_BOX[1] + 0.2, 0.2 * (2 if quick else 1)).clip(*Q_BOX)
    for q0, q1 in zip(q_edges[:-1], q_edges[1:]):
        if q1 <= q0:
            continue
        q = np.exp(0.5 * (q0 + q1))
        u = P_BOX[0]
        while u < P_BOX[1]:
            step = max(1 / np.sqrt(q**2 - 0.25), 1 / (T * np.exp(-u))) / 4 * (4 if quick else 1)
            u1 = min(u + step, P_BOX[1])
            cells.append((2, np.array([u, q0]), np.array([u1, q1])))
            u = u1
    return cells


def centres(cells, region):
    sel = [c for c in cells if c[0] == region]
    return np.array([0.5 * (lo + hi) for _, lo, hi in sel]), sel


def evaluate(cells, loglike):
    out = np.empty(len(cells))
    for r in range(3):
        idx = [i for i, c in enumerate(cells) if c[0] == r]
        if idx:
            u = np.array([0.5 * (cells[i][1] + cells[i][2]) for i in idx])
            out[idx] = loglike(r, u)
    return out


def cell_volume(c):
    return float(np.prod(c[2] - c[1]))


def zoom(cells, logl, loglike, top=30, rounds=5, n=33, half=8.0, n_fine=64):
    """Find narrow peaks the scan steps over (a coherent mode is far narrower than 1/4T): for the `top`
    cells of each region by log L, search the cell along u₁ on successively finer grids (×8 per round),
    take the peak's width σ from the curvature at the best point, and re-tile the cell with `n_fine` cells
    over ±`half` σ around the peak (plus the cell's two remainders; resolved cells also cut in 4 along ln Q)."""
    out_cells, out_l = [], []
    chosen = set()
    for r in range(3):
        idx = [i for i, c in enumerate(cells) if c[0] == r]
        chosen |= set(sorted(idx, key=lambda i: -logl[i])[:top])
    for i, (r, lo, hi) in enumerate(cells):
        if i not in chosen:
            out_cells.append((r, lo, hi))
            out_l.append(logl[i])
            continue
        a, b = lo[0], hi[0]
        other = 0.5 * (lo[1:] + hi[1:])
        for _ in range(rounds):
            x = np.linspace(a, b, n)
            ll = loglike(r, np.column_stack([x] + [np.full(n, v) for v in other]))
            k = int(np.argmax(ll))
            step = x[1] - x[0]
            a, b = max(lo[0], x[k] - 2 * step), min(hi[0], x[k] + 2 * step)
        k = int(np.clip(k, 1, n - 2))
        curv = (ll[k + 1] - 2 * ll[k] + ll[k - 1]) / step**2
        sd = 1.0 / np.sqrt(-curv) if curv < 0 else (hi[0] - lo[0])
        f0, f1 = max(lo[0], x[k] - half * sd), min(hi[0], x[k] + half * sd)
        edges = np.unique(np.concatenate([[lo[0]], np.linspace(f0, f1, n_fine + 1), [hi[0]]]))
        rows = [(lo[1:], hi[1:])] if r < 2 else [
            (np.array([q0]), np.array([q1])) for q0, q1 in zip(np.linspace(lo[1], hi[1], 5)[:-1],
                                                               np.linspace(lo[1], hi[1], 5)[1:])]
        new = [(r, np.concatenate([[e0], q0]), np.concatenate([[e1], q1]))
               for e0, e1 in zip(edges[:-1], edges[1:]) if e1 > e0 for q0, q1 in rows]
        out_cells += new
        out_l += list(evaluate(new, loglike))
    return out_cells, np.array(out_l)


def refine(cells, logl, loglike, split=8, keep=0.999, cap=400):
    """Split the cells holding `keep` of the mass (at most `cap`) into `split` (1-D) or 4×4 (2-D)."""
    lm = logl + np.array([log_p0(c[0]) + np.log(cell_volume(c)) for c in cells])
    order = np.argsort(lm)[::-1]
    cum = np.cumsum(np.exp(lm[order] - logsumexp(lm)))
    top = set(order[: min(cap, int(np.searchsorted(cum, keep)) + 1)].tolist())
    new = []
    for i, (r, lo, hi) in enumerate(cells):
        if i not in top:
            continue
        if r < 2:
            e = np.linspace(lo[0], hi[0], split + 1)
            new += [(r, np.array([a]), np.array([b])) for a, b in zip(e[:-1], e[1:])]
        else:
            e1, e2 = np.linspace(lo[0], hi[0], 5), np.linspace(lo[1], hi[1], 5)
            new += [(r, np.array([a, c]), np.array([b, d])) for a, b in zip(e1[:-1], e1[1:])
                    for c, d in zip(e2[:-1], e2[1:])]
    kept = [c for i, c in enumerate(cells) if i not in top]
    kept_l = np.array([logl[i] for i in range(len(cells)) if i not in top])
    return kept + new, np.concatenate([kept_l, evaluate(new, loglike)])


def reference(cells, logl, loglike, rng, n):
    """Importance sampling from the piecewise-constant proposal (module docstring)."""
    vol = np.array([cell_volume(c) for c in cells])
    lp0 = np.array([log_p0(c[0]) for c in cells])
    post = np.exp(logl + lp0 + np.log(vol) - logsumexp(logl + lp0 + np.log(vol)))
    prior = np.exp(lp0 + np.log(vol))                   # p₀'s mass per cell (sums to 1)
    pi = (1 - DEFENSIVE_REF) * post + DEFENSIVE_REF * prior
    k = rng.choice(len(cells), n, p=pi / pi.sum())
    pts = {r: [] for r in range(3)}
    for r in range(3):
        idx = k[np.array([cells[i][0] == r for i in k])]
        if idx.size == 0:
            continue
        lo = np.array([cells[i][1] for i in idx])
        hi = np.array([cells[i][2] for i in idx])
        u = lo + (hi - lo) * rng.random(lo.shape)
        lq = np.log(pi[idx] / pi.sum()) - np.log(vol[idx])
        ll = loglike(r, u)
        pts[r] = dict(u=u, logl=ll, logw=ll + log_p0(r) - lq)
    return {r: v for r, v in pts.items() if len(v)}


# ---------------------------------------------------------------- mixtures
def log_component(x, mu, cov, df):
    """log density of a Gaussian (df = inf) or Student-t component."""
    d = x.shape[1]
    L = np.linalg.cholesky(cov)
    z = np.linalg.solve(L, (x - mu).T).T
    m = np.sum(z**2, axis=1)
    logdet = 2 * np.sum(np.log(np.diag(L)))
    if not np.isfinite(df):
        return -0.5 * (m + logdet + d * np.log(2 * np.pi))
    return (gammaln((df + d) / 2) - gammaln(df / 2) - 0.5 * d * np.log(df * np.pi) - 0.5 * logdet
            - 0.5 * (df + d) * np.log1p(m / df))


def peak_starts(cells, logl, region, max_k=6, min_sep=0.05, min_frac=1e-3):
    sel = [i for i, c in enumerate(cells) if c[0] == region]
    if not sel:
        return np.empty((0, DIM[region]))
    lm = np.array([logl[i] + np.log(cell_volume(cells[i])) for i in sel])
    order = np.argsort(lm)[::-1]
    chosen = []
    for j in order:
        if lm[j] < lm[order[0]] + np.log(min_frac) or len(chosen) == max_k:
            break
        c = 0.5 * (cells[sel[j]][1] + cells[sel[j]][2])
        if all(np.max(np.abs(c - x)) > min_sep for x in chosen):
            chosen.append(c)
    return np.array(chosen)


def fit_mixture(df, x, w, starts, iters=80):
    """Weighted EM for a Gaussian (df = inf) or Student-t mixture, started at the given centres."""
    w = w / w.sum()
    d = x.shape[1]
    lab = np.argmin(((x[:, None, :] - starts[None]) ** 2).sum(-1), axis=1)
    K = len(starts)
    mu = starts.astype(float).copy()
    cov = np.empty((K, d, d))
    pis = np.empty(K)
    floor = 1e-10 * np.eye(d)
    for k in range(K):
        sel = lab == k
        ww = w[sel] if sel.any() and w[sel].sum() > 0 else None
        xx = x[sel] if ww is not None else starts[k:k + 1]
        ww = ww if ww is not None else np.array([1.0])
        pis[k] = max(ww.sum(), 1e-12)
        mu[k] = np.average(xx, axis=0, weights=ww)
        cov[k] = np.atleast_2d(np.cov(xx.T, aweights=ww, bias=True)) + floor + 1e-6 * np.eye(d)
    pis = pis / pis.sum()
    for _ in range(iters):
        lc = np.stack([np.log(pis[k]) + log_component(x, mu[k], cov[k], df) for k in range(K)], 1)
        resp = np.exp(lc - logsumexp(lc, axis=1, keepdims=True)) * w[:, None]
        for k in range(K):
            rk = resp[:, k]
            if rk.sum() < 1e-12:
                continue
            if np.isfinite(df):
                z = np.linalg.solve(np.linalg.cholesky(cov[k]), (x - mu[k]).T).T
                uk = (df + d) / (df + np.sum(z**2, axis=1))
            else:
                uk = np.ones_like(rk)
            mu[k] = (rk * uk) @ x / (rk * uk).sum()
            dx = x - mu[k]
            cov[k] = (dx * (rk * uk)[:, None]).T @ dx / rk.sum() + floor
            pis[k] = rk.sum()
        pis = pis / pis.sum()
    return dict(df=df, pis=pis, mu=mu, cov=cov)


def mixture_logpdf(m, x):
    return logsumexp(np.stack([np.log(m["pis"][k]) + log_component(x, m["mu"][k], m["cov"][k], m["df"])
                               for k in range(len(m["pis"]))], 1), axis=1)


def mixture_draw(m, n, rng):
    d = m["mu"].shape[1]
    k = rng.choice(len(m["pis"]), n, p=m["pis"])
    z = rng.standard_normal((n, d))
    if np.isfinite(m["df"]):
        z = z / np.sqrt(rng.chisquare(m["df"], n) / m["df"])[:, None]
    L = np.linalg.cholesky(m["cov"])
    return m["mu"][k] + np.einsum("nij,nj->ni", L[k], z)


DF_CHOICES = {"Gaussian": (np.inf,), "Student-t": (3.0, 6.0, 12.0, np.inf)}


class Summary:
    """q̂ = a p₀ + (1 − a) Σ_r m_r q_r: a prior component of weight a, and per region r a mixture q_r
    (one component per peak) of mass m_r; a and the peak mixtures fitted jointly by EM on the weighted
    set. For the Student-t family each region's ν is chosen from DF_CHOICES by weighted likelihood."""

    def __init__(self, kind, fit, cells, logl, outer=6):
        self.kind = kind
        regs = list(fit)
        u = {r: fit[r]["u"] for r in regs}
        lw = np.concatenate([fit[r]["logw"] for r in regs])
        w = {r: np.exp(fit[r]["logw"] - lw.max()) for r in regs}
        starts = {}
        for r in regs:
            st = peak_starts(cells, logl, r)
            starts[r] = st if len(st) else u[r][np.argmax(fit[r]["logw"])][None]
        self.a = 0.1
        keep = {r: np.ones(len(u[r])) for r in regs}         # 1 − responsibility of the prior
        for it in range(outer):
            tot = sum((w[r] * keep[r]).sum() for r in regs)
            self.mass = {r: (w[r] * keep[r]).sum() / tot for r in regs}
            self.mix = {}
            for r in regs:
                if self.mass[r] < 1e-8:
                    continue
                ww = w[r] * keep[r]
                best = None
                for df in DF_CHOICES[kind] if it == outer - 1 else DF_CHOICES[kind][-1:]:
                    m = fit_mixture(df, u[r], ww, starts[r] if it == 0 else self.mix_prev[r]["mu"]
                                    if r in getattr(self, "mix_prev", {}) else starts[r])
                    score = np.sum(ww * mixture_logpdf(m, u[r]))
                    if best is None or score > best[0]:
                        best = (score, m)
                self.mix[r] = best[1]
            self.mix_prev = self.mix
            m_all = sum(self.mass[r] for r in self.mix)
            self.mass = {r: self.mass[r] / m_all for r in self.mix}
            num, den = 0.0, 0.0                               # EM step for a
            for r in regs:
                lp = np.full(len(u[r]), log_p0(r))
                lq = self.log_peaks(r, u[r])
                with np.errstate(divide="ignore"):
                    la = np.log(self.a) + lp
                lb = np.log1p(-self.a) + lq
                resp = np.exp(la - np.logaddexp(la, lb))
                keep[r] = 1 - resp
                num += (w[r] * resp).sum()
                den += w[r].sum()
            self.a = float(np.clip(num / den, 0.0, 0.999))     # 0 allowed: coverage is the CV's prior stratum
        # keep the prior component only if it earns 2 nats of weighted log-likelihood (weights scaled to the
        # set's effective size); a tiny a the data cannot fix would otherwise dominate distant populations
        wall = np.concatenate([w[r] for r in regs])
        scale = wall.sum() / (wall**2).sum()
        lp = np.concatenate([np.full(len(u[r]), log_p0(r)) for r in regs])
        lq = np.concatenate([self.log_peaks(r, u[r]) for r in regs])
        use = scale * wall > 1e-6                            # points that carry weight
        with np.errstate(divide="ignore", invalid="ignore"):
            d = np.logaddexp(np.log(self.a) + lp[use], np.log1p(-self.a) + lq[use]) - lq[use]
        gain = np.sum((scale * wall[use]) * np.where(np.isfinite(d), d, 50.0))
        if not gain > 2.0:
            self.a = 0.0

    def log_peaks(self, r, u):
        if r not in self.mix:
            return np.full(len(u), -np.inf)
        return np.log(self.mass[r]) + mixture_logpdf(self.mix[r], u)

    def logpdf(self, r, u, a=None):
        """log q̂ at points of region r (the prior part is zero outside the box)."""
        a = self.a if a is None else a
        p0 = np.where(inside(r, u), log_p0(r), -np.inf)
        with np.errstate(divide="ignore"):
            return np.logaddexp(np.log(a) + p0, np.log1p(-a) + self.log_peaks(r, u))

    def draw_peaks(self, n, rng):
        regions = list(self.mix)
        k = rng.choice(len(regions), n, p=[self.mass[r] for r in regions])
        out = {r: mixture_draw(self.mix[r], int((k == i).sum()), rng) for i, r in enumerate(regions)}
        return {r: v for r, v in out.items() if len(v)}

    @staticmethod
    def draw_prior(n, rng):
        kr = rng.choice(3, n, p=FRACTIONS)
        out = {}
        for r in range(3):
            m = int((kr == r).sum())
            if m:
                out[r] = np.column_stack([rng.uniform(a, b, m) for a, b in box(r)])
        return out

    def describe(self):
        return dict(a=self.a, df={REGIONS[r]: m["df"] for r, m in self.mix.items()},
                    components={REGIONS[r]: len(m["pis"]) for r, m in self.mix.items()})



def weighted_edges(x, w, lo, hi, k_mass, k_width):
    """Bin edges on [lo, hi]: k_mass equal-mass edges (weighted quantiles) merged with k_width equal-width
    edges, so that the bins are narrow where the mass is and the tails keep some resolution."""
    if x.size == 0 or w.sum() <= 0:
        return np.linspace(lo, hi, k_width + 1)
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    q = np.interp(np.linspace(0, 1, k_mass + 1)[1:-1], cw, x[o])
    e = np.unique(np.concatenate([[lo, hi], q, np.linspace(lo, hi, k_width + 1)]))
    return e[(e >= lo) & (e <= hi)]


def log_interval(a, b):
    """log(Φ(b) − Φ(a)) for a ≤ b, stable in both tails."""
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    out = np.full(a.shape, -np.inf)
    up = a > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        lsa, lsb = norm.logsf(a[up]), norm.logsf(b[up])
        out[up] = lsa + np.log1p(-np.exp(lsb - lsa))
        lca, lcb = norm.logcdf(a[~up]), norm.logcdf(b[~up])
        out[~up] = lcb + np.log1p(-np.exp(lca - lcb))
    return np.where(b > a, out, -np.inf)


def log_truncnorm_mass(lo, hi, mu, s, box_lo, box_hi):
    """log of the truncated normal's mass over [lo, hi]."""
    return log_interval((lo - mu) / s, (hi - mu) / s) - log_interval((box_lo - mu) / s, (box_hi - mu) / s)


class HistogramSummary:
    """The adaptive histogram (a piecewise-constant density; a 1-D/2-D flow with linear splines): per region,
    bins of ln P (or ln t) at weighted quantiles merged with equal-width bins (96 + 32); for the resolved
    region, in each ln P bin (32 + 8), bins of ln Q from that bin's points (16 + 4). No floor and no prior
    component (a = 0): empty bins have zero density, and the control variate's prior stratum covers them.
    (A floor is a prior component in disguise: for a population far from the star its spread mass outweighs
    a true Z/Z₀ of e^{−60}.)"""

    a = 0.0

    def __init__(self, fit, floor=0.0):
        regs = list(fit)
        lw = np.concatenate([fit[r]["logw"] for r in regs])
        w = {r: np.exp(fit[r]["logw"] - lw.max()) for r in regs}
        tot = sum(w[r].sum() for r in regs)
        self.mass = {r: w[r].sum() / tot for r in regs if w[r].sum() / tot > 1e-12}
        self.bins = {}
        for r in self.mass:
            u, ww = fit[r]["u"], w[r]
            if DIM[r] == 1:
                e = weighted_edges(u[:, 0], ww, *P_BOX, 96, 32)
                m = np.histogram(u[:, 0], e, weights=ww)[0]
                m = (1 - floor) * m / m.sum() + floor * np.diff(e) / (P_BOX[1] - P_BOX[0])
                self.bins[r] = dict(e1=e, m1=m)
            else:
                e1 = weighted_edges(u[:, 0], ww, *P_BOX, 32, 8)
                k1 = np.clip(np.searchsorted(e1, u[:, 0], side="right") - 1, 0, len(e1) - 2)
                m1 = np.bincount(k1, weights=ww, minlength=len(e1) - 1)
                m1 = (1 - floor) * m1 / m1.sum() + floor * np.diff(e1) / (P_BOX[1] - P_BOX[0])
                e2, m2 = [], []
                for j in range(len(e1) - 1):
                    sel = k1 == j
                    e = weighted_edges(u[sel, 1], ww[sel], *Q_BOX, 16, 4)
                    m = np.histogram(u[sel, 1], e, weights=ww[sel])[0] if sel.any() else np.zeros(len(e) - 1)
                    tot_j = m.sum()
                    m = (1 - floor) * (m / tot_j if tot_j > 0 else np.diff(e) / (Q_BOX[1] - Q_BOX[0])) \
                        + floor * np.diff(e) / (Q_BOX[1] - Q_BOX[0])
                    e2.append(e)
                    m2.append(m)
                self.bins[r] = dict(e1=e1, m1=m1, e2=e2, m2=m2)

    def n_numbers(self):
        n = 0
        for b in self.bins.values():
            n += 2 * len(b["m1"]) + 1
            n += sum(2 * len(m) + 1 for m in b.get("m2", []))
        return n

    def log_peaks(self, r, u):
        """log density of the histogram at points u of region r (−inf outside the box)."""
        if r not in self.bins:
            return np.full(len(u), -np.inf)
        b = self.bins[r]
        e1 = b["e1"]
        k1 = np.searchsorted(e1, u[:, 0], side="right") - 1
        ok = inside(r, u) & (k1 >= 0) & (k1 < len(e1) - 1)
        k1 = np.clip(k1, 0, len(e1) - 2)
        with np.errstate(divide="ignore"):
            out = np.log(self.mass[r]) + np.log(b["m1"][k1]) - np.log(np.diff(e1)[k1])
        if DIM[r] == 2:
            for i in np.flatnonzero(ok):
                e2, m2 = b["e2"][k1[i]], b["m2"][k1[i]]
                k2 = min(max(np.searchsorted(e2, u[i, 1], side="right") - 1, 0), len(e2) - 2)
                with np.errstate(divide="ignore"):
                    out[i] += np.log(m2[k2]) - np.log(e2[k2 + 1] - e2[k2])
        return np.where(ok, out, -np.inf)

    def logpdf(self, r, u, a=None):
        a = self.a if a is None else a
        p0 = np.where(inside(r, u), log_p0(r), -np.inf)
        with np.errstate(divide="ignore"):
            return np.logaddexp(np.log(a) + p0, np.log1p(-a) + self.log_peaks(r, u))

    def draw_peaks(self, n, rng):
        regions = list(self.bins)
        k = rng.choice(len(regions), n, p=[self.mass[r] for r in regions])
        out = {}
        for i, r in enumerate(regions):
            m = int((k == i).sum())
            if not m:
                continue
            b = self.bins[r]
            j1 = rng.choice(len(b["m1"]), m, p=b["m1"] / b["m1"].sum())
            u1 = b["e1"][j1] + np.diff(b["e1"])[j1] * rng.random(m)
            if DIM[r] == 1:
                out[r] = u1[:, None]
                continue
            u2 = np.empty(m)
            for jj in np.unique(j1):
                sel = j1 == jj
                e2, m2 = b["e2"][jj], b["m2"][jj]
                j2 = rng.choice(len(m2), sel.sum(), p=m2 / m2.sum())
                u2[sel] = e2[j2] + (e2[j2 + 1] - e2[j2]) * rng.random(sel.sum())
            out[r] = np.column_stack([u1, u2])
        return out

    draw_prior = staticmethod(Summary.draw_prior)

    def log_expectation(self, lam):
        """log E_q̂[r], exact: Σ_bins (mass/width)/p₀ × f_r × ∫_bin p(u | Λ)/f_r du."""
        with np.errstate(divide="ignore"):
            return self._log_expectation(lam)

    def _log_expectation(self, lam):
        terms = []
        for r, b in self.bins.items():
            e1 = b["e1"]
            base = np.log(self.mass[r]) + np.log(lam["fractions"][r]) - log_p0(r)
            l1 = np.log(b["m1"]) - np.log(np.diff(e1)) + log_truncnorm_mass(e1[:-1], e1[1:], lam["mu"], lam["s"], *P_BOX)
            if DIM[r] == 1:
                terms.append(base + l1)
                continue
            for j in range(len(b["m1"])):
                e2, m2 = b["e2"][j], b["m2"][j]
                l2 = np.log(m2) - np.log(np.diff(e2)) + log_truncnorm_mass(e2[:-1], e2[1:], lam["mu_q"], lam["s_q"],
                                                                          *Q_BOX)
                terms.append(base + l1[j] + l2)
        return logsumexp(np.concatenate(terms))

    def marginal_u1(self, r, x):
        """The density of u₁ (ln P or ln t) at x, in the region, times the region's mass."""
        if r not in self.bins:
            return np.zeros_like(x)
        b = self.bins[r]
        k = np.clip(np.searchsorted(b["e1"], x, side="right") - 1, 0, len(b["m1"]) - 1)
        return self.mass[r] * b["m1"][k] / np.diff(b["e1"])[k]

    def describe(self):
        return dict(a=0.0, numbers=self.n_numbers())


# ---------------------------------------------------------------- estimators
def log_r(r, u, lam):
    return log_pop(r, u, lam) - log_p0(r)


def ref_log_z(ref, log_z0, lam):
    lw = np.concatenate([v["logw"] for v in ref.values()])
    lwr = np.concatenate([v["logw"] + log_r(r, v["u"], lam) for r, v in ref.items()])
    neff = np.exp(2 * logsumexp(lwr) - logsumexp(2 * lwr)) if np.isfinite(lwr).any() else 0.0
    return log_z0 + logsumexp(lwr) - logsumexp(lw), neff


def resample(ref, n, rng):
    regs = list(ref)
    lw = np.concatenate([ref[r]["logw"] for r in regs])
    lab = np.concatenate([np.full(len(ref[r]["logw"]), r) for r in regs])
    u = [ref[r]["u"] for r in regs]
    p = np.exp(lw - logsumexp(lw))
    idx = rng.choice(len(lw), n, p=p)
    starts = np.cumsum([0] + [len(x) for x in u])
    out = {}
    for r, s0 in zip(regs, starts[:-1]):
        sel = idx[lab[idx] == r] - s0
        if sel.size:
            out[r] = u[regs.index(r)][sel]
    return out


def points_estimate(pts, log_z0, lam):
    lr = np.concatenate([log_r(r, u, lam) for r, u in pts.items()])
    m = lr.size
    lz = logsumexp(lr) - np.log(m)
    rr = np.exp(lr - lr.max())
    return log_z0 + lz + 0.5 * rr.var() / rr.mean() ** 2 / m


def free_expectation(free, lam):
    """E_q̂[r] from free draws {r: u} of q̂ (or of its defensive version)."""
    lr = np.concatenate([np.where(np.isfinite(log_r(r, u, lam)), log_r(r, u, lam), -np.inf)
                         for r, u in free.items()])
    return logsumexp(lr) - np.log(lr.size)


def cv_estimate(e_peaks, cv_peaks, cv_prior, a, log_z0, lam):
    """The control variate, by stratum (module docstring):

        Z/Z₀ = (1 − a) [mean_peaks(w r) − β (mean_peaks(r) − E_peaks[r])] + a mean_prior(w r),

    w = posterior / q̂, β = Cov(w r, r) / Var(r) over the peak stratum (the regression coefficient; it falls
    to the plain importance-sampling mean when the summary does not help). NaN if the sum is not positive."""
    def wr_r(cv):
        wr, rr = [], []
        for r, v in cv.items():
            lr = log_r(r, v["u"], lam)
            x = np.where(np.isfinite(lr), np.exp(lr), 0.0)
            wr.append(np.exp(v["logw"]) * x)
            rr.append(x)
        return (np.concatenate(wr), np.concatenate(rr)) if wr else (np.zeros(0), np.zeros(0))
    wr, rr = wr_r(cv_peaks)
    beta = np.cov(wr, rr, bias=True)[0, 1] / rr.var() if rr.size > 2 and rr.var() > 0 else 0.0
    peaks = wr.mean() - beta * (rr.mean() - e_peaks)
    wr0, _ = wr_r(cv_prior)
    val = (1 - a) * peaks + (a * wr0.mean() if wr0.size else 0.0)
    return log_z0 + np.log(val) if val > 0 else np.nan


# ---------------------------------------------------------------- one star (worker)
def analyse(args):
    row, quick = args
    t0 = time.time()
    loglike, T = make_loglike(row)
    rng = np.random.default_rng(SEED + zlib.crc32(row["label"].encode()) % 1000)   # not hash(): randomised per process
    cells = scan_cells(T, quick)
    logl = evaluate(cells, loglike)
    n_scan = len(cells)
    cells, logl = zoom(cells, logl, loglike, top=10 if quick else 15)
    cells, logl = refine(cells, logl, loglike)
    n_ref = N_REF // (16 if quick else 1)
    ref = reference(cells, logl, loglike, rng, n_ref)
    log_z0 = logsumexp(np.concatenate([v["logw"] for v in ref.values()])) - np.log(n_ref)
    # the per-star step's own output, independent of the reference: what the summaries are fitted to
    n_fit = N_FIT // (4 if quick else 1)
    fit_set = reference(cells, logl, loglike, rng, n_fit)
    log_z0_fit = logsumexp(np.concatenate([v["logw"] for v in fit_set.values()])) - np.log(n_fit)
    lams = lambdas()
    ref_z = [ref_log_z(ref, log_z0, lam) for lam in lams]
    out = dict(label=row["label"], log_z0=log_z0, ref=[z for z, _ in ref_z], ref_neff=[n for _, n in ref_z],
               n_scan=n_scan, n_cells=len(cells), region_mass=None, err={k: [] for k in METHODS},
               efficiency={}, marginals={})
    lw_all = np.concatenate([v["logw"] for v in ref.values()])
    out["region_mass"] = {REGIONS[r]: float(np.exp(logsumexp(v["logw"]) - logsumexp(lw_all)))
                          for r, v in ref.items()}
    summaries = {kind: (HistogramSummary(fit_set) if kind == "adaptive histogram" else Summary(kind, fit_set, cells, logl))
                 for kind in FAMILIES}
    out["summaries"] = {k: s.describe() for k, s in summaries.items()}
    # the posterior's marginal in ln P (ln t for red noise), reference against each summary
    bins = np.linspace(*P_BOX, 161)
    for r, v in ref.items():
        h, _ = np.histogram(v["u"][:, 0], bins, weights=np.exp(v["logw"] - logsumexp(lw_all)))
        dens = {"reference": h / np.diff(bins)}
        x = 0.5 * (bins[1:] + bins[:-1])
        for kind, s in summaries.items():           # q̂'s marginal: the peaks, and the prior's flat part
            if isinstance(s, HistogramSummary):
                dens[kind] = s.marginal_u1(r, x)
                continue
            prior = s.a * FRACTIONS[r] / (P_BOX[1] - P_BOX[0])
            peaks = 0.0
            if r in s.mix:
                m = s.mix[r]
                mm = dict(df=m["df"], pis=m["pis"], mu=m["mu"][:, :1], cov=m["cov"][:, :1, :1])
                peaks = (1 - s.a) * s.mass[r] * np.exp(mixture_logpdf(mm, x[:, None]))
            dens[kind] = np.full_like(x, prior) + peaks
        out["marginals"][REGIONS[r]] = (x, dens)
    for seed in range(N_SEEDS // (4 if quick else 1)):
        srng = np.random.default_rng(SEED * 7 + seed)
        pts = resample(fit_set, N_POINTS, srng)
        est = {"points 1000": [points_estimate(pts, log_z0_fit, lam) for lam in lams]}
        for kind, s in summaries.items():
            if isinstance(s, HistogramSummary):          # exact: a sum of normal-CDF differences
                e_peaks = [np.exp(s.log_expectation(lam)) for lam in lams]
            else:
                free = s.draw_peaks(K_FREE, srng)
                e_peaks = [np.exp(free_expectation(free, lam)) for lam in lams]
            est[kind] = [log_z0_fit + np.log((1 - s.a) * e + s.a) for e in e_peaks]   # E_p₀[r] = 1
            for m in CV_M:
                n_prior = max(2, int(round(max(s.a, PRIOR_STRATUM) * m)))   # covers what q̂ misses
                a_eff = n_prior / m                               # exact stratum fractions

                def weighted(draws, s=s, a_eff=a_eff):
                    cv = {}
                    for r, u in draws.items():
                        ok = inside(r, u)
                        lw = np.full(len(u), -np.inf)
                        if ok.any():
                            lw[ok] = loglike(r, u[ok]) + log_p0(r) - log_z0_fit - s.logpdf(r, u[ok], a_eff)
                        cv[r] = dict(u=u, logw=lw)
                    return cv
                cv_peaks = weighted(s.draw_peaks(m - n_prior, srng))
                cv_prior = weighted(s.draw_prior(n_prior, srng))
                # E_peaks[r] for the stratum's own q̂ (the peaks part does not depend on a)
                est[f"{kind} + CV {m}"] = [cv_estimate(e, cv_peaks, cv_prior, a_eff, log_z0_fit, lam)
                                           for e, lam in zip(e_peaks, lams)]
                if m == max(CV_M):
                    lw = np.concatenate([v["logw"] for v in list(cv_peaks.values()) + list(cv_prior.values())])
                    out["efficiency"].setdefault(kind, []).append(
                        float(np.exp(2 * logsumexp(lw) - logsumexp(2 * lw)) / lw.size))
        # adaptive: the family whose control-variate weights are most efficient for this star and draw
        best = max(FAMILIES, key=lambda f: out["efficiency"][f][-1])
        est["adaptive + CV 300"] = est[f"{best} + CV 300"]
        out.setdefault("adaptive_choice", []).append(best)
        for k in METHODS:
            out["err"][k].append(np.array(est[k]) - np.array(out["ref"]))
    out["err"] = {k: np.array(v) for k, v in out["err"].items()}
    out["seconds"] = time.time() - t0
    print(f"{row['label']:22s} {out['seconds']:5.0f} s  scan {n_scan}  cells {len(cells)}  "
          f"regions {out['region_mass']}", flush=True)
    return out


def run(quick):
    rows = star_rows()
    if quick:
        rows = [rows[0], rows[6]]
    with mp.get_context("spawn").Pool(len(rows)) as pool:
        return pool.map(analyse, [(r, quick) for r in rows], chunksize=1)


# ---------------------------------------------------------------- figures and numbers
INK, MUTED = "#0b0b0b", "#52514e"
REGION_COLOUR = {"coherent": "#2a78d6", "red noise": "#eb6834", "resolved": "#1baf7a"}
SUMMARY_STYLE = {"Gaussian": dict(ls="--", lw=2.0, color=INK), "Student-t": dict(ls=":", lw=2.4, color="#6250d6"),
                 "adaptive histogram": dict(ls="-", lw=1.4, color="#e34948")}
METHOD_COLOUR = {"points 1000": "#eda100", "Gaussian": "#2a78d6", "Student-t": "#6250d6",
                 "adaptive histogram": "#e34948",
                 "Gaussian + CV 100": "#1baf7a", "Gaussian + CV 300": "#008300",
                 "Student-t + CV 100": "#e87ba4", "Student-t + CV 300": "#eb6834",
                 "adaptive histogram + CV 100": "#e34948", "adaptive histogram + CV 300": "#a01818",
                 "adaptive + CV 300": "#0b0b0b"}


def style():
    apply_style()
    plt.rcParams.update({"font.size": 15, "axes.labelsize": 16, "axes.titlesize": 16,
                         "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13,
                         "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def figure_marginals(results):
    style()
    fig, axes = plt.subplots(4, 2, figsize=(13, 15), sharex=True)
    for ax, res in zip(axes.ravel(), results):
        for reg, (x, dens) in res["marginals"].items():
            P = np.exp(x)
            ax.fill_between(P, dens["reference"], step="mid", color=REGION_COLOUR[reg], alpha=0.35, lw=0)
            for kind, st in SUMMARY_STYLE.items():
                if kind in dens:
                    ax.plot(P, dens[kind], **st)
        ax.set_xscale("log")
        ax.set_yscale("log")
        top = max(np.max(d["reference"]) for _, d in res["marginals"].values())
        ax.set_ylim(top * 1e-4, top * 3)
        ax.set_title(res["label"])
        masses = ", ".join(f"{k} {v:.2f}" for k, v in res["region_mass"].items() if v > 0.005)
        ax.text(0.02, 0.95, masses, transform=ax.transAxes, fontsize=11, color=MUTED, va="top")
    for ax in axes[-1]:
        ax.set_xlabel("period, or knee timescale for red noise [d]")
    for ax in axes[:, 0]:
        ax.set_ylabel("posterior density")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.35) for c in REGION_COLOUR.values()]
    handles += [plt.Line2D([], [], **st) for st in SUMMARY_STYLE.values()]
    labels = [f"reference, {r}" for r in REGION_COLOUR] + ["Gaussian mixture", "Student-t mixture", "adaptive histogram"]
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=13, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIGURES / "d01_summary_marginals.pdf")
    plt.close(fig)


def stats(res, k):
    e = res["err"][k]
    with np.errstate(invalid="ignore"):
        bias = np.nanmean(e, axis=0)                   # per Λ
        noise = np.nanstd(e, axis=0)
    good = np.array(res["ref_neff"]) >= 300            # Λ the reference itself resolves (≲ 0.06 nat)
    return bias[good], noise[good], np.mean(~np.isfinite(e))


def figure_errors(results):
    style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.2), sharey=True)
    for i, k in enumerate(METHODS):
        for res in results:
            bias, noise, _ = stats(res, k)
            if bias.size == 0:
                continue
            y = i + np.linspace(-0.25, 0.25, len(results))[results.index(res)]
            axes[0].plot(np.nanmax(np.abs(bias)), y, "o", ms=9, color=METHOD_COLOUR[k], mec="white", mew=1)
            axes[1].plot(np.nanmedian(noise), y, "o", ms=9, color=METHOD_COLOUR[k], mec="white", mew=1)
    for ax, xl in ((axes[0], "worst bias over the population priors [nats]"),
                   (axes[1], "noise, one draw [nats]")):
        ax.set_xscale("log")
        ax.set_xlim(1e-4, 30)
        ax.axvline(0.01, color=MUTED, lw=1, ls=":")
        ax.axvline(0.1, color=MUTED, lw=1, ls="--")
        ax.set_xlabel(xl)
        for i in range(len(METHODS)):
            ax.axhline(i, color="#e5e4e0", lw=0.8, zorder=0)
    axes[0].set_yticks(range(len(METHODS)), METHODS)
    axes[0].invert_yaxis()
    axes[0].set_title("bias: mean error against the reference")
    axes[1].set_title("noise: spread over draws")
    fig.text(0.5, -0.01, "each dot is one star; dotted 0.01 nat, dashed 0.1 nat", ha="center", color=MUTED,
             fontsize=13)
    fig.tight_layout()
    fig.savefig(FIGURES / "d02_summary_errors.pdf", bbox_inches="tight")
    plt.close(fig)


def summarise(results):
    num = {}
    print(f"{'star':22s} " + " ".join(f"{k[:14]:>15s}" for k in METHODS))
    for res in results:
        cells = []
        for k in METHODS:
            bias, noise, fail = stats(res, k)
            cells.append(f"{np.nanmax(np.abs(bias)) if bias.size else np.nan:7.3f}/{np.nanmedian(noise) if noise.size else np.nan:6.3f}")
        eff = {kk: np.mean(v) for kk, v in res["efficiency"].items()}
        print(f"{res['label']:22s} " + " ".join(f"{c:>15s}" for c in cells) +
              f"   eff G {eff.get('Gaussian', np.nan):.2f} t {eff.get('Student-t', np.nan):.2f}"
              f"  ref neff min {min(res['ref_neff']):.0f}  {res['summaries']}")
    worst = {k: max(np.nanmax(np.abs(stats(r, k)[0])) for r in results if stats(r, k)[0].size) for k in METHODS}
    noise = {k: np.nanmedian([np.nanmedian(stats(r, k)[1]) for r in results]) for k in METHODS}
    median = {k: np.nanmedian([np.nanmedian(np.abs(stats(r, k)[0])) for r in results]) for k in METHODS}
    for k in METHODS:
        key = (k.replace("adaptive histogram", "Hist").replace("adaptive", "Adaptive")
               .replace("Student-t", "T").replace("Gaussian", "Gauss").replace("points 1000", "Points")
               .replace(" + CV 100", "CvHundred").replace(" + CV 300", "CvThreeHundred").replace(" ", ""))
        num[f"ls{key}Bias"] = f"{worst[k]:.2g}"
        num[f"ls{key}Median"] = f"{median[k]:.2g}"
        num[f"ls{key}Noise"] = f"{noise[k]:.2g}"
    for kind in FAMILIES:
        effs = [np.mean(r["efficiency"][kind]) for r in results if kind in r["efficiency"]]
        key = {"Gaussian": "Gauss", "Student-t": "T", "adaptive histogram": "Hist"}[kind]
        num[f"ls{key}EffMin"], num[f"ls{key}EffMedian"] = f"{min(effs):.2f}", f"{np.median(effs):.2f}"
    num["lsNStars"] = str(len(results))
    num["lsSeconds"] = f"{np.median([r['seconds'] for r in results]):.0f}"
    replace_numbers("ls", num)


def main():
    quick = "--quick" in sys.argv
    if CACHE.exists() and "--rerun" not in sys.argv and not quick:
        results = pickle.loads(CACHE.read_bytes())
    else:
        results = run(quick)
        if not quick:
            CACHE.write_bytes(pickle.dumps(results))
    figure_marginals(results)
    figure_errors(results)
    summarise(results)


if __name__ == "__main__":
    main()
