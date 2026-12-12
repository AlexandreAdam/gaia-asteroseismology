"""A calibration term shared by all stars, linear in colour: measured on the quiet stars, subtracted from any star
(2026-12-11; PLAN T1.35; study 133).

The quiet stars' residuals, observed in field f within the same time bin b (one day), share a part that changes
linearly with the star's colour (the first look, 2026-12-11: two random halves of the stars agree to 0.93; the slope's
rms 0.44 ppt per mag of BP − RP; ~2 d of memory; the same curve at every G). Per bin, a weighted least-squares line of
the residuals r_k against the stars' colours c_k,

    r_k = m_{f,b} + δ_{f,b} (c_k − c̄_{f,b}) + e_k,      w_k = 1 / σ_k²,

gives the colour slope δ_{f,b} (its error 1 / √Σ w_k (c_k − c̄)²), the weighted mean colour c̄_{f,b} and the colourless
mean m_{f,b} (the drift's part, kept as a record). A star of colour c then has, at an epoch (t, f) in bin b,

    s(t, f, c) = δ_{f,b} (c − c̄_{f,b}),

subtracted from its flux (``correction``; zero where the bin has fewer than ``min_epochs`` epochs). The residuals are
each star's flux less its median, epochs beyond ``clip`` σ of it dropped (``residuals``). The colourless part is not
subtracted: it is the drift's, which the star's likelihood removes already.

Another star's response (``response``): each star's centred flux y regressed, the stars of a colour class together,
on the colourless mean and the shared term x = s(t, f, c),

    y_k = a m_{f,b} + κ x_k + e_k,

κ = 1 if the term carries to that class's colours as a straight line; a leave-one-star-out jackknife gives its error
(a giant's own signal is correlated within the star).

The shape in colour (``class_response``): each colour class's weighted mean residual less all stars', per bin,
projected on δ: a straight line gives c_class − c̄ (the first look: straight to BP − RP 1.4, flatter above, 0.6
instead of 0.8 at 1.6–1.8).

Checks (``split_halves``): δ from two random halves of the stars, their correlation per field; the halves' covariance
of δ at lags of whole bins (the term's memory); and δ from separate G ranges, correlated per field.

Symbols
-------
==============  ============  ===============================================================
symbol          code          meaning
==============  ============  ===============================================================
f               ``fov``       the field of view: 1 or 2
b               ``bin``       the time bin, ⌊(t − t₀) / Δ⌋, Δ = ``bin_days``
r_k             ``r``         a quiet star's residual at an epoch [relative flux]
c_k, c          ``colour``    the star's BP − RP [mag]
c̄_{f,b}         ``cbar``      the bin's weighted mean colour
δ_{f,b}         ``delta``     the shared colour slope [relative flux per mag]
m_{f,b}         ``mean``      the bin's colourless weighted mean residual (``mean_by_g``: per G range)
s(t, f, c)      correction    the shared term at a star's epoch
x_k             ``x``         s at another star's epoch (``response``)
ρ_j             ``response``  colour class j's offset per unit δ (``class_response``) [mag]
κ, a            ``kappa``     that star class's response to s and to m
==============  ============  ===============================================================

Reference: the model and the code (notes/model), Chapter B3, "The instrument level" (the one noise model).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FIELDS = (1, 2)
BIN_DAYS = 1.0
MIN_EPOCHS = 30            # epochs in a bin for its slope
CLIP = 5.0                 # σ: residuals beyond it dropped


def residuals(y, sigma, mask, clip: float = CLIP):
    """Each star's flux less its median (rows: stars; columns: epochs), and the mask without the epochs beyond
    ``clip`` σ of it or without a finite value."""
    m = np.asarray(mask, bool) & np.isfinite(y) & np.isfinite(sigma) & (np.asarray(sigma) > 0)
    r = np.where(m, y, np.nan)
    r = r - np.nanmedian(r, axis=1, keepdims=True)
    m &= np.abs(np.nan_to_num(r)) < clip * np.where(m, sigma, np.inf)
    return np.nan_to_num(r), m


def regress(key, r, w, c, n_keys: int, min_epochs: int = MIN_EPOCHS) -> dict:
    """Per key, the weighted line of ``r`` against ``c`` (module docstring): slope, its error, mean colour, mean
    residual, epochs; NaN where a key has fewer than ``min_epochs``."""
    W = np.bincount(key, w, n_keys)
    safe = np.where(W > 0, W, 1.0)
    cbar = np.bincount(key, w * c, n_keys) / safe
    mean = np.bincount(key, w * r, n_keys) / safe
    dc = c - cbar[key]
    den = np.bincount(key, w * dc ** 2, n_keys)
    count = np.bincount(key, None, n_keys).astype(np.int64)
    good = (count >= min_epochs) & (den > 0)
    delta = np.full(n_keys, np.nan)
    delta[good] = np.bincount(key, w * dc * r, n_keys)[good] / den[good]
    error = np.full(n_keys, np.nan)
    error[good] = 1 / np.sqrt(den[good])
    return {"delta": delta, "error": error, "cbar": np.where(good, cbar, np.nan),
            "mean": np.where(good, mean, np.nan), "count": count}


@dataclass(frozen=True)
class SharedColour:
    """The shared colour slope per field and time bin (module docstring); arrays are (field, bin)."""

    t0: float
    bin_days: float
    delta: np.ndarray
    error: np.ndarray
    cbar: np.ndarray
    mean: np.ndarray
    count: np.ndarray
    g_edges: tuple = ()                    # with mean_by_g: the G ranges' edges
    mean_by_g: np.ndarray | None = None    # (G range, field, bin): the colourless mean of each G range

    def with_mean_by_g(self, g_edges, tables) -> SharedColour:
        """This table with the colourless mean of each G range (``tables``: one per range, measured on the same t₀)."""
        nb = self.delta.shape[1]
        stack = np.full((len(tables), len(FIELDS), nb), np.nan)
        for i, tab in enumerate(tables):
            n = min(nb, tab.mean.shape[1])
            stack[i, :, :n] = tab.mean[:, :n]
        return SharedColour(self.t0, self.bin_days, self.delta, self.error, self.cbar, self.mean, self.count,
                            tuple(float(g) for g in g_edges), stack)

    @classmethod
    def measure(cls, t, fov, r, sigma, colour, bin_days: float = BIN_DAYS, min_epochs: int = MIN_EPOCHS,
                t0: float | None = None) -> SharedColour:
        """From epochs (flat arrays; ``colour`` each epoch's star's): the slope per field and bin."""
        t, fov = np.asarray(t, float), np.asarray(fov)
        t0 = float(np.floor(np.min(t))) if t0 is None else float(t0)
        b = np.floor((t - t0) / bin_days).astype(np.int64)
        if np.any(b < 0):
            raise ValueError("epochs before t0")
        nb = int(b.max()) + 1
        out = {k: [] for k in ("delta", "error", "cbar", "mean", "count")}
        for f in FIELDS:
            sel = fov == f
            res = regress(b[sel], np.asarray(r, float)[sel], 1 / np.asarray(sigma, float)[sel] ** 2,
                          np.asarray(colour, float)[sel], nb, min_epochs)
            for k in out:
                out[k].append(res[k])
        return cls(t0, float(bin_days), *(np.array(out[k]) for k in ("delta", "error", "cbar", "mean", "count")))

    def lookup(self, t, fov):
        """(field row, bin, inside): where each epoch falls; ``inside`` false for an unknown field or a bin outside
        the table or without a slope."""
        t, fov = np.asarray(t, float), np.asarray(fov)
        row = np.where(fov == FIELDS[1], 1, 0)
        b = np.floor((t - self.t0) / self.bin_days).astype(np.int64)
        inside = np.isin(fov, FIELDS) & (b >= 0) & (b < self.delta.shape[1])
        bc = np.clip(b, 0, self.delta.shape[1] - 1)
        inside &= np.isfinite(self.delta[row, bc])
        return row, bc, inside

    def correction(self, t, fov, colour) -> np.ndarray:
        """s(t, f, c) at each epoch (module docstring); zero where ``lookup`` finds no slope."""
        row, b, inside = self.lookup(t, fov)
        s = self.delta[row, b] * (np.asarray(colour, float) - self.cbar[row, b])
        return np.where(inside, s, 0.0)

    def common(self, t, fov, G: float | None = None) -> np.ndarray:
        """m_{f,b} at each epoch (the colourless part; zero outside); with G and ``mean_by_g``, that of G's range
        (the nearest beyond the edges): the colourless part changes with G, the colour slope does not."""
        row, b, inside = self.lookup(t, fov)
        mean = self.mean
        if G is not None and self.mean_by_g is not None:
            k = int(np.clip(np.searchsorted(self.g_edges, G, side="right") - 1, 0, self.mean_by_g.shape[0] - 1))
            mean = self.mean_by_g[k]
            inside = inside & np.isfinite(mean[row, b])
        return np.where(inside, np.nan_to_num(mean[row, b]), 0.0)

    def to_npz(self, path):
        extra = {} if self.mean_by_g is None else {"g_edges": np.array(self.g_edges), "mean_by_g": self.mean_by_g}
        np.savez(path, t0=self.t0, bin_days=self.bin_days, delta=self.delta, error=self.error, cbar=self.cbar,
                 mean=self.mean, count=self.count, fields=np.array(FIELDS), **extra)

    @classmethod
    def from_npz(cls, path) -> SharedColour:
        with np.load(path, allow_pickle=False) as f:
            if tuple(f["fields"]) != FIELDS:
                raise ValueError(f"{path}: fields {tuple(f['fields'])}, not {FIELDS}")
            by_g = ((tuple(float(g) for g in f["g_edges"]), f["mean_by_g"]) if "mean_by_g" in f.files else ((), None))
            return cls(float(f["t0"]), float(f["bin_days"]), f["delta"], f["error"], f["cbar"], f["mean"], f["count"],
                       *by_g)


def split_halves(t, fov, r, sigma, colour, half, bin_days: float = BIN_DAYS, min_epochs: int = MIN_EPOCHS,
                 lags=(0, 1, 2, 3, 4, 6, 8, 16, 32)) -> dict:
    """The checks (module docstring): per field, the halves' correlation of δ, their covariance (the shared variance)
    at lags of whole bins, and the typical error; ``half`` 0 or 1 for each epoch."""
    t0 = float(np.floor(np.min(t)))
    tabs = [SharedColour.measure(t[half == h], fov[half == h], r[half == h], sigma[half == h], colour[half == h],
                                 bin_days, min_epochs, t0) for h in (0, 1)]
    nb = min(x.delta.shape[1] for x in tabs)
    out = {}
    for i, f in enumerate(FIELDS):
        a, b = tabs[0].delta[i, :nb], tabs[1].delta[i, :nb]
        ok = np.isfinite(a) & np.isfinite(b)
        a0 = np.where(ok, a - np.nanmean(a[ok]), np.nan)
        b0 = np.where(ok, b - np.nanmean(b[ok]), np.nan)
        cov = {}
        for lag in lags:
            x, z = a0[:nb - lag], b0[lag:]
            g = np.isfinite(x) & np.isfinite(z)
            cov[int(lag)] = float(np.mean(x[g] * z[g])) if g.any() else float("nan")
        out[f] = {"bins": int(ok.sum()), "corr": float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 else float("nan"),
                  "shared_var": cov[0], "cov_by_lag": cov, "error": float(np.nanmedian(tabs[0].error[i, :nb][ok]))}
    return out


def response(stars, table: SharedColour, edges, min_rows: int = 20, min_stars: int = 5) -> list:
    """κ and a per colour class of ``edges`` (module docstring); ``stars``: (colour, t, y, fov) or (colour, t, y, fov,
    G) each, G choosing the colourless mean of its range (``common``)."""
    edges = np.asarray(edges, float)
    sums = []
    for c, t, y, fov, *g in stars:
        if not np.isfinite(c) or not (edges[0] <= c < edges[-1]):
            continue
        _, _, inside = table.lookup(t, fov)
        if inside.sum() < min_rows:
            continue
        t, y, fov = np.asarray(t, float)[inside], np.asarray(y, float)[inside], np.asarray(fov)[inside]
        x, m = table.correction(t, fov, np.full(t.size, c)), table.common(t, fov, g[0] if g else None)
        X = np.stack([m - m.mean(), x - x.mean()], 1)
        sums.append((int(np.searchsorted(edges, c, side="right") - 1), float(c), X.T @ X, X.T @ (y - y.mean()),
                     float(np.std(x))))
    out = []
    for k in range(edges.size - 1):
        mine = [q for q in sums if q[0] == k]
        row = {"colour": [float(edges[k]), float(edges[k + 1])], "stars": len(mine)}
        if len(mine) >= min_stars:
            A, b = sum(q[2] for q in mine), sum(q[3] for q in mine)
            beta = np.linalg.solve(A, b)
            jack = np.array([np.linalg.solve(A - q[2], b - q[3]) for q in mine])
            err = np.sqrt((len(mine) - 1) / len(mine) * np.sum((jack - jack.mean(0)) ** 2, 0))
            row.update({"a": float(beta[0]), "a_error": float(err[0]), "kappa": float(beta[1]),
                        "kappa_error": float(err[1]), "median_colour": float(np.median([q[1] for q in mine])),
                        "x_rms": float(np.median([q[4] for q in mine]))})
        out.append(row)
    return out


def class_response(t, fov, r, sigma, colour, table: SharedColour, edges, min_epochs: int = 20) -> dict:
    """Per field and colour class of ``edges``: ρ_j, the class's mean residual less all stars' per bin, regressed on
    the table's δ (module docstring), beside the class's mean colour less the stars' (a straight line's value)."""
    t, fov, r, colour = np.asarray(t, float), np.asarray(fov), np.asarray(r, float), np.asarray(colour, float)
    w = 1 / np.asarray(sigma, float) ** 2
    b = np.floor((t - table.t0) / table.bin_days).astype(np.int64)
    nb = table.delta.shape[1]
    keep = (b >= 0) & (b < nb)
    out = {}
    for i, f in enumerate(FIELDS):
        sel = keep & (fov == f)
        key, ww, rr, cc = b[sel], w[sel], r[sel], colour[sel]
        W = np.bincount(key, ww, nb)
        everyone = np.bincount(key, ww * rr, nb) / np.where(W > 0, W, np.nan)
        cbar = float(np.sum(ww * cc) / np.sum(ww))
        d = table.delta[i]
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            cs = (cc >= lo) & (cc < hi)
            Wc = np.bincount(key[cs], ww[cs], nb)
            e = np.bincount(key[cs], ww[cs] * rr[cs], nb) / np.where(Wc > 0, Wc, np.nan) - everyone
            ok = np.isfinite(e) & np.isfinite(d) & (np.bincount(key[cs], None, nb) >= min_epochs)
            row = {"colour": [float(lo), float(hi)], "bins": int(ok.sum())}
            if ok.sum() > 2:
                dd = d[ok] - d[ok].mean()
                row["response"] = float(np.sum(e[ok] * dd) / np.sum(dd ** 2))
                row["line"] = float(np.sum(ww[cs] * cc[cs]) / np.sum(ww[cs]) - cbar)
            rows.append(row)
        out[f] = rows
    return out
