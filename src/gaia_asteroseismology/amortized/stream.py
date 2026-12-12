"""Simulated stars as tokens, drawn in memory, read through the same code as real files (M10.3; lab notebook A18).

A batch of stars is drawn with the self-challenge's generative model (``validation.self_challenge.draw_challenge``):
positions and DR4 epochs from an epoch library (``simulation.epoch_library``) of one split, the noise model and the
preset's systematics, and each star's signal from the nested template's training prior. Its exchange tables are
cleaned in memory exactly as a real exchange file is read (``observations.hdf5_files.lightcurves_from_exchange``),
and every star is put in relative flux exactly as the pipeline does (``star_inference.evidence_pipeline.centred_rows``:
each band divided by its interpolated reference flux and centred). The network therefore sees simulated stars and
real ones through one code path.

**Tokens** (A18, "The star encoder"). For a star with rows (t_k, b_k, y_k, σ_k, f_k, ψ_k) and first epoch
t₀ = min_k t_k, each row becomes

    Δt_k = t_k − t₀  (float64, kept apart: its Fourier features are computed in float64 by the network),
    v_k = (y_k, σ_k, [b_k = G], [b_k = BP], [b_k = RP], [f_k = 2], sin ψ_k, cos ψ_k)   (``VALUE_FEATURES``).

The network reads time only as these intervals: t₀ itself is not in the context (lab notebook A27, 2026-11-16). The
signal is stationary, and every instrument effect tied to absolute time (the drift, the bad epochs) is corrected at the
input, so t₀ carries no information about θ, and on real data it would only invite extrapolation.

The star's context is ``CONTEXT``; its parameters θ (``PARAMS``, d⁻¹) are what the network learns: the template's
seven, then a long secondary period's three (σ_L, ν_L, Q_L; T1.13), which a star drawn without an LSP carries at
``LSP_ABSENT`` (σ_L = 0) and a head without them never reads. ``pack`` pads a
list of stars to the longest of them, rounded up to the next length of a ladder (``PAD_LADDER``: 64, 128, 256, 512,
1024 rows), with a mask: a compiled step sees at most five shapes, and a batch costs about its own length (attention
quadratically), not the encoder's limit (the model book, Appendix BA).

**Batches under a memory budget.** Attention keeps B·H·L² weights a layer for the gradient, so a batch of B stars
padded to L rows costs memory ∝ B L². ``cut_by_length`` cuts stars sorted by length into batches of B(L) =
⌊B₀ min(1, (L_ref / L)²)⌋ stars, L the batch's padded length: B₀ stars up to L_ref = 512 rows (``ATTENTION_REFERENCE``),
a quarter of them at 1024. Without it, the longest stars of every pool filled a batch of B₀ = 256 at 1024 rows, about
45 GB of temporaries, beyond an A100 (the smoke run e4-loader-smoke, 2026-11-16).

**Random streams** (the held-out convention of A18): every stream comes from ``SeedSequence(seed, spawn_key=(split
code, …))``, with the split codes of ``simulation.epoch_library.SPLITS`` (train 0, validation 1, test 2), so streams
of different splits never overlap, and a held-out star never shares a sky position with a training star.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``dt``              Δt_k        time of row k since the star's first epoch [d]
``values``          v_k         the row's other features (``VALUE_FEATURES``)
``t0``              t₀          the star's first epoch [TCB d since 2010.0]
``theta``           θ           (A, ν_c, Γ, s, c, r_BP, r_RP, σ_L, ν_L, Q_L): the nested template's parameters, band
                                ratios and the LSP's
``mask``            —           true on real rows, false on padding
``ladder``          —           the padded lengths a batch may take (``PAD_LADDER``)
``reference``       L_ref       the length up to which a batch holds B₀ stars (``ATTENTION_REFERENCE``)
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B7, "The training data"; how it was chosen: the lab notebook (notes/lab_notebook),
Chapters A18, A19.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from ..observations.hdf5_files import lightcurves_from_exchange
from ..simulation.epoch_library import SPLITS
from ..simulation.template_prior import TemplatePrior
from ..star_inference.evidence_pipeline import centred_rows
from ..star_inference.instrument_model import InstrumentModel
from ..validation.self_challenge import ChallengeConfig, draw_challenge, exchange_attrs

PARAMS = ("amplitude", "frequency", "linewidth", "shape", "dnu_factor", "ratio_bp", "ratio_rp",
          "lsp_sigma", "lsp_frequency", "lsp_quality")
LSP_ABSENT = {"lsp_sigma": 0.0, "lsp_frequency": 1e-3, "lsp_quality": 5.0}     # θ's LSP where a star has none
VALUE_FEATURES = ("y", "sigma", "band_G", "band_BP", "band_RP", "fov_2", "sin_psi", "cos_psi")
CONTEXT = ("G", "bp_rp", "L", "Teff", "ra", "dec", "n_rows")
PAD_LADDER = (64, 128, 256, 512, 1024)
ATTENTION_REFERENCE = 512


def stream_rng(seed: int, split: str, *keys: int):
    """The random generator of one stream: ``SeedSequence(seed, spawn_key=(split code, *keys))``."""
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(SPLITS[split], *keys)))


@dataclass(frozen=True)
class StarTokens:
    """One star: its rows as tokens, its context and its parameters (module docstring)."""

    source_id: int
    dt: np.ndarray          # (n,) float64
    values: np.ndarray      # (n, len(VALUE_FEATURES)) float32
    context: np.ndarray     # (len(CONTEXT),) float64
    theta: np.ndarray       # (len(PARAMS),) float64

    @property
    def n_rows(self) -> int:
        return int(self.dt.size)


def tokens(lc, source, theta, jitter: float = 0.0, instrument=None) -> StarTokens:
    """A star's tokens from its clean light curve, its ``Source`` and its parameters (module docstring); each row's
    error is the instrument's whole noise, σ_k = v_k^½ with v_k its ``InstrumentModel.noise_variance`` (lab notebook
    A27: the network reads the corrected errors; the stage does the same on DR4): σ_rep,k² + j² with a jitter, the
    calibrated error scale or noise curve where the instrument has one (audit B1, design/single_source_of_truth.md R3).
    ``jitter``: the star's fitted jitter, an instrument of that jitter alone. ``instrument``: the star's
    ``InstrumentModel`` (the per-star stage, audit F5): the rows the likelihood sees, its drift removed (``jitter``
    then ignored)."""
    t, band, y, sigma, fov, psi = centred_rows(lc)
    if instrument is None:
        instrument = InstrumentModel(jitter=float(jitter))
    y = instrument.correct(t, band, y)
    sigma = np.sqrt(instrument.noise_variance(sigma, band))
    t0 = float(np.min(t))
    psi = np.zeros_like(t) if psi is None else np.asarray(psi, float)
    fov = np.ones_like(band) if fov is None else np.asarray(fov)
    values = np.stack([y, sigma, band == 0, band == 1, band == 2, fov == 2, np.sin(psi), np.cos(psi)],
                      axis=1).astype(np.float32)
    context = np.array([source.G, source.bp_rp, source.L, source.Teff, source.ra, source.dec, t.size], float)
    return StarTokens(int(source.source_id), t - t0, values, context, np.asarray(theta, float))


def jitter_by_source(truth: dict) -> dict:
    """Each star's fitted jitter (``jitter_fit``, the v2 stream), by source_id; empty when the truth has none."""
    if "jitter_fit" not in truth:
        return {}
    return {int(s): float(j) for s, j in zip(truth["source_id"], truth["jitter_fit"], strict=True) if np.isfinite(j)}


def theta_by_source(truth: dict) -> dict:
    """θ of every star of a self-challenge truth table drawn with the nested template, by source_id (d⁻¹); the band
    ratios are the star's own; the LSP's from its period (``lsp_period``, d), ``LSP_ABSENT`` for a star without one
    (``PARAMS``)."""
    nu_c = np.asarray(truth["numax"], float)                  # d⁻¹ in memory (files hold µHz)
    n = nu_c.size
    sig = np.asarray(truth.get("lsp_sigma", np.full(n, np.nan)), float)
    has = np.isfinite(sig) & (sig > 0)
    period = np.asarray(truth.get("lsp_period", np.full(n, np.nan)), float)
    quality = np.asarray(truth.get("lsp_quality", np.full(n, np.nan)), float)
    columns = (np.asarray(truth["nested_template_total_rms"], float), nu_c, nu_c / np.asarray(truth["Q"], float),
               np.asarray(truth["nested_template_shape"], float), np.asarray(truth["nested_template_dnu_factor"], float),
               np.asarray(truth["ratio_BP"], float), np.asarray(truth["ratio_RP"], float),
               np.where(has, sig, LSP_ABSENT["lsp_sigma"]),
               np.where(has, 1.0 / np.where(has, period, 1.0), LSP_ABSENT["lsp_frequency"]),
               np.where(has, quality, LSP_ABSENT["lsp_quality"]))
    return {int(s): np.array([c[j] for c in columns]) for j, s in enumerate(truth["source_id"])}


G_ONLY = {"bands": (0,)}            # the simulator's override for G-band-only stars (no BP, no RP rows)

PRESETS = {"calibrated": ChallengeConfig.calibrated, "calibrated_v2": ChallengeConfig.calibrated_v2,
           "calibrated_v3": ChallengeConfig.calibrated_v3, "calibrated_v4": ChallengeConfig.calibrated_v4,
           "calibrated_v5": ChallengeConfig.calibrated_v5,
           "default": ChallengeConfig,
           "matching_inference": ChallengeConfig.matching_inference}


def challenge_config(n_stars: int, *, library=None, split: str = "train", prior=None, preset: str = "calibrated",
                     overrides: dict | None = None):
    """The self-challenge configuration of a stream: the preset's noise and systematics (``calibrated`` by default,
    the instrument applied to the input as on real data, lab notebook A27), the template prior, the library's split."""
    if preset not in PRESETS:
        raise ValueError(f"preset {preset!r}: one of {sorted(PRESETS)}")
    make = PRESETS[preset]
    return make(n_stars=n_stars, signal_prior=prior or TemplatePrior(), epoch_library=library, library_split=split,
                **(overrides or {}))


def draw_stars(n: int, rng, *, library=None, split: str = "train", prior=None, preset: str = "calibrated",
               overrides: dict | None = None):
    """n simulated stars as ``StarTokens`` (stars that cleaning empties are dropped), and the cleaned light-curve
    file they came from."""
    challenge = draw_challenge(challenge_config(n, library=library, split=split, prior=prior, preset=preset,
                                                overrides=overrides), rng)
    stars, lcf = draw_tokens(challenge, with_file=True)
    return stars, lcf, challenge


def draw_tokens(challenge, with_file: bool = False):
    """A drawn challenge's stars as ``StarTokens`` (cleaned first; the fitted jitter folded in, the v2 stream; with the
    one noise model planted, σ_k its white part at the star's G bin, as the stage gives it), and, with ``with_file``,
    the cleaned light-curve file."""
    lcf = lightcurves_from_exchange(challenge.sources, challenge.rows, exchange_attrs())
    theta = theta_by_source(challenge.truth)
    jitter = jitter_by_source(challenge.truth)
    table = getattr(challenge, "noise_table", None)
    stars = [tokens(lc, src, theta[int(src.source_id)], jitter.get(int(src.source_id), 0.0),
                    instrument=None if table is None else InstrumentModel(noise_theta=table.for_star(src.G, src.bp_rp)))
             for lc, src in zip(lcf.lightcurves, lcf.sources, strict=True)]
    return (stars, lcf) if with_file else stars


def padded_length(n: int, ladder=PAD_LADDER) -> int:
    """The first length of ``ladder`` that holds n rows; beyond the ladder, a multiple of its last."""
    for length in ladder:
        if n <= length:
            return int(length)
    return int(np.ceil(n / ladder[-1]) * ladder[-1])


def pack(stars, ladder=PAD_LADDER) -> dict:
    """Pad a list of stars to one batch (module docstring): dt, values, mask, context, theta, n_rows, source_id."""
    if not stars:
        raise ValueError("pack needs at least one star")
    n_pad = padded_length(max(s.n_rows for s in stars), ladder)
    b, f = len(stars), len(VALUE_FEATURES)
    dt = np.zeros((b, n_pad))
    values = np.zeros((b, n_pad, f), np.float32)
    mask = np.zeros((b, n_pad), bool)
    for i, s in enumerate(stars):
        dt[i, : s.n_rows], values[i, : s.n_rows], mask[i, : s.n_rows] = s.dt, s.values, True
    return {"dt": dt, "values": values, "mask": mask,
            "context": np.stack([s.context for s in stars]), "theta": np.stack([s.theta for s in stars]),
            "n_rows": np.array([s.n_rows for s in stars], np.int64),
            "source_id": np.array([s.source_id for s in stars], np.int64)}


def batch_size_at(batch_size: int, length: int, reference: int = ATTENTION_REFERENCE) -> int:
    """B(L): the stars a batch padded to ``length`` rows may hold under the memory budget (module docstring)."""
    return max(1, int(batch_size * min(1.0, (reference / length) ** 2)))


def cut_by_length(stars, batch_size: int, ladder=PAD_LADDER, reference: int = ATTENTION_REFERENCE) -> list:
    """Stars sorted by rows, cut into consecutive batches of B(L) stars (module docstring); the last may be short."""
    stars = sorted(stars, key=lambda s: s.n_rows)
    groups, i = [], 0
    while i < len(stars):
        size = batch_size
        size = batch_size_at(batch_size, padded_length(max(s.n_rows for s in stars[i:i + size]), ladder), reference)
        groups.append(stars[i:i + size])
        i += size
    return groups


def buckets(stars, batch_size: int, rng, ladder=PAD_LADDER, reference: int = ATTENTION_REFERENCE) -> list:
    """Cut a pool of stars into batches of similar length under the memory budget (``cut_by_length``), keep the full
    ones, and shuffle them, so each batch is padded to little more than its own stars' length."""
    groups = cut_by_length(stars, batch_size, ladder, reference)
    full = [g for g in groups
            if len(g) == batch_size_at(batch_size, padded_length(max(s.n_rows for s in g), ladder), reference)]
    groups = full or groups
    return [groups[i] for i in rng.permutation(len(groups))]


def write_params(path, columns: dict, **attrs):
    """Write a stored set's ``params.h5`` (atomically): its columns, and ``attrs`` in the header (JSON for dicts)."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with h5py.File(tmp, "w") as h5:
        group = h5.create_group("params")
        for k, v in columns.items():
            group.create_dataset(k, data=v)
        h5.attrs.update({k: json.dumps(v) if isinstance(v, (dict, list, tuple)) else v for k, v in attrs.items()})
    tmp.replace(path)
    return path


INSTRUMENT_FIELDS = ("drift_rms", "drift_timescale", "drift_step_rms", "drift_residual", "drop_bad_epoch_rows",
                     "outlier_rate", "n_bad_epochs", "error_scale", "error_jitter", "noise_dof", "fov_offset_rms",
                     "blend_fraction", "blend_harmonics", "band_ratio_scatter", "jitter_range", "jitter_fit_scatter",
                     "error_row_scatter", "error_factor_range", "outlier_rate_range",
                     "jitter_lognormal", "error_factor_lognormal", "noise_bounds")


def write_instrument(path, challenge, config):
    """A stored set's ``instrument.h5`` (atomically): the draw's population-level systematics, as the exact likelihood
    needs them (lab notebook A27): the drift left in the data (the residual, under the ``calibrated`` preset) on its
    time grid, the shared bad epochs (centres, half-width, shifts per band), and the preset's instrument settings
    (outlier rate, error scale, …) in the header."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with h5py.File(tmp, "w") as h5:
        for name, table in challenge.systematics.items():
            group = h5.create_group(name.removeprefix("truth_"))
            for k, v in table.items():
                group.create_dataset(k, data=np.asarray(v))
        h5.attrs.update({k: (np.nan if getattr(config, k) is None else getattr(config, k)) for k in INSTRUMENT_FIELDS})
        if getattr(config, "blend_prior", None) is not None:          # the v2 stream's blends: their prior's settings
            h5.attrs["blend_prior"] = repr(config.blend_prior)
        if getattr(config, "scan_floor", None) is not None:           # the v3 stream's instrumental ψ floor
            h5.attrs["scan_floor"] = repr(config.scan_floor)
    tmp.replace(path)
    return path


def read_instrument(path) -> dict:
    """A stored set's ``instrument.h5``: {"drift": {...}, "bad_epochs": {...}, "attrs": {...}} (the groups present)."""
    with h5py.File(path, "r") as h5:
        out = {name: {k: v[()] for k, v in group.items()} for name, group in h5.items()}
        out["attrs"] = dict(h5.attrs)
    return out


def read_params(path) -> dict:
    """A stored set's ``params.h5``: the columns, and the header (JSON fields decoded)."""
    with h5py.File(path, "r") as h5:
        columns = {k: v[()] for k, v in h5["params"].items()}
        attrs = dict(h5.attrs)
    for k in ("prior", "parameters", "context"):
        if k in attrs:
            attrs[k] = json.loads(attrs[k])
    return {"columns": columns, "attrs": attrs}
