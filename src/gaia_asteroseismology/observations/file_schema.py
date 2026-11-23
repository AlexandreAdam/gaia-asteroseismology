"""Schema v1 of the light-curve, truth and estimates files, written as data.

This module is the single source of the file contract (design M3, D3–D7). The validator reads it,
the reader and writer use its names, and the tables of ``docs/data_format.md`` are rendered from
it. It imports only the standard library, so it can be handed out on its own (with the clean-up
and the validator) to anyone who writes our files.

Files
-----
Every file is HDF5. Its root attributes form a header (``file_kind``, ``schema_version``, …), and
each table is a group whose columns are 1-D datasets of equal length, like the columns of a CSV.

* **Light curves**, two layouts (M3 D2):

  - *exchange*: what any producer writes. ``/sources`` (one row per star) and ``/lightcurves``
    (one row per measurement, in any order, each row carrying its ``source_id``);
  - *clean*: what we write after the clean-up. The same tables, plus ``start``/``count`` in
    ``/sources``, rows grouped by star and sorted by time, every row usable, time in TCB days
    since 2010.0, and a ``/cleaning`` report linking each row to the exchange file.

* **Truth**: ``/truth`` (one row per star) and optionally ``/truth_rows`` (injected outliers).
* **Estimates**: ``/estimates`` (one row per star of the exchange file).

Column kinds
------------
The validator checks a column's *kind*, not its width: ``integer`` (any signed or unsigned
integer), ``float`` (float32 or float64), ``float64``, ``bool``, ``string`` (UTF-8). Our writer
stores the ``dtype`` given for each column.

Time (M3 D4)
------------
Times are days since ``time_reference_jd`` in the scale ``time_scale`` (TCB or TDB). The reader
converts to TCB days since 2010.0, JD 2455197.5:

    t_TCB = (t_scale + JD_ref − JD_2010) + Δ_TCB−TDB,

with Δ from IAU 2006 Resolution B3 (see ``conventions``).

Flag bits (M3 D6)
-----------------
``flag`` is a 16-bit mask: bit 0 marks a row the producer considers unusable (the clean-up
drops it), bits 1–7 are the producer's own reasons, bits 8–15 are our quality cuts.

Symbols
-------
=======================  ======  ===============================================================
code                     math    meaning
=======================  ======  ===============================================================
``SCHEMA_VERSION``       —       version of this contract, 1
``TIME_REFERENCE_JD``    JD₀     our time origin, 2455197.5 (2010.0)
``BAND_CODES``           b       G = 0, BP = 1, RP = 2
``FOV_CODES``            —       field of view: 1, 2, or −1 unknown
``UNITS``                —       units a file may declare for ``value`` and ``error``
``Column``               —       one column: name, kind, required, unit, dtype, description
``Table``                —       one group of columns, with its key
``FileSpec``             —       one file: kind, header attributes, tables
``FLAG_UNUSABLE``        —       bit 0 of ``flag``
=======================  ======  ===============================================================

Reference: the model and the code (notes/model), Chapter B1, "Light curves, sources and files".
"""
from __future__ import annotations

from dataclasses import dataclass

SCHEMA_VERSION = 1
"""Version of this contract. Bumped by any change to required columns or attributes."""

TIME_REFERENCE_JD = 2455197.5
"""Our time origin: JD (TCB) of 2010-01-01T00:00. Equal to ``conventions.TIME_REFERENCE_JD``."""

TIME_SCALES = ("TCB", "TDB")
"""Time scales a file may declare; the reader converts TDB to TCB."""

BAND_CODES = {"G": 0, "BP": 1, "RP": 2}
"""Integer code of each Gaia band, as stored in ``band``. Equal to ``Band``."""

FOV_CODES = {"FOV1": 1, "FOV2": 2, "unknown": -1}
"""Field-of-view codes, as stored in ``fov``."""

UNITS = ("gaia_flux", "vega_mag", "ab_mag", "flux_density_jy", "relative_flux")
"""Units a light-curve file may declare for ``value`` and ``error``. Equal to ``Unit``."""

ABSOLUTE_FLUX_UNITS = ("gaia_flux", "flux_density_jy")
"""Units in which ``value`` is a flux: the clean-up drops ``value ≤ 0``."""

MAGNITUDE_UNITS = ("vega_mag", "ab_mag")

FILE_KINDS = ("lightcurves", "truth", "estimates")

LAYOUTS = ("exchange", "clean")
"""Layouts of a light-curve file (M3 D2). A file without the ``layout`` attribute is exchange."""

KINDS = ("integer", "float", "float64", "bool", "string")

MICROHERTZ = "uHz"
"""Unit string of νmax and Δν in truth and estimates files (M3 D5)."""

FLAG_UNUSABLE = 1 << 0
"""Flag bit 0: the producer marks the row unusable; the clean-up drops it."""

PRODUCER_FLAG_BITS = tuple(range(1, 8))
PIPELINE_FLAG_BITS = tuple(range(8, 16))


@dataclass(frozen=True)
class FlagBits:
    """A range of bits of ``flag`` and what they mean."""

    bits: str
    meaning: str
    set_by: str


FLAG_BITS = (
    FlagBits("0", "the producer marks the row unusable; the clean-up drops it",
             "producer (Gaia or the provider)"),
    FlagBits("1–7", "reserved for the producer's own reasons (DR4 flags map here)", "producer"),
    FlagBits("8–15", "our quality cuts; rows are kept and flagged", "our pipeline"),
)


@dataclass(frozen=True)
class Column:
    """One column of a table: a 1-D dataset in the table's group."""

    name: str
    kind: str
    required: bool
    unit: str
    dtype: str
    description: str

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown kind {self.kind!r} for column {self.name}")


@dataclass(frozen=True)
class Attribute:
    """One attribute of the root group (the file header)."""

    name: str
    kind: str
    required: bool
    description: str
    allowed: tuple = ()


@dataclass(frozen=True)
class Table:
    """One group of equal-length columns. ``key`` names the columns that must be unique together."""

    group: str
    description: str
    columns: tuple[Column, ...]
    required: bool = True
    key: tuple[str, ...] = ()

    def column(self, name: str) -> Column:
        for c in self.columns:
            if c.name == name:
                return c
        raise KeyError(f"{self.group} has no column {name!r}")

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns)

    @property
    def required_names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns if c.required)


@dataclass(frozen=True)
class FileSpec:
    """One file: its kind, its layout (light curves only), header attributes and tables."""

    kind: str
    layout: str
    description: str
    attributes: tuple[Attribute, ...]
    tables: tuple[Table, ...]

    def table(self, group: str) -> Table:
        for t in self.tables:
            if t.group == group:
                return t
        raise KeyError(f"{self.kind} file has no table {group!r}")

    def attribute(self, name: str) -> Attribute:
        for a in self.attributes:
            if a.name == name:
                return a
        raise KeyError(f"{self.kind} file has no attribute {name!r}")


# ---------------------------------------------------------------- header attributes
def _common_attributes(kind: str) -> tuple[Attribute, ...]:
    return (
        Attribute("file_kind", "string", True, "what the file holds", (kind,)),
        Attribute("schema_version", "integer", True, "version of this contract",
                  (SCHEMA_VERSION,)),
    )


_LIGHTCURVE_ATTRIBUTES = (
    *_common_attributes("lightcurves"),
    Attribute("unit", "string", True, "unit of `value` and `error`", UNITS),
    Attribute("photometric_system", "string", True,
              "zero points used for magnitudes, e.g. \"Gaia DR3\""),
    Attribute("time_scale", "string", True, "time scale of `time`", TIME_SCALES),
    Attribute("time_reference_jd", "float", True,
              "Julian date of t = 0 in `time_scale` (ours: 2455197.5; BJD: 0.0)"),
    Attribute("producer", "string", True, "who or what wrote the file (name, code, version)"),
    Attribute("gaia_release", "string", False, "the Gaia data release the epochs come from", ("DR3", "DR4")),
    Attribute("layout", "string", False, "exchange (default) or clean", LAYOUTS),
    Attribute("created", "string", False, "ISO 8601 date and time of writing"),
)

# ---------------------------------------------------------------- light curves
_SOURCE_COLUMNS = (
    Column("source_id", "integer", True, "", "int64", "star identity; unique"),
    Column("ra", "float", True, "deg", "float64", "right ascension, ICRS, in [0, 360)"),
    Column("dec", "float", True, "deg", "float64", "declination, ICRS, in [−90, 90]"),
    Column("G", "float", False, "mag", "float64", "mean G magnitude, Gaia Vega system"),
    Column("bp_rp", "float", False, "mag", "float64", "colour G_BP − G_RP"),
    Column("parallax", "float", False, "mas", "float64", "parallax"),
    Column("parallax_error", "float", False, "mas", "float64", "parallax uncertainty"),
    Column("L", "float", False, "Lsun", "float64", "luminosity"),
    Column("L_error", "float", False, "Lsun", "float64", "luminosity uncertainty"),
    Column("Teff", "float", False, "K", "float64", "effective temperature"),
    Column("Teff_error", "float", False, "K", "float64", "effective temperature uncertainty"),
    *(Column(f"f_ref_{b}", "float", False, "gaia_flux", "float64",
             f"reference flux in {b}; required when unit = relative_flux")
      for b in BAND_CODES),
)

_ROW_COLUMNS = (
    Column("source_id", "integer", True, "", "int64", "star of this row; must appear in /sources"),
    Column("time", "float64", True, "d", "float64",
           "days since `time_reference_jd`, in `time_scale`"),
    Column("value", "float", True, "(file unit)", "float64", "measurement, in the file's `unit`"),
    Column("error", "float", True, "(file unit)", "float64", "1σ uncertainty of `value`"),
    Column("band", "integer", True, "", "int8", "0 = G, 1 = BP, 2 = RP"),
    Column("transit_id", "integer", False, "", "int64",
           "transit identity; (source_id, transit_id, band) identifies a measurement"),
    Column("fov", "integer", False, "", "int8", "field of view: 1, 2, or −1 unknown"),
    Column("psi", "float", False, "rad", "float64", "scan angle"),
    Column("flag", "integer", False, "", "uint16", "bit mask; 0 = good (see flag bits)"),
)

LIGHTCURVES_EXCHANGE = FileSpec(
    kind="lightcurves", layout="exchange",
    description="Light curves as any producer writes them: two flat tables, rows in any order.",
    attributes=_LIGHTCURVE_ATTRIBUTES,
    tables=(
        Table("/sources", "one row per star", _SOURCE_COLUMNS, key=("source_id",)),
        Table("/lightcurves", "one row per measurement, in any order", _ROW_COLUMNS),
    ),
)

_CLEANING_COLUMNS = (
    Column("row", "integer", True, "", "int64", "row index in /lightcurves of the exchange file"),
    Column("reason", "integer", True, "", "uint8", "why it was dropped (clean-up reason code)"),
)

LIGHTCURVES_CLEAN = FileSpec(
    kind="lightcurves", layout="clean",
    description="Light curves after validation and clean-up: grouped by star, sorted by time, "
                "every row usable, time in TCB days since 2010.0.",
    attributes=(*_LIGHTCURVE_ATTRIBUTES,
                Attribute("source_file", "string", True, "name of the exchange file cleaned"),
                Attribute("source_sha256", "string", True, "sha256 of the exchange file")),
    tables=(
        Table("/sources", "one row per star with at least one usable row",
              (*_SOURCE_COLUMNS,
               Column("start", "integer", True, "", "int64", "first row of the star"),
               Column("count", "integer", True, "", "int64", "number of rows of the star")),
              key=("source_id",)),
        Table("/lightcurves", "rows of each star together, in /sources order, sorted by time",
              (*_ROW_COLUMNS[:5],
               *(Column(c.name, c.kind, True, c.unit, c.dtype, c.description)
                 for c in _ROW_COLUMNS[5:]),
               Column("raw_row", "integer", True, "", "int64",
                      "row index in /lightcurves of the exchange file")),
              key=("source_id", "transit_id", "band")),
        Table("/cleaning", "rows of the exchange file the clean-up dropped", _CLEANING_COLUMNS,
              key=("row",)),
        Table("/cleaning_sources", "stars of the exchange file left with no usable row",
              (Column("source_id", "integer", True, "", "int64", "star identity"),),
              key=("source_id",)),
    ),
)

# ---------------------------------------------------------------- truth and estimates
TRUTH = FileSpec(
    kind="truth", layout="",
    description="The answers, written by whoever simulated the light curves; opened only to score.",
    attributes=(
        *_common_attributes("truth"),
        Attribute("lightcurve_sha256", "string", True, "sha256 of the light-curve file described"),
        Attribute("lightcurve_file", "string", False, "name of that file"),
        Attribute("producer", "string", False, "who or what wrote the file"),
    ),
    tables=(
        Table("/truth", "one row per star; extra columns allowed (give them a `units` attribute)",
              (Column("source_id", "integer", True, "", "int64", "star identity"),
               Column("variability_class", "string", True, "", "string",
                      "solar_like, mode, constant (the model's classes); sinusoid, long_period "
                      "(misspecification tests); or the producer's own label"),
               Column("numax", "float", False, MICROHERTZ, "float64",
                      "frequency of maximum power; NaN if not solar-like"),
               Column("dnu", "float", False, MICROHERTZ, "float64",
                      "large frequency separation; NaN if not solar-like")),
              key=("source_id",)),
        Table("/truth_rows", "injected outliers (optional)",
              (Column("row", "integer", True, "", "int64",
                      "row index in /lightcurves of the light-curve file"),
               Column("outlier_type", "string", False, "", "string", "the producer's label")),
              required=False, key=("row",)),
    ),
)

ESTIMATES = FileSpec(
    kind="estimates", layout="",
    description="Our results, one row per star of the light-curve file.",
    attributes=(
        *_common_attributes("estimates"),
        Attribute("lightcurve_sha256", "string", True, "sha256 of the light-curve file analysed"),
        Attribute("pipeline_version", "string", True, "git hash of the pipeline"),
        Attribute("lightcurve_file", "string", False, "name of that file"),
    ),
    tables=(
        Table("/estimates", "one row per star; NaN where not measured",
              (Column("source_id", "integer", True, "", "int64", "star identity"),
               Column("detected", "bool", True, "", "bool", "solar-like oscillations detected"),
               Column("log_bayes_factor", "float", True, "", "float64",
                      "ln Bayes factor, oscillations vs none"),
               *(Column(f"{q}{s}", "float", True, MICROHERTZ, "float64", f"{q} {what}")
                 for q in ("numax", "dnu")
                 for s, what in (("", "posterior median"), ("_lo", "16th percentile"),
                                 ("_hi", "84th percentile"))),
               Column("n_rows_used", "integer", True, "", "int64",
                      "rows used after the clean-up")),
              key=("source_id",)),
    ),
)

SPECS = (LIGHTCURVES_EXCHANGE, LIGHTCURVES_CLEAN, TRUTH, ESTIMATES)


def spec_for(file_kind: str, layout: str | None = None) -> FileSpec:
    """The ``FileSpec`` of a file kind (and, for light curves, a layout; default exchange)."""
    if file_kind == "lightcurves":
        return LIGHTCURVES_CLEAN if layout == "clean" else LIGHTCURVES_EXCHANGE
    for spec in (TRUTH, ESTIMATES):
        if spec.kind == file_kind:
            return spec
    raise ValueError(f"unknown file_kind {file_kind!r}; expected one of {FILE_KINDS}")


# ---------------------------------------------------------------- rendering (docs, M3 D7)
def _md_table(header: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def render_markdown(spec: FileSpec) -> str:
    """Markdown tables of a file's header and tables, as embedded in ``docs/data_format.md``."""
    title = spec.kind + (f" ({spec.layout} layout)" if spec.layout else "")
    parts = [f"#### {title}", "", spec.description, "", "Header (root attributes):", "",
             _md_table(("attribute", "kind", "required", "description"),
                       [(f"`{a.name}`", a.kind, "yes" if a.required else "no",
                         a.description + (f"; one of {', '.join(map(str, a.allowed))}"
                                          if len(a.allowed) > 1 else
                                          f"; = {a.allowed[0]}" if a.allowed else ""))
                        for a in spec.attributes])]
    for table in spec.tables:
        parts += ["", f"`{table.group}`: {table.description}"
                  + ("" if table.required else " (optional table)") + ".", "",
                  _md_table(("column", "kind", "required", "unit", "description"),
                            [(f"`{c.name}`", c.kind, "yes" if c.required else "no", c.unit,
                              c.description) for c in table.columns])]
    return "\n".join(parts) + "\n"


def render_flag_bits() -> str:
    """Markdown table of the flag bits (M3 D6)."""
    return _md_table(("bits", "meaning", "set by"),
                     [(f.bits, f.meaning, f.set_by) for f in FLAG_BITS]) + "\n"


def doc_blocks() -> dict[str, str]:
    """The generated blocks of ``docs/data_format.md``, by name (M3 D7)."""
    blocks = {f"{s.kind}-{s.layout}" if s.layout else s.kind: render_markdown(s) for s in SPECS}
    blocks["flag-bits"] = render_flag_bits()
    return blocks


BLOCK_BEGIN = "<!-- generated from file_schema: {name} -->"
BLOCK_END = "<!-- end generated -->"


def update_doc(text: str) -> str:
    """``text`` with every generated block replaced by the current rendering."""
    for name, body in doc_blocks().items():
        begin = BLOCK_BEGIN.format(name=name)
        i = text.find(begin)
        if i < 0:
            raise ValueError(f"the document has no block {name!r}")
        j = text.index(BLOCK_END, i)
        text = text[:i] + begin + "\n" + body + text[j:]
    return text
