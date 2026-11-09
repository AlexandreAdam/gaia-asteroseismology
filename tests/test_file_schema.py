"""Schema v1 of the file contract (design M3, D3–D7)."""
import ast
from pathlib import Path

import pytest

from gaia_asteroseismology import conventions
from gaia_asteroseismology.observations import file_schema as fs
from gaia_asteroseismology.observations.photometric_systems import Band
from gaia_asteroseismology.observations.unit_conversions import Unit


def test_schema_imports_only_the_standard_library():
    tree = ast.parse(Path(fs.__file__).read_text())
    modules = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    modules |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert modules <= {"__future__", "dataclasses"}, modules


def test_codes_match_the_package():
    assert fs.BAND_CODES == {b.name: int(b) for b in Band}
    assert set(fs.UNITS) == {u.value for u in Unit}
    assert fs.TIME_REFERENCE_JD == conventions.TIME_REFERENCE_JD
    assert set(fs.ABSOLUTE_FLUX_UNITS) | set(fs.MAGNITUDE_UNITS) | {"relative_flux"} == set(fs.UNITS)


@pytest.mark.parametrize("spec, group, required", [
    (fs.LIGHTCURVES_EXCHANGE, "/sources", {"source_id", "ra", "dec"}),
    (fs.LIGHTCURVES_EXCHANGE, "/lightcurves", {"source_id", "time", "value", "error", "band"}),
    (fs.LIGHTCURVES_CLEAN, "/sources", {"source_id", "ra", "dec", "start", "count"}),
    (fs.LIGHTCURVES_CLEAN, "/lightcurves", {"source_id", "time", "value", "error", "band",
                                            "transit_id", "fov", "psi", "flag", "raw_row"}),
    (fs.TRUTH, "/truth", {"source_id", "variability_class"}),
    (fs.ESTIMATES, "/estimates", {"source_id", "detected", "log_bayes_factor", "numax",
                                  "numax_lo", "numax_hi", "dnu", "dnu_lo", "dnu_hi",
                                  "n_rows_used"}),
])
def test_required_columns(spec, group, required):
    assert set(spec.table(group).required_names) == required


def test_required_attributes():
    req = {a.name for a in fs.LIGHTCURVES_EXCHANGE.attributes if a.required}
    assert req == {"file_kind", "schema_version", "unit", "photometric_system", "time_scale",
                   "time_reference_jd", "producer"}
    assert {"source_file", "source_sha256"} <= {a.name for a in fs.LIGHTCURVES_CLEAN.attributes}


def test_clean_layout_extends_exchange():
    """A clean file is a valid exchange file: same attributes and columns, more of them required."""
    for ex in fs.LIGHTCURVES_EXCHANGE.tables:
        cl = fs.LIGHTCURVES_CLEAN.table(ex.group)
        assert set(ex.names) <= set(cl.names)
        for c in ex.columns:
            assert cl.column(c.name).kind == c.kind
    assert {a.name for a in fs.LIGHTCURVES_EXCHANGE.attributes} <= \
        {a.name for a in fs.LIGHTCURVES_CLEAN.attributes}


def test_frequencies_in_microhertz():
    for spec, group in ((fs.TRUTH, "/truth"), (fs.ESTIMATES, "/estimates")):
        for c in spec.table(group).columns:
            if c.name.startswith(("numax", "dnu")):
                assert c.unit == fs.MICROHERTZ


def test_spec_for():
    assert fs.spec_for("lightcurves") is fs.LIGHTCURVES_EXCHANGE
    assert fs.spec_for("lightcurves", "clean") is fs.LIGHTCURVES_CLEAN
    assert fs.spec_for("truth") is fs.TRUTH
    with pytest.raises(ValueError):
        fs.spec_for("spectra")


def test_flag_bits_partition_sixteen_bits():
    assert fs.FLAG_UNUSABLE == 1
    assert sorted((0, *fs.PRODUCER_FLAG_BITS, *fs.PIPELINE_FLAG_BITS)) == list(range(16))


@pytest.mark.parametrize("spec", fs.SPECS, ids=lambda s: f"{s.kind}-{s.layout}")
def test_render_lists_every_column_and_attribute(spec):
    md = fs.render_markdown(spec)
    for a in spec.attributes:
        assert f"`{a.name}`" in md
    for t in spec.tables:
        assert f"`{t.group}`" in md
        for c in t.columns:
            assert f"| `{c.name}` |" in md
    assert "| 8–15 |" in fs.render_flag_bits()


def test_unknown_kind_rejected():
    with pytest.raises(ValueError):
        fs.Column("x", "complex", True, "", "complex128", "")
