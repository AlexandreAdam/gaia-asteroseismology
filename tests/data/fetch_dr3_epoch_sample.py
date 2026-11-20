"""Fetch the Gaia DR3 epoch-photometry test fixtures (run once; needs astroquery and network).

    python tests/data/fetch_dr3_epoch_sample.py

Picks the 3 long-period variables with the smallest source_id among those with 10 < G < 14 and downloads their DR3
EPOCH_PHOTOMETRY (all bands, all transits) in both serialisations the archive serves (the flat ``INDIVIDUAL`` one
was retired in November 2026):

* ``DATAMODEL_STANDARD`` (the IVOA-style time series) into ``dr3_epoch_photometry_sample.ecsv``: the file the
  unit-conversion test reads (flux and the archive's magnitude per transit);
* ``DATAMODEL_GAIA`` (DPAC's own model, the one the DR4 draft data model describes for DR4) into
  ``dr3_epoch_photometry_gaia.ecsv``: the reader's DR3 input.

Every column is kept as delivered (array columns, one row per source in DR3's Gaia model, are written as ECSV
arrays). The archive is closed from 2026-11-25 12:00 CET until DR4 (2026-12-02).
"""
from pathlib import Path

import numpy as np
from astropy.table import vstack
from astroquery.gaia import Gaia

HERE = Path(__file__).parent
OUT = {"DATAMODEL_STANDARD": HERE / "dr3_epoch_photometry_sample.ecsv",
       "DATAMODEL_GAIA": HERE / "dr3_epoch_photometry_gaia.ecsv"}
QUERY = """
SELECT TOP 3 v.source_id
FROM gaiadr3.vari_long_period_variable AS v
JOIN gaiadr3.gaia_source AS g USING (source_id)
WHERE g.phot_g_mean_mag BETWEEN 10 AND 14 AND g.has_epoch_photometry = 'True'
ORDER BY v.source_id
"""


def plain(tab):
    """Masked float columns to NaN, so the ECSV stays plain."""
    for c in tab.colnames:
        if getattr(tab[c], "mask", None) is not None and tab[c].dtype.kind == "f":
            tab[c] = np.asarray(tab[c].filled(np.nan))
    return tab


def fetch(ids, structure):
    data = Gaia.load_data(ids=ids, retrieval_type="EPOCH_PHOTOMETRY", data_release="Gaia DR3",
                          data_structure=structure, format="votable")
    tables = [t.to_table() if hasattr(t, "to_table") else t
              for chunk in data.values() for t in (chunk if isinstance(chunk, list) else [chunk])]
    tab = plain(vstack(tables, metadata_conflicts="silent"))
    tab.meta = {"description": f"Gaia DR3 EPOCH_PHOTOMETRY sample, {structure}", "query": QUERY.strip(),
                "source": "ESA Gaia archive via astroquery"}
    tab.write(OUT[structure], format="ascii.ecsv", overwrite=True)
    print(f"{structure}: {len(tab)} rows, columns {tab.colnames}")
    print(f"  {OUT[structure].stat().st_size / 1e3:.0f} kB -> {OUT[structure]}")


def main():
    ids = [int(s) for s in Gaia.launch_job(QUERY).get_results()["source_id"]]
    print("sources:", ids)
    for structure in OUT:
        fetch(ids, structure)


if __name__ == "__main__":
    main()
