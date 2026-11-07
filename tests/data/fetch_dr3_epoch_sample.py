"""Fetch the Gaia DR3 epoch-photometry test fixture (run once; needs astroquery and network).

    python tests/data/fetch_dr3_epoch_sample.py

Picks the 3 long-period variables with the smallest source_id among those with
10 < G < 14, downloads their DR3 EPOCH_PHOTOMETRY (all bands, all transits), and writes
tests/data/dr3_epoch_photometry_sample.ecsv. The archive publishes both flux and magnitude
per transit, so the file validates our flux → Vega magnitude conversion.
"""
from pathlib import Path

import numpy as np
from astropy.table import vstack
from astroquery.gaia import Gaia

OUT = Path(__file__).with_name("dr3_epoch_photometry_sample.ecsv")
QUERY = """
SELECT TOP 3 v.source_id
FROM gaiadr3.vari_long_period_variable AS v
JOIN gaiadr3.gaia_source AS g USING (source_id)
WHERE g.phot_g_mean_mag BETWEEN 10 AND 14 AND g.has_epoch_photometry = 'True'
ORDER BY v.source_id
"""
COLUMNS = ["source_id", "transit_id", "band", "time", "mag", "flux", "flux_error",
           "flux_over_error", "rejected_by_photometry", "rejected_by_variability", "other_flags"]


def main():
    ids = [int(s) for s in Gaia.launch_job(QUERY).get_results()["source_id"]]
    print("sources:", ids)
    data = Gaia.load_data(ids=ids, retrieval_type="EPOCH_PHOTOMETRY", data_release="Gaia DR3",
                          data_structure="INDIVIDUAL", format="votable")
    tables = [t.to_table() if hasattr(t, "to_table") else t
              for chunk in data.values() for t in (chunk if isinstance(chunk, list) else [chunk])]
    tab = vstack([t[[c for c in COLUMNS if c in t.colnames]] for t in tables])
    for c in tab.colnames:                 # drop masks so the ECSV stays plain
        if getattr(tab[c], "mask", None) is not None and tab[c].dtype.kind == "f":
            tab[c] = np.asarray(tab[c].filled(np.nan))
    tab.meta = {"description": "Gaia DR3 EPOCH_PHOTOMETRY sample for unit-conversion tests",
                "query": QUERY.strip(), "source": "ESA Gaia archive via astroquery"}
    tab.write(OUT, format="ascii.ecsv", overwrite=True)
    print(f"wrote {len(tab)} rows, {OUT.stat().st_size / 1e3:.0f} kB -> {OUT}")


if __name__ == "__main__":
    main()
