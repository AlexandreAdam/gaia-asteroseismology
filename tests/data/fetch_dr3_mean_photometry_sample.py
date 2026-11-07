"""Fetch the Gaia DR3 mean-photometry test fixture (run once; needs astroquery and network).

    python tests/data/fetch_dr3_mean_photometry_sample.py

One small synchronous TAP query (no DataLink): 20 sources with random_index < 20, with
their mean flux and mean magnitude in G, BP and RP. The archive computes each magnitude
as -2.5 log10(F) + ZP, so the file validates our flux -> Vega magnitude conversion.
"""
from pathlib import Path

from astroquery.gaia import Gaia

OUT = Path(__file__).with_name("dr3_mean_photometry_sample.ecsv")
QUERY = """
SELECT TOP 20 source_id,
       phot_g_mean_flux,  phot_g_mean_mag,
       phot_bp_mean_flux, phot_bp_mean_mag,
       phot_rp_mean_flux, phot_rp_mean_mag
FROM gaiadr3.gaia_source
WHERE random_index < 20
ORDER BY random_index
"""


def main():
    tab = Gaia.launch_job(QUERY).get_results()
    tab.meta = {"description": "Gaia DR3 gaia_source mean photometry sample for unit tests",
                "query": QUERY.strip(), "source": "ESA Gaia archive TAP via astroquery"}
    tab.write(OUT, format="ascii.ecsv", overwrite=True)
    print(f"wrote {len(tab)} rows, {OUT.stat().st_size / 1e3:.1f} kB -> {OUT}")


if __name__ == "__main__":
    main()
