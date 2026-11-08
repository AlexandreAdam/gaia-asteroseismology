"""Reference sky positions of the studies, in ecliptic coordinates (λ, β) [deg].

Bulge and LMC converted from (l, b) = (1, −4) and (RA, Dec) = (80.9, −69.75). Each entry also
carries its ecliptic unit vector ``u`` and LaTeX labels for the figures.
"""
from gaia_asteroseismology.coordinates import ecliptic_to_unit_vector

POSITIONS = [
    dict(key="ecl0", mac="Ecl", name="Ecliptic", lam=60.0, beta=0.0),
    dict(key="b20", mac="Mid", name="Mid latitude", lam=150.0, beta=20.0),
    dict(key="b45", mac="Ridge", name="Coverage ridge", lam=240.0, beta=45.0),
    dict(key="b70", mac="High", name="High latitude", lam=330.0, beta=70.0),
    dict(key="bulge", mac="Bulge", name="Galactic bulge", lam=270.8, beta=-6.7),
    dict(key="lmc", mac="LMC", name="LMC", lam=312.5, beta=-85.4),
]
for p in POSITIONS:
    p["u"] = ecliptic_to_unit_vector(p["lam"], p["beta"])
    p["coord"] = rf"$(\lambda,\beta)=({p['lam']:.0f}^\circ,{p['beta']:.0f}^\circ)$"
    p["label"] = rf"{p['name']} {p['coord']}"
