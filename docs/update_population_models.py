"""Regenerate the model book's table of population models from population_inference.law_models (design §2b).

    python docs/update_population_models.py
"""
from pathlib import Path

from gaia_asteroseismology.population_inference.law_models import latex_table

TABLE = Path(__file__).parent.parent / "notes" / "tables" / "population_models.tex"

if __name__ == "__main__":
    TABLE.write_text(latex_table())
    print("updated", TABLE)
