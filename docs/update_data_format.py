"""Regenerate the schema tables in docs/data_format.md from file_schema (design M3, D7).

    python docs/update_data_format.py
"""
from pathlib import Path

from gaia_asteroseismology.observations.file_schema import update_doc

DOC = Path(__file__).with_name("data_format.md")

if __name__ == "__main__":
    DOC.write_text(update_doc(DOC.read_text()))
    print("updated", DOC)
