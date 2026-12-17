"""Download every sodium insertion electrode from the Materials Project.

Set MP_API_KEY in the environment. Never hard-code the key, and never commit it.
"""
import os
import pandas as pd
from mp_api.client import MPRester
from pymatgen.core import Element

FIELDS = ["id_discharge", "framework_formula", "formula_discharge", "average_voltage",
          "capacity_grav", "max_delta_volume", "stability_discharge"]

def main(out: str = "data/na_electrodes.csv") -> None:
    """Query every sodium insertion electrode and write the raw table to CSV."""
    with MPRester(os.environ["MP_API_KEY"]) as mpr:
        docs = mpr.materials.insertion_electrodes.search(
            working_ion=Element("Na"), all_fields=False, fields=FIELDS)
    df = pd.DataFrame([{f: getattr(d, f) for f in FIELDS} for d in docs])
    df.to_csv(out, index=False)
    print(f"{len(df)} rows -> {out}")

if __name__ == "__main__":
    main()
