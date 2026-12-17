"""Clean the Materials Project electrodes and build Magpie composition features."""
import warnings
import numpy as np, pandas as pd
from pymatgen.core import Composition
from matminer.featurizers.composition import ElementProperty
warnings.filterwarnings("ignore")

def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Every exclusion has a physical reason, recorded here."""
    log = []
    n0 = len(df)
    df = df.dropna(subset=["formula_discharge", "framework_formula", "average_voltage"])
    log.append(("missing target or formula", n0 - len(df)))

    # Negative average voltage means sodiation is not favourable: these are alloying or
    # conversion anodes (Na3Fe, Na3Ni, Na2Sn...), not insertion cathodes.
    n = len(df); df = df[df.average_voltage > 0]
    log.append(("negative voltage (alloying anodes, not cathodes)", n - len(df)))

    # A volume change above 100% is not insertion into a stable host framework.
    n = len(df); df = df[df.max_delta_volume <= 1.0]
    log.append(("volume change > 100% (conversion, not insertion)", n - len(df)))

    for reason, k in log:
        if k:
            print(f"  removed {k:3d}: {reason}")
    print(f"  kept {len(df)} of {n0}")
    return df.reset_index(drop=True)

def build(csv_in: str = "data/na_electrodes.csv",
          csv_out: str = "data/na_features.csv") -> tuple[pd.DataFrame, list[str]]:
    """Clean the raw electrode table and append Magpie composition descriptors.

    Returns the featurised frame and the list of Magpie feature column names.
    """
    df = pd.read_csv(csv_in)
    df = clean(df)
    df["composition"] = df["formula_discharge"].map(Composition)
    f = ElementProperty.from_preset("magpie")
    f.set_n_jobs(1)
    df = f.featurize_dataframe(df, "composition", ignore_errors=True)
    cols = f.feature_labels()
    df = df.dropna(subset=cols).reset_index(drop=True)
    # Group label: the host framework, so analogues of one host stay in one fold.
    df["group"] = df["framework_formula"].map(lambda s: Composition(s).reduced_formula)
    df.drop(columns=["composition"]).to_csv(csv_out, index=False)
    print(f"  {len(df)} rows x {len(cols)} Magpie features, {df.group.nunique()} frameworks")
    return df, cols

FEATURE_LABELS = ElementProperty.from_preset("magpie").feature_labels()

if __name__ == "__main__":
    build()
