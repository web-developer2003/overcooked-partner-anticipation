"""Convert the Overcooked-AI human-data pickles to Parquet using a whitelisted unpickler.

Only the pandas/numpy classes needed to rebuild a DataFrame are allowed; any other
global in the pickle raises, so a tampered file cannot execute code.
"""
import sys
from pathlib import Path

import pandas.compat.pickle_compat as pc

ALLOWED = {
    ("builtins", "slice"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("pandas.core.frame", "DataFrame"),
    ("pandas.core.indexes.base", "_new_Index"),
    ("pandas.core.indexes.base", "Index"),
    ("pandas.core.indexes.numeric", "Int64Index"),
    ("pandas.core.internals.managers", "BlockManager"),
}


class SafeUnpickler(pc.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise RuntimeError(f"blocked global in pickle: {module}.{name}")
        return super().find_class(module, name)


def load(path):
    with open(path, "rb") as f:
        return SafeUnpickler(f).load()


if __name__ == "__main__":
    src_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ["2020_hh_trials_train", "2020_hh_trials_test", "2019_hh_trials_train", "2019_hh_trials_test"]:
        df = load(src_dir / f"{name}.pickle")
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].astype(str)
        df.to_parquet(out_dir / f"{name}.parquet")
        print(name, df.shape)
