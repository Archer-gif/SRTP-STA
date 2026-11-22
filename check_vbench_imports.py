"""Import the 16 official VBench dimensions without loading model weights."""

import importlib
import json
import sys
from pathlib import Path


def main():
    full_info = Path(sys.argv[1])
    dimensions = sorted({dimension for row in json.loads(full_info.read_text())
                         for dimension in row["dimension"]})
    failures = {}
    for dimension in dimensions:
        try:
            importlib.import_module("vbench." + dimension)
            print("OK", dimension)
        except Exception as error:
            failures[dimension] = f"{type(error).__name__}: {error}"
            print("FAIL", dimension, failures[dimension])
    print(f"imported={len(dimensions) - len(failures)}/{len(dimensions)}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
