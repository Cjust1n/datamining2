"""Execute the notebook in a fresh kernel with nbclient.

Usage
  python run_notebook.py --smoke   # small deterministic subset of the real ALFA data
  python run_notebook.py           # full dataset; executed notebook is saved in place
"""
import argparse
import os
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
NB = HERE / "ALFA_Expected_Value_Abort_Decision.ipynb"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--timeout", type=int, default=1800, help="per-cell timeout in seconds")
    args = ap.parse_args()
    os.environ["ALFA_SMOKE"] = "1" if args.smoke else "0"
    nb = nbformat.read(NB, as_version=4)
    client = NotebookClient(nb, timeout=args.timeout, kernel_name="python3",
                            resources={"metadata": {"path": str(HERE)}})
    t0 = time.time()
    try:
        client.execute()
    finally:
        out = (HERE / "artifacts_smoke" / "ALFA_Expected_Value_Abort_Decision.smoke.ipynb"
               if args.smoke else NB)
        out.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(nb, out)
        print(f"executed notebook written to {out} ({time.time() - t0:.0f} s)")
    n_err = sum(1 for c in nb.cells if c.cell_type == "code"
                for o in c.get("outputs", []) if o.get("output_type") == "error")
    print("cells with errors:", n_err)
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
