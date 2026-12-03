"""Run the configured local MMLU Route-only test with no CLI parameters.

From the repository root: python scripts/run_route_only.py
Settings: config/compcrc/route_only_local.json
"""

import argparse
from pathlib import Path
import sys

# Direct script execution needs no shell environment/PYTHONPATH setup.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from compcrc.runtime.route_only_local import run


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
