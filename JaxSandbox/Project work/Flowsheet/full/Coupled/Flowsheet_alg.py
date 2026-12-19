"""The full finite-volume flowsheet as one ConcurrentVessel whose links are
algebraic states (``state_type='alg'``), solved as a DAE by IDA.

``Flowsheet_dae.py`` (same vessels, same size grids, same kinetics) with
every link's stream a solver state of its own: the slurry links carry each
sink solid's whole size distribution, as a crystal flow per size cell. IDA
solves the link equations together with the vessels. See
``algebraic_links.py`` for how, and for what it took for IDA to get through;
``Flowsheet_mom_alg.py`` is the same on moments.

Link population states are scaled per size cell so that a cell's crystal
volume is O(1) against a ~5 vol% slurry spread over the grid
(``VOLUME_FRACTION``): scale_i = phi / (N * kv x_i**3 dx 1e-18). The top-cell
fold of the cake links (``Flowsheet.fold_top_cell``) is kept, inside the link
equation.

Run from an activated environment::

    conda activate PharmaPy
    python Flowsheet_alg.py --no-show
    python Flowsheet_alg.py --runtime 600   # a short run

Results go to ``results_alg/``.
"""

from __future__ import annotations

import argparse
import time as clock

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace

import Flowsheet_dae as base
from algebraic_links import apply_algebraic_links, report_solver

VOLUME_FRACTION = 0.05  # typical crystal volume fraction, for scaling only


def cell_scales(vol_weights):
    vol_weights = np.asarray(vol_weights, dtype=float)
    return VOLUME_FRACTION / (vol_weights.size * vol_weights)


base.RESULTS_DIR = base.HERE / "results_alg"
base.save_figures.__defaults__ = (base.RESULTS_DIR,)
apply_algebraic_links(base, "distrib", cell_scales)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-show", action="store_true",
                        help="save the figures without opening windows")
    parser.add_argument("--runtime", type=float, default=base.RUNTIME,
                        help=f"simulated time [s], default {base.RUNTIME:g}")
    parser.add_argument("--points", type=int, default=base.REPORT_POINTS,
                        help="saved time points")
    args = parser.parse_args()
    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")

    print("Flowsheet_alg: finite-volume populations, every link algebraic "
          "(IDA)")
    start = clock.time()
    flowsheet = base.run_flowsheet(args.runtime, args.points)
    base.print_report(flowsheet, clock.time() - start)
    base.save_figures(flowsheet, base.RESULTS_DIR)
    print(f"\nFigures saved to {base.RESULTS_DIR}")
    report_solver(flowsheet, base)
    if not args.no_show:
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == "__main__":
    main()
