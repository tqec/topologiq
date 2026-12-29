"""Example of how to use Topologiq to perform LS on a sequence of T(z) and T(x) gates of arbitrary depth.

This script performs LS on a sequence of rotations about Z and rotations about X using different
number of repetitions. All repetitions should fit in 2-by-2 surface code patches.

"""

import sys
from pathlib import Path

from topologiq.core.compile import CompileManager
from topologiq.core.mgraph import MetaGraphManager
from topologiq.input.zx_manager import ZXGraphManager
from topologiq.utils.log import setup_logging

#########
# PATHS #
#########
REPO_ROOT: Path = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPO_ROOT / "output/"
MEDIA_DIR = REPO_ROOT / "output/media"
ASSETS_DIR = REPO_ROOT / "assets/circuits"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
    from assets.circuits.pyzx_graphs import tz_tx

##########
# KWARGS #
##########
# Only give KWARGs that deviate from defaults (see `./src/topologiq/kwargs.py` for defaults).
kwargs = {"debug": 2, "graph_traverse_mode": "bfs-rows"}


###########
# LOGGING #
###########
setup_logging(level="INFO" if kwargs["debug"] > 1 else "WARNING")

#######
# RUN #
#######
if __name__ == "__main__":
    # Define a few sizes to vary over
    all_num_reps = [3, 6, 9, 18]
    num_patch = 2
    seed_for_t_sequence_generation = 7

    # Loop over available encoding functions
    for num_reps in all_num_reps:
        for rotate_about in ["Z", "X", "ZX"]:
            # Name graph
            graph_name = f"tx_tz_{num_reps}"

            # Update user
            print(f"\n#####################\nGRAPH NAME: {graph_name}. \n#####################\n")

            # Get PyZX graph
            pyzx_graph = tz_tx(
                draw_graph=False,
                num_reps=num_reps,
                rotate_about=rotate_about,
                seed=seed_for_t_sequence_generation,
            )

            # Create MGRAPH
            mgraph_manager = MetaGraphManager(
                num_patch_x=num_patch, num_patch_y=num_patch, num_patch_z=9
            )
            mgraph = mgraph_manager.mgraph

            # PyZX -> AugmentedZXGraph
            zx_graph_manager = ZXGraphManager()
            aug_zx = zx_graph_manager.add_graph_from_pyzx(pyzx_graph, graph_key="input")

            # Launch build manager and compile BGRAPH
            builder = CompileManager(aug_zx=aug_zx, mgraph=mgraph, graph_name=graph_name, **kwargs)
            builder.compile()

            # Visualise
            if kwargs["debug"] > 1:
                cubes, pipes = builder.bgraph._get_blocks()
                print("\nSUMMARY OF BGRAPH\n---------------------\n=> CUBES:")
                for c, attrs in cubes.items():
                    print(f"{c}:{attrs}")
                print("\n=> PIPES")
                for p, attrs in pipes.items():
                    print(f"{p}:{attrs}")
                builder.bgraph.vis()

            print(f"Succeded. Volume: {builder.bgraph.volume}. Duration: {builder.duration_build}.")
