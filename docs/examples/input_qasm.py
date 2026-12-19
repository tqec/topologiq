"""Example of how to use QASM circuits in Topologiq.

This script performs LS on a circuits encoded as QASM files.

"""

import math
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


##########
# KWARGS #
##########
# Only give KWARGs that deviate from defaults (see `./src/topologiq/kwargs.py` for defaults).
kwargs = {
    "debug": 2,  # Prompts visualisation on each finalised run.
    "graph_traverse_mode": "bfs-layers",  # Row by row BFS matching the structure of input graphs
    "enforce_io": False,  # Do NOT require boundaries to be accessible in time
}

###########
# LOGGING #
###########
setup_logging(level="INFO" if kwargs["debug"] > 1 else "WARNING")

#######
# RUN #
#######
if __name__ == "__main__":
    # Circuits
    circuit_names = ["qasm_random_05_05.qasm", "qasm_random_10_10.qasm"]

    # Target number of logical patches
    num_patch = 4

    # Run selected circuits on a loop, without reduction
    for circuit_name in circuit_names:
        # Update user
        print(f"\n===> START. QASM circuit: {circuit_name}")

        # Path to file
        path_to_qasm_file = ASSETS_DIR / f"{circuit_name}"

        # QASM -> PyZX
        zx_graph_manager = ZXGraphManager()
        aug_zx = zx_graph_manager.add_graph_from_qasm(
            path_to_qasm_file=path_to_qasm_file, graph_key=circuit_name
        )

        # Call build using increasing larger MGRAPHs
        compile_success = False
        while compile_success is False:
            try:
                # MGRAPH
                mgraph_manager = MetaGraphManager(
                    num_patch_x=num_patch, num_patch_y=num_patch, num_patch_z=9
                )
                mgraph = mgraph_manager.mgraph

                # PyZX -> AugmentedZXGraph
                zx_graph_manager = ZXGraphManager()
                aug_zx = zx_graph_manager.add_graph_from_pyzx(aug_zx.zx_graph, graph_key="input")

                # Launch build manager and compile BGRAPH
                builder = CompileManager(
                    aug_zx=aug_zx, mgraph=mgraph, graph_name=aug_zx.zx_graph, **kwargs
                )
                builder.compile()

                # If we get here, compile was successful
                compile_success = True

                # Visualise
                if kwargs["debug"] > 1:
                    builder.bgraph.vis()

            except Exception as _:
                print(f"Failed for num_patch = {num_patch}. Increasing surface.")
                num_patch += 1
