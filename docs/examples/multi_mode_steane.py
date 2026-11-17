"""Example of how to use Topologiq to perform LS using different LS modes.

This script performs LS on a specific circuit (a Steane encoding) using slightly different
configurations, which in turn enable a relatively broad range of outputs applicable to
different needs.

"""

import sys
from pathlib import Path

from topologiq.core.bgraph import BlockGraph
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
    from assets.circuits.pyzx_graphs import steane

##########
# KWARGS #
##########
# Only give KWARGs that deviate from defaults (see `./src/topologiq/kwargs.py` for defaults).
kwargs = {
    "debug": 2,  # Prompts visualisation on each finalised run.
    "graph_traverse_mode": "bfs-cycles",  # Cyclical BFS matching the structure of a Steane
}

###########
# LOGGING #
###########
setup_logging(level="INFO" if kwargs["debug"] > 1 else "WARNING")

#######
# RUN #
#######
if __name__ == "__main__":
    # Get PyZX graph
    graph_name = "steane"
    pyzx_graph = steane(draw_graph=False)

    # Modes
    modes = {
        "closed": {
            "num_patch": 3,  # Enforce minimal surface
            "priority_ports": True,  # Resolve ports as part of cycles
            "zx_stretch": 2,  # Follow structure of ZX graph
            "enforce_io": False,  # Resolve ports anywhere
        },
        "open": {
            "num_patch": 7,  # Pseudo-open search (bounds large enough so cubes do not end up against walls)
            "priority_ports": False,  # Resolve ports at the very end
            "zx_stretch": 0,  # Do NOT follow structure of ZX graph
            "enforce_io": False,  # Resolve ports anywhere
        },
        "enforce_io": {
            "num_patch": 4,  # Minimal surface achieved thus far for this particular mode
            "priority_ports": True,  # Resolve ports at the very end
            "zx_stretch": 2,  # Do NOT follow structure of ZX graph
            "enforce_io": True,  # Ensure ports are accessible from below (inputs) or above (outputs)
        },
    }
    # A few notes of relevance:
    #  - ZX graph structure strong influences build: minimal surfaces will unlikely work without a positive `zx_stretch`.
    #  - Topologiq is optimised for reduced volume given minimal surface: pseudo-open searches will increase runtimes.

    # Loop over num
    for config in modes.values():
        # Update user
        num_patch = config["num_patch"]
        print(
            f"\n#####################\nGRAPH NAME: {graph_name}. NUM PATCHES: {num_patch}-by-{num_patch}. \n#####################"
        )

        # Modify KWARGs as applicable to `num_patches`
        kwargs["priority_ports"] = config["priority_ports"]
        kwargs["zx_stretch"] = config["zx_stretch"]
        kwargs["enforce_io"] = config["enforce_io"]

        # Create MGRAPH
        mgraph_manager = MetaGraphManager(
            num_patch_x=num_patch, num_patch_y=num_patch, num_patch_z=9
        )
        mgraph = mgraph_manager.mgraph

        # PyZX -> AugmentedZXGraph
        zx_graph_manager = ZXGraphManager()
        aug_zx = zx_graph_manager.add_graph_from_pyzx(pyzx_graph, graph_key="input")

        # Launch build manager and compile BGRAPH
        try:
            builder = CompileManager(aug_zx=aug_zx, mgraph=mgraph, graph_name=graph_name, **kwargs)
            bgraph: BlockGraph = builder.compile()
            print(f"Succeded. Volume: {bgraph.volume}. Duration: {builder.duration_build}.")
            # Visualise
            if kwargs["debug"] > 1:
                bgraph.vis()

        except ValueError:
            print("Failed, unexpectedly")
