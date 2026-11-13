"""Example of how to use Topologiq to perform LS with predefined PyZX graphs."""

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
kwargs = {"debug": 2, "graph_traverse_mode": "bfs-cycles"}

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

    # Determine number of patches to run on each iteration
    num_patch_to_try = [3, 5, 7]

    # Loop over num
    for num_patch in num_patch_to_try:
        # Update user
        print(
            f"\n#####################\nGRAPH NAME: {graph_name}. NUM PATCHES: {num_patch}-by-{num_patch}. \n#####################"
        )

        # Modify KWARGs as applicable to `num_patches`
        if num_patch == 3:
            kwargs["priority_ports"] = True
            kwargs["zx_stretch"] = 2
        else:
            kwargs["priority_ports"] = False
            kwargs["zx_stretch"] = 0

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
