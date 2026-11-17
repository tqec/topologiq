"""Example of how to use Topologiq to perform LS with predefined PyZX graphs.

This script goes over a range of PyZX graphs. It perform LS using minimal space
achieved thus far for the given circuit. The script uses, for the most, default config parameters
available at `src/topologiq/kwargs.py`. In other words, most circuits are resolved using the
exact-same configuration. The exception are the three circuits that are highly cyclical, which use
a cyclical BFS (reduces volume relative to flatter layer-by-layer BFS visitation orders) and resolve
ports with priority (since two of these circuits have many ports, resolving them quickly reduces the number
of pending nodes).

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
    from assets.circuits import pyzx_graphs

##########
# KWARGS #
##########
# Only give KWARGs that deviate from defaults (see `./src/topologiq/kwargs.py` for defaults).
kwargs = {"debug": 0}

###########
# LOGGING #
###########
setup_logging(level="INFO" if kwargs["debug"] > 1 else "WARNING")

#######
# RUN #
#######
if __name__ == "__main__":
    # Import all graphs available in PyZX graphs script and call LS on them
    include = [
        "xyi",
        "memory",
        "cnot_cz",
        "one_hadamard",
        "cnot",
        "cnots",
        "simple_mess",
        "split_loops",
        "hadamard_line",
        "hadamard_bend",
        "steane",
        "hadamard_mess",
        "ghz",
        "yi",
        "s",
        "msc",
        "t",
        "ht",
    ]

    # Loop over available encoding functions
    for graph_name in include:
        # Update user
        print(f"\n#####################\nGRAPH NAME: {graph_name}. \n#####################\n")

        # Get PyZX graph
        encoding_fx = getattr(pyzx_graphs, graph_name)
        pyzx_graph = encoding_fx(draw_graph=False)
        num_patch = 2
        if graph_name in ["steane", "hadamard_mess", "split_loops"]:
            num_patch = 3
            kwargs["graph_traverse_mode"] = "bfs-cycles"
            kwargs["priority_ports"] = True
        else:
            num_patch = 3 if graph_name == "ghz" else 2
            kwargs["graph_traverse_mode"] = "bfs-layers"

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
        bgraph: BlockGraph = builder.compile()

        # Visualise
        if kwargs["debug"] > 1:
            bgraph.vis()

        print(f"Succeded. Volume: {bgraph.volume}. Duration: {builder.duration_build}.")
