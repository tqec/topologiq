"""Panel of random PyZX circuits of increasing size.

This script performs LS on a series of increasingly-large PyZX graphs. It aims to
demonstrate Topologiq's scalability. As a reminder, Topologiq optimises for volume
given minimal surface. This script acts as an example of best results achieved thus
far across a range of qubit and depth counts.

"""

import datetime
import sys
from pathlib import Path

from topologiq.core.compile import CompileManager
from topologiq.core.mgraph import MetaGraphManager
from topologiq.input.zx_manager import ZXGraphManager
from topologiq.utils.log import setup_logging
from topologiq.utils.stats import plot_counts

#########
# PATHS #
#########
REPO_ROOT: Path = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPO_ROOT / "output/"
MEDIA_DIR = REPO_ROOT / "output/media"
ASSETS_DIR = REPO_ROOT / "assets/circuits"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
    from assets.circuits.pyzx_graphs import random_graph

##########
# KWARGS #
##########
# Only give KWARGs that deviate from defaults (see `./src/topologiq/kwargs.py` for defaults).
kwargs = {"debug": 2, "graph_traverse_mode": "bfs-rows", "seed": 37}

###########
# LOGGING #
###########
setup_logging(level="INFO" if kwargs["debug"] > 1 else "WARNING")


################
# QUBIT COUNTS #
################
stats: dict[str, dict[str, str | int]] = {}

#######
# RUN #
#######
if __name__ == "__main__":
    qubits_patches_depth = {
        2: {"depth": 25, "num_patch": 2},
        3: {"depth": 25, "num_patch": 3},
        4: {"depth": 25, "num_patch": 3},
        5: {"depth": 25, "num_patch": 3},
        6: {"depth": 25, "num_patch": 4},
        7: {"depth": 25, "num_patch": 4},
        8: {"depth": 25, "num_patch": 4},
        9: {"depth": 25, "num_patch": 4},
    }

    for had_phase in [False, True]:
        for qubit_n, info in qubits_patches_depth.items():
            # Extract depth and num_patches
            depth = info["depth"]
            num_patch = info["num_patch"]

            # ID the circuit
            graph_name = (
                f"random_{kwargs['seed'] if kwargs.get('seed') else 'noseed'}_{qubit_n}_{depth}"
            )
            unique_id = datetime.datetime.now().strftime("%Y%m%d%H%M%S%f")
            stats[unique_id] = {
                "graph_name": graph_name,
                "qubits_logical": qubit_n,
                "depth": depth,
                "clifford_t": had_phase,
                "num_patch_x": num_patch,
                "num_patch_y": num_patch,
                "num_patch_total": num_patch**2,
                "qubits_physical": None,
                "runtime": None,
                "success": False,
            }

            # Retrieve circuit
            pyzx_graph = random_graph(
                qubit_n,
                depth,
                p_t=0.2,
                draw_graph=False,
                graph_type="cnot_had_phase" if had_phase else "cnot",
                **kwargs,
            )

            # Update user
            print(f"\n#####################\nGRAPH NAME: {graph_name}. \n#####################\n")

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
            try:
                # Compile
                builder.compile()

                # Estimate number of physical qubits needed
                builder.bgraph.get_stats(code_distance=7)
                stats[unique_id]["num_patch_total"] = builder.bgraph.num_patch_total
                stats[unique_id]["qubits_physical"] = builder.bgraph.num_physical_qubits
                stats[unique_id]["runtime"] = builder.duration_build
                stats[unique_id]["success"] = True

            except Exception as e:
                print(
                    f"\nBUILD FAILED: {graph_name}: {e}. \n\nRecording failure to stats and moving on to next circuit.\n"
                )

    # Plot stats
    plot_counts(stats)
