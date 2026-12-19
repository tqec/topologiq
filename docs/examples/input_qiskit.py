"""Example of how to use QASM circuits in Topologiq.

This script performs LS on a circuits encoded as QASM files.

"""

from pathlib import Path

import pyzx as zx
from qiskit.circuit import QuantumCircuit

from topologiq.core.compile import CompileManager
from topologiq.core.mgraph import MetaGraphManager
from topologiq.input.circuit_manager import CircuitManager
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
    "enforce_io": False, # Do not require outputs to be accessible in time
}

###########
# LOGGING #
###########
setup_logging(level="INFO" if kwargs["debug"] > 1 else "WARNING")


############
# ENCODING #
############
def ghz_encoding(n_qubits: int, circuit_name: str, draw_circuit: bool = False) -> str:
    """Create a GHZ circuit with n-qubits.

    Args:
        n_qubits: The number of qubits for the GHZ.
        circuit_name: The name of the circuit.
        draw_circuit: Whether to pop-up PyZX graph visualisation or not.

    """
    # Foundational circuit
    qc: QuantumCircuit = QuantumCircuit(n_qubits, name=circuit_name)

    # GHZ encoding
    qc.reset(0)
    qc.h(0)
    for i in range(n_qubits - 1):
        qc.reset(i + 1)
        qc.cx(i, i + 1)

    if draw_circuit:
        print(f"\n======> QISKIT circuit: {circuit_name.upper()}.\n", qc)

    return qc


#######
# RUN #
#######
if __name__ == "__main__":
    # Create circuit or import it from somewhere
    n_qubits = 16
    circuit_name = f"ghz_{n_qubits}"
    num_patch = 3

    # Get base circuit encoding
    ghz_circuit = ghz_encoding(n_qubits, circuit_name)

    # qBraid -> QASM
    qbraid_circuit_manager = CircuitManager()
    qasm_str = qbraid_circuit_manager.add_qiskit_circuit(ghz_circuit, key=circuit_name)

    # QASM -> Augmented ZX Graph
    zx_graph_manager = ZXGraphManager()
    aug_zx_canonical = zx_graph_manager.add_graph_from_qasm(
        qasm_str=qasm_str, graph_key=f"{circuit_name}_canonical"
    )
    aug_zx_reduced = zx_graph_manager.add_graph_from_pyzx(
        aug_zx_canonical.zx_graph_reduced.copy(), graph_key=f"{circuit_name}_reduced"
    )

    # Loop over canonical and reduced copy
    for use_reduced in [False, True]:
        # Graph name
        graph_name = f"GHZ_{n_qubits}_{'canonical' if use_reduced else 'reduced'}"
        print(f"\n################\n# {graph_name} #\n################")

        # Create MGRAPH
        mgraph_manager = MetaGraphManager(
            num_patch_x=num_patch, num_patch_y=num_patch, num_patch_z=9
        )
        mgraph = mgraph_manager.mgraph

        # Launch build manager and compile BGRAPH
        zx.draw(aug_zx_reduced.zx_graph if use_reduced is True else aug_zx_canonical.zx_graph, labels=True)
        builder = CompileManager(
            aug_zx=aug_zx_reduced if use_reduced is True else aug_zx_canonical,
            mgraph=mgraph,
            graph_name=graph_name,
            **kwargs,
        )
        builder.compile()

        # Visualise
        if kwargs["debug"] > 1:
            builder.bgraph.vis()
