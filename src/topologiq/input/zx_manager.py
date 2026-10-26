"""PyZX graph and PyZX graph manager classes.

This module provides a unified interface for ingesting PyZX circuits from
QASM as well as managing and producing PyZX graphs from them.

"""

from __future__ import annotations

import logging
from fractions import Fraction
from pathlib import Path

import pyzx as zx
from pyzx.circuit import Circuit
from pyzx.pauliweb import compute_pauli_webs

from topologiq.utils.time import datetime_manager
from topologiq.utils.zx import ZXEdgeTypes, ZXTypes

##########
# LOGGER #
##########
logger = logging.getLogger(__name__)


######################
# PyZX GRAPH MANAGER #
######################
class ZXGraphManager:
    """Registry class to keep AugmentedZXGraph(s) organised."""

    def __init__(self, primary_key: str = "primary"):
        """Initialise class with incoming or default primary key and empty collection."""
        self._collection: dict[str, AugmentedZXGraph] = {}
        self.primary_key = primary_key

    def get_graph(
        self,
        use_primary: bool = False,
        graph_key: str = "",
    ) -> AugmentedZXGraph:
        """Retrieve an AugmentedZXGraph from the collection.

        Args:
            use_primary: Flag to set key to primary key.
            graph_key: Open key string to save intermediate/modified ZX graphs.

        """
        key = self.primary_key if use_primary else graph_key
        if not key or key not in self._collection:
            raise ValueError(f"ERROR. Key {key} not in AugmentedZXGraph collection.")
        return self._collection[key]

    def add_graph(
        self,
        aug_zx_graph: AugmentedZXGraph,
        graph_key: str,
    ):
        """Add an AugmentedZXGraph to the collection.

        Args:
            aug_zx_graph: The AugmentedZXGraph to preserve.
            use_primary: Flag to set key to primary key.
            graph_key: String to use as collection key.

        """
        if not graph_key:
            raise ValueError("ERROR. A key is needed to add an AugmentedZXGraph to collection.")
        self._collection[graph_key] = aug_zx_graph

    def add_graph_from_pyzx(
        self,
        zx_graph: zx.Graph,
        use_primary: bool = False,
        graph_key: str = "",
    ) -> AugmentedZXGraph:
        """Add an AugmentedZXGraph to the collection starting with a standard PyZX graph.

        Args:
            zx_graph: The PyZX graph.
            use_primary: Flag to set key to primary key.
            graph_key: Open key string to save intermediate/modified ZX graphs.

        """
        key = self.primary_key if use_primary else graph_key
        self.add_graph(AugmentedZXGraph(zx_graph), graph_key=key)
        return self._collection[key]

    def add_graph_from_qasm(
        self,
        qasm_str: str | None = None,
        path_to_qasm_file: Path | None = None,
        use_primary: bool = False,
        graph_key: str = "",
    ) -> AugmentedZXGraph:
        """Add an AugmentedZXGraph to the collection from a QASM string or file.

        Args:
            qasm_str: A quantum circuit encoded as a QASM string.
            path_to_qasm_file: A path to a QASM file.
            use_primary: Flag to set key to primary key.
            graph_key: Open key string to save intermediate/modified ZX graphs.

        """
        key = self.primary_key if use_primary else graph_key
        aug_zx_graph = AugmentedZXGraph.from_qasm(
            qasm_str=qasm_str, path_to_qasm_file=path_to_qasm_file
        )
        self.add_graph(aug_zx_graph, graph_key=key)
        return self._collection[key]

    def set_primary(self, graph_key: str):
        """Switch the key designating the primary AugmentedZXGraph."""
        if graph_key not in self._collection:
            raise ValueError(f"ERROR. Key {graph_key} not found in AugmentedZXGraph collection.")
        self.primary_key = graph_key


########################
# AUGMENTED PyZX GRAPH #
########################
class AugmentedZXGraph:
    """Topologiq's dual-graph PyZX Graph implementation."""

    def __init__(self, zx_graph: zx.Graph):
        """Initialise class with incoming ZX graph or empty one.

        Args:
            zx_graph: The PyZX graph to use as basis for initialisation.

        """
        # Start timer
        self.t_1, self.duration = datetime_manager()

        # Update user
        logger.info("INGESTING PyZX GRAPH.")

        # Store the primary graph
        self.zx_graph = zx_graph if zx_graph else zx.Graph()
        logger.info("├── Primary: %s.", self.zx_graph)

        # Store a reduced version of the graph
        self.zx_graph_reduced = self.zx_graph.copy()
        zx.full_reduce(self.zx_graph_reduced)
        logger.info("├── Reduced: %s.", self.zx_graph)

        # Get Pauli webs and order for full and reduced graphs
        self.get_pauli_webs()

        # Extract key metrics of primary graph into class attributes
        self.init_trackers()

        # End timer
        _, self.duration = datetime_manager(t_1=self.t_1)

        # Update user
        logger.info("└─ %ss.\n", self.duration)

    @classmethod
    def from_qasm(
        cls,
        qasm_str: str | None = None,
        path_to_qasm_file: Path | None = None,
    ) -> AugmentedZXGraph:
        """Create ZX graph from a QASM string or QASM file.

        Args:
            qasm_str: A quantum circuit encoded as a QASM string.
            path_to_qasm_file: A path to a QASM file.

        """

        # Health checks
        if not qasm_str and not path_to_qasm_file:
            raise ValueError("ERROR. A QASM string or path to a QASM file is needed.")

        # Load QASM from file, else from QASM string
        if path_to_qasm_file:
            zx_circuit = Circuit.load(str(path_to_qasm_file))
        else:
            zx_circuit = Circuit.from_qasm(qasm_str)

        # Convert to graph
        zx_graph = zx_circuit.to_graph()

        # Remove spiders not needed for LS
        zx_graph = cls._rm_superfluous(zx_graph)

        for ph in zx_graph.phases().values():
            if ph == Fraction(1, 4):
                zx.simplify.gadgetize(zx_graph, graphlike=False)
                zx.id_simp(zx_graph)
                break

        return cls(zx_graph)

    def get_pauli_webs(self):
        """Calculate and store Pauli webs as attributes."""
        logger.info("├── Calculating Pauli webs using PyZX.")
        try:
            self.order, self.zwebs, self.xwebs = compute_pauli_webs(self.zx_graph)
            logger.info("│   └── Z-webs (length): %s.", len(self.zwebs))
            logger.info("│   └── X-webs (length): %s.", len(self.xwebs))
        except Exception as _:
            logger.warning("│   └── Pauli webs unavailable for %s", self.zx_graph)

    def init_trackers(self):
        """Initialise trackers for key metrics of the primary graph."""

        # Sets (containing only IDs)
        self.ids: set[int] = self.zx_graph.vertex_set()
        self.inputs: set[int] = self.zx_graph.inputs()
        self.outputs: set[int] = self.zx_graph.outputs()

        # Spider (node) dictionaries (containing entries with `ID: characteristic`)
        self.qubits: dict[int, int] = self.zx_graph.qubits()
        self.rows: dict[int, int] = self.zx_graph.rows()
        self.phases: dict[int, int | Fraction] = self.zx_graph.phases()

        self.degrees: dict[int, int] = {}
        self.types: dict[int, str] = {}
        for v in self.ids:
            self.degrees[v] = len(self.zx_graph.neighbors(v))
            self.types[v] = (
                "O" if self.zx_graph.type(v) == 0 else ZXTypes(self.zx_graph.type(v)).name
            )

        # Edge dictionaries (containing entries with `(u,v): characteristic`)
        self.e_types: dict[tuple[int, int], str] = {
            edge_id: ZXEdgeTypes(self.zx_graph.edge_type(edge_id)).name
            for edge_id in self.zx_graph.edges()
        }

    def check_equality(self, zx_graph: zx.Graph) -> bool:
        """Check equivalence against an externally-given PyZX graph."""

        logger.info("I/O VERIFICATION.")

        # Use reduced version of AugZXGraph
        zx_graph_in = self.zx_graph_reduced.copy()

        try:
            zx_graph_out = zx_graph.copy()
            zx.full_reduce(self.zx_graph_reduced)
        except Exception as _:
            logger.warning("├── Equality verification ERROR: graph reduction failed.")

        if zx_graph_out:
            try:
                # Add dummy inputs and outputs if not present
                for g in [zx_graph_in, zx_graph_out]:
                    if not zx_graph.inputs():
                        dummy = g.add_vertex(ty=0)
                        dummy_z = g.add_vertex(ty=1)
                        g.add_edge((dummy, dummy_z))
                        g.set_inputs(tuple([dummy]))
                    if not g.outputs():
                        dummy = g.add_vertex(ty=0)
                        dummy_z = g.add_vertex(ty=1)
                        g.add_edge((dummy, dummy_z))
                        g.set_outputs(tuple([dummy]))

                # Convert to tensor
                g1 = zx_graph_in.to_tensor(preserve_scalar=False)
                g2 = zx_graph_out.to_tensor(preserve_scalar=False)

                # Return tensor comparison
                return zx.compare_tensors(g1, g2)

            except Exception as e:
                logger.warning("├── Equality verification ERROR: compare tensors failed: %s", e)

        logger.info("├── Verification inconclusive. Method returns `False` by default.")
        return False

    @staticmethod
    def _rm_superfluous(zx_graph: zx.Graph) -> zx.Graph:
        """Remove spiders not needed for lattice surgery.

        Args:
            zx_graph: A PyZX graph with superflous spiders
                - examples of such spiders:
                  └──lonely initialisation resets (from loading QASM files with init resets)
                  └──measurement ancillas

        Returns:
            zx_graph: The updated ZX graph.

        """
        lonely_spider_ids = []
        inputs = zx_graph.inputs()
        for in_id in inputs:
            neigh_ids = list(zx_graph.neighbors(in_id))
            if len(neigh_ids) == 1:
                neigh_neigh_ids = list(zx_graph.neighbors(neigh_ids[0]))
                if len(neigh_neigh_ids) == 1:
                    # Remove measurement ancillas and disconnected spider pairs
                    if neigh_neigh_ids[0] == in_id:
                        lonely_spider_ids.extend([in_id, neigh_ids[0]])
        zx_graph.remove_vertices(lonely_spider_ids)
        zx.drop_orphan_reset_discards(zx_graph)
        return zx_graph
