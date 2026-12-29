"""`BlockGraph` creation and management.

This file contains classes and methods that extract a `BlockGraph` from
a `MetaGraph`. The resulting BGRAPH can be an intermediate step in a build
process, or the final output of a lattice surgery. The class also has
additional methods that enable post-processing of the BGRAPH.

Usage:
    Call the main `MetaGraph` class programmatically from a separate script.

"""

import logging
from pathlib import Path
from typing import Any

import networkx as nx

from topologiq.core.mgraph import MetaGraph
from topologiq.core.symbolic import pipe_kind_inference
from topologiq.utils.time import datetime_manager
from topologiq.vis.draw import BlockGraphVisualiser, VisualiserState

#########
# PATHS #
#########
REPO_ROOT: Path = Path(__file__).resolve().parents[3]
OUTPUT_DIR = REPO_ROOT / "output/"
MEDIA_DIR = REPO_ROOT / "output/media"


##########
# LOGGER #
##########
logger = logging.getLogger(__name__)


#######################
# OUTER GRAPH MANAGER #
#######################
class BlockGraph:
    """Extract and enable usage of a `BlockGraph`."""

    def __init__(
        self,
        mgraph: MetaGraph,
        build_data: dict[str, Any],
        graph_name: str = "computation",
        verbose: bool = True,
        **kwargs,
    ):
        """Initialise a BGRAPH from an MGRAPH."""

        # Start timer
        self.t_1, self.duration = datetime_manager()
        if verbose is True:
            logger.info("FORMALISING BGRAPH.")

        # Direct assignations
        self.name = graph_name
        self.mgraph = mgraph
        self.build_data = build_data
        self.verbose = verbose
        self._kwargs = kwargs

        # Stat trackers
        self.num_patch_x, self.num_patch_y = (None, None)
        self.num_merges, self.num_physical_qubits = (None, None)

        # Clean input/base ZX graph
        self.extract_input_zx_graph()

        # Extract BGRAPH from MGRAPH
        self.extract_bgraph()

        # End timer
        _, self.duration = datetime_manager(t_1=self.t_1)
        if self.verbose is True:
            logger.info("└─ %ss.\n", self.duration)

    def extract_input_zx_graph(self):
        """Create a clean input ZX graph from the received base_graph."""

        self.input_zx_graph: nx.Graph = self.build_data["base_graph"].copy()
        rm_edges = [(u, v) for u, v, faux in self.input_zx_graph.edges(data="faux") if faux is True]
        self.input_zx_graph.remove_edges_from(rm_edges)

    def extract_bgraph(self):
        """Extract the BGRAPH from the MGRAPH."""

        # Extract MGRAPH subgraph with completed spiders/blocks and corresponding edges
        frozen_bgraph = self.mgraph.g.subgraph(self.mgraph.taken_ids)
        self.bgraph = nx.Graph(frozen_bgraph)

        # Remove superflous edges
        rm_edges = [
            (u, v)
            for u, v, attrs in self.bgraph.edges(data=True)
            if attrs["taken"] is False or attrs["faux"] is True
        ]
        for u, v in rm_edges:
            self.bgraph.remove_edge(u, v)

        # Infer pipe kinds
        for u, v in self.bgraph.edges:
            if self.bgraph[u][v]["kind"] is None:
                head_coords, tail_coords, pipe_kind = pipe_kind_inference(self.bgraph, u, v)
                self.bgraph[u][v]["head_coords"] = head_coords
                self.bgraph[u][v]["tail_coords"] = tail_coords
                self.bgraph[u][v]["kind"] = pipe_kind

        # Calculate stats
        self._get_volume()

    def get_stats(self, code_distance: int = 7):
        """Calculate key statistics about the BGRAPH."""
        if self.verbose is True:
            logger.info("├── Calculating BGRAPH stats.")

        # Volume
        self.verbose = False
        self._get_volume()
        self.verbose = True

        # Surface
        self._get_num_patches()

        # Qubit counts
        self._get_num_physical_qubits(code_distance=code_distance)

        if self.verbose is True:
            logger.info("│   └── Volume: %s.", self.volume)
            logger.info("│   └── Num patches: %s-by-%s.", self.num_patch_x, self.num_patch_y)
            logger.info("│   └── Num physical qubits: %s.", self.num_physical_qubits)

    def vis(self, embedded=False, is_final_vis=True):
        """Visualise the MGRAPH and BGRAPH."""

        # Define overlay strategy
        overlay_layout_mode = (
            "nx-fruchterman_reingold"
            if self._kwargs["graph_traverse_mode"] == "bfs-cycles"
            else "zx"
        )

        # Build the state to use in visualiser
        vis_state = VisualiserState(
            self.bgraph,
            self.mgraph.bounds,
            self.mgraph.infinity_coords,
            self.input_zx_graph,
            self.build_data["to_zx_ids"],
            self.build_data["complete_edges"],
            self.build_data["qubits"],
            self.build_data["rows"],
            self.build_data["phases"],
            self.build_data["curr_edge_ids"],
            self.build_data["is_cross"],
            self.build_data["msc_blocks"],
            is_final_vis=self.build_data["is_final_vis"],
            iter_fail=self.build_data["iter_fail"],
            overlay_layout_mode=overlay_layout_mode,
            pop_visualisation=self._kwargs["debug"] > 1 or is_final_vis,
            animate=self._kwargs["animate"],
        )

        # Visualise
        visualiser = BlockGraphVisualiser(vis_state)
        visualiser.build_layout()

        # Pop visualisation open if not running in embedded mode (UX)
        if not embedded:
            visualiser.show()

        # Return visualiser anyway
        return visualiser

    def _get_volume(self):
        """Calculate BGRAPH volume."""
        if self.verbose is True:
            logger.info("├── Calculating BGRAPH volume.")
        self.volume = len([i for i, b in self.bgraph.nodes(data="zx_block") if b.zx_type != "O"])
        if self.verbose is True:
            logger.info("│   └── Volume: %s.", self.volume)

    def _get_num_patches(self):
        """Get the number of surface code patches across X and Y."""
        self.num_patch_x, self.num_patch_y = (self.mgraph.bounds.x + 1, self.mgraph.bounds.y + 1)
        self.num_patch_total = self.num_patch_x * self.num_patch_y

    def _get_num_merges(self):
        """Get the number of internal merges needed to connect all surface code patches."""
        self.num_merges = 2 * self.num_patch_total - self.num_patch_x - self.num_patch_y

    def _get_num_physical_qubits(self, code_distance: int = 7) -> int:
        """Calculate the number of qubits a computation takes."""

        if self.num_patch_total is None:
            self._get_num_patches()

        if self.num_merges is None:
            self._get_num_merges()

        self.num_physical_qubits = self.num_patch_total * (
            2 * code_distance**2 - 1
        ) + self.num_merges * (2 * code_distance + 1)

        # def get_num_physical_qubits(bgraph: BlockGraph, code_distance: int = 11) -> int:
        # """Calculate the number of qubits a computation takes."""

    def _get_cubes(self) -> dict[int, dict[str, tuple[int, int, int] | str]]:
        """Get a dictionary with the IDs, positions, and kinds of all cubes in BGRAPH."""
        cubes = {}
        for i, attrs in self.bgraph.nodes(data=True):
            cubes[i] = {"coords": attrs["coords"], "kind": attrs["zx_block"].kind}
        return cubes

    def _get_pipes(self) -> dict[int, dict[str, tuple[int, int, int] | str]]:
        """Get a dictionary with source and target info, as well as pipe kind, for all pipes BGRAPH."""
        pipes = {}
        for u, v, attrs in self.bgraph.edges(data=True):
            pipes[(u, v)] = {
                "head_coords": attrs["head_coords"],
                "tail_coords": attrs["tail_coords"],
                "kind": attrs["kind"],
            }
        return pipes

    def _get_blocks(
        self,
    ) -> tuple[
        dict[int, dict[str, tuple[int, int, int] | str]],
        dict[int, dict[str, tuple[int, int, int] | str]],
    ]:
        """Get dictionaries summarising the information of all cubes and pipes in BGRAPH."""
        cubes = self._get_cubes()
        pipes = self._get_pipes()
        return cubes, pipes
