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
        vis_data: dict[str, Any],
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
        self.vis_data = vis_data
        self.verbose = verbose
        self._kwargs = kwargs

        # Extract BGRAPH from MGRAPH
        self.extract_bgraph()

        # End timer
        _, self.duration = datetime_manager(t_1=self.t_1)
        if self.verbose is True:
            logger.info("└─ %ss.\n", self.duration)

    def extract_bgraph(self):
        """Extract the BGRAPH from the MGRAPH."""

        # Extract MGRAPH subgraph with completed spiders/blocks and corresponding edges
        frozen_bgraph = self.mgraph.graph.subgraph(self.mgraph.taken_ids)
        unfrozen_bgraph = nx.Graph(frozen_bgraph)

        # Remove superflous edges
        rm_edges = [(u, v) for u, v, taken in unfrozen_bgraph.edges(data="taken") if not taken]
        for u, v in rm_edges:
            unfrozen_bgraph.remove_edge(u, v)

        # Convert into a BGRAPH using the original ZX ids
        taken_edges = [
            (u, v) for u, v, taken in self.mgraph.graph.edges(data="taken") if taken is True
        ]
        self.bgraph = self.mgraph.graph.edge_subgraph(taken_edges)

        # Infer pipe kinds
        for u, v in self.bgraph.edges:
            if self.bgraph[u][v]["kind"] is None:
                head_coords, tail_coords, pipe_kind = pipe_kind_inference(self.bgraph, u, v)
                self.bgraph[u][v]["head_coords"] = head_coords
                self.bgraph[u][v]["tail_coords"] = tail_coords
                self.bgraph[u][v]["kind"] = pipe_kind

        # Calculate stats
        self.stats()

    def stats(self):
        """Calculate key statistics about the BGRAPH."""
        if self.verbose is True:
            logger.info("├── Calculating BGRAPH stats.")
        self.volume = len([i for i, b in self.bgraph.nodes(data="zx_block") if b.zx_type != "O"])
        if self.verbose is True:
            logger.info("│   └── Volume: %s.", self.volume)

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
            self.vis_data["base_graph"],
            self.vis_data["mgraph_to_zx_ids"],
            self.vis_data["completed_edges"],
            self.vis_data["qubits"],
            self.vis_data["rows"],
            self.vis_data["phases"],
            self.vis_data["curr_edge_ids"],
            self.vis_data["is_cross_edge"],
            self.vis_data["msc_blocks"],
            is_final_vis=self.vis_data["is_final_vis"],
            iter_fail=self.vis_data["iter_fail"],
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
