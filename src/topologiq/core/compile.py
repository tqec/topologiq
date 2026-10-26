"""Primary build management (ZX Graph + MGRAPH -> BGRAPH).

This file contains classes and methods that altogether manage the process
of building a `BlockGraph` from an `AugmentedZXGraph`

Usage:
    Call the main `CompileManager` class programmatically from a separate script.

"""

import logging
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import chain
from pathlib import Path

import networkx as nx
import numpy as np

from topologiq.core.bgraph import BlockGraph
from topologiq.core.blocks import ZXBlockRegistry
from topologiq.core.dijkstra import multi_source_dijkstra, multi_source_dijkstra_path
from topologiq.core.first_cube import pick_first_id, pick_first_kind
from topologiq.core.kwargs import check_assemble_kwargs
from topologiq.core.mgraph import MetaGraph
from topologiq.core.queue import queue_precalc
from topologiq.core.transform import (
    handle_s_spider,
    handle_t_spider,
    max_four_edges_random,
    max_four_edges_single_spider_graph,
)
from topologiq.input.zx_manager import AugmentedZXGraph
from topologiq.utils.classes import StandardCoord
from topologiq.utils.euclidean import get_euclidean
from topologiq.utils.file import rm_temp_files
from topologiq.utils.time import datetime_manager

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
class CompileManager:
    """Manage the process building a `BlockGraph` from an `AugmentedZXGraph`."""

    def __init__(
        self,
        aug_zx: AugmentedZXGraph,
        mgraph: MetaGraph,
        graph_name: str = "computation",
        **kwargs,
    ):
        """Initialise with empty blockgraph."""

        # Start timer
        self.t_1_init, self.duration_init = datetime_manager()
        logger.info("INITIALISING BUILD MANAGER.")

        # Delete any temporary files that may have survived previous builds
        rm_temp_files(MEDIA_DIR / "temp")

        # Direct assignations
        self.graph_name: str = graph_name
        self.aug_zx: AugmentedZXGraph = aug_zx
        self.mgraph: MetaGraph = mgraph

        # Pad or compile KWARGs
        self._kwargs = check_assemble_kwargs(**kwargs)

        # Create NX graph version of input ZX graph
        self.init_base_graph()

        # End timer
        _, self.duration_init = datetime_manager(t_1=self.t_1_init)
        logger.info("└─ %ss.\n", self.duration_init)

    def init_base_graph(self):
        """Convert primary input ZX graph into an NX graph to use as base truth."""
        # Init ZX block registry and empty NX graph
        self.block_registry = ZXBlockRegistry()
        self.base_graph: nx.Graph = nx.Graph()

        # Add cubes & edges
        for k, v in self.aug_zx.types.items():
            self.base_graph.add_node(k, zx_block=self.block_registry.get_create(zx_type=v))

        # Add edges
        for (u, v), zx_e_type in self.aug_zx.e_types.items():
            self.base_graph.add_edge(u, v, e_type=zx_e_type)

        # Pre-processing subroutines
        self._prep_trackers()  # Explicit tracker definition for redability
        self._prep_max_legs_per_spider()  # Enforce max. allowed degrees
        self._prep_s_t_gates()  # S- and T-gate spiders LS patterns
        self._prep_first()  # Prefill first ID, kind, and coords
        self._prep_queue()  # Prefill tree search queue

    def compile(self):
        """Build the `BlockGraph` from the input circuit."""
        # Start timer
        self.t_1_build, self.duration_build = datetime_manager()
        logger.info("COMPILING")

        # Place first ID/kind
        self.place_first_cube()

        # Traverse queue
        self.traverse_queue()

        # End timer
        _, self.duration_build = datetime_manager(t_1=self.t_1_build)
        logger.info("└─ %ss.\n", self.duration_build)

        # Create BGRAPH
        bgraph = self.create_bgraph()

        return bgraph

    def place_first_cube(self):
        """Define and place the very first cube of the blockgraph."""

        # Start timer
        self.t_1_iter, _ = datetime_manager()
        logger.info("├── Placing first block.")

        # Primary values
        self.is_cross_edge, self.is_hadamard = (False, False)

        # Inject boundary block if first kind is boundary
        if self.first_kind in ["OOO", "YYO", "TTO"]:
            winner_mgraph_id = min(self.mgraph.nodes_by_coords[self.first_coords])
            alt_block = self.mgraph.block_registry.get_create(kind=self.first_kind)
            self.mgraph.graph.nodes[winner_mgraph_id]["zx_block"] = alt_block
        else:
            # ID applicable MGRAPH blocks
            candidate_mgraph_ids = [
                i
                for i in self.mgraph.nodes_by_coords[self.first_coords]
                if self.mgraph.graph.nodes[i]["zx_block"].kind == self.first_kind
            ]

            favour_id = None
            for i in candidate_mgraph_ids:
                zx_block = self.mgraph.graph.nodes[i]["zx_block"]
                favour_kind = zx_block.get_fulfillment_kinds[0]
                if favour_kind == zx_block.kind:
                    favour_id = i
                    break
            winner_mgraph_id = favour_id

        # Remove non-applicable MGRAPH blocks
        self.mgraph.remove_by_coords(self.first_coords, skip_ids=set([winner_mgraph_id]))
        if self.first_kind == "TTO":
            x, y, z = self.first_coords
            for i in range(1, 3):
                if (x, y, z - i) in self.mgraph.nodes_by_coords:
                    self.mgraph.remove_by_coords((x, y, z - i))

        # Create infinity path emanating from first cube
        self._get_infinity_subgraph()
        self.v_infinity_p = self.get_infinity_path(
            mgraph_u_ids=[winner_mgraph_id],
            top_infinity=False if self.first_id in self.inputs else True,
        )
        if self.v_infinity_p == []:
            raise ValueError("No infinity path for first block.")

        # Update MGRAPH info
        self.update_mgraph_node(
            winner_mgraph_id, taken=True, zx_id=self.first_id, infinity_ids=self.v_infinity_p
        )

        # Update base ZX graph
        self.update_base_graph(self.first_id, u_mgraph_ids=[winner_mgraph_id])

        # End timer
        _, self.duration_iter = datetime_manager(t_1=self.t_1_iter)
        logger.info(
            "│   └── ID: %s (MGRAPH:%s). Duration: %ss.",
            self.mgraph.graph.nodes[winner_mgraph_id]["zx_id"],
            winner_mgraph_id,
            self.duration_iter,
        )

    def traverse_queue(self):
        """Exhaust the pre-built queue placing nodes iteratively."""
        # Update user
        logger.info("├── Traversing queue.")

        # Loop over queue
        for self.u, self.v in self.queue:
            # Start timer
            self.t_1_iter, self.duration_iter = datetime_manager()
            logger.info(
                "│   ├── Connecting: %s (%s) -> %s (%s). Edge-type: (%s)",
                self.u,
                self.base_graph.nodes[self.u]["zx_block"].zx_type,
                self.v,
                self.base_graph.nodes[self.v]["zx_block"].zx_type,
                "HADAMARD"
                if self.base_graph.edges[self.u, self.v]["e_type"] == "HADAMARD"
                else "SIMPLE",
            )

            # Check and expand MGRAPH if needed
            if self.max_z > self.mgraph.max_z - 5:
                self.mgraph.expand_mgraph()

            # Update key characteristics for current iteration
            self.update_iter_meta()

            # Reduce size of search graph & avoid taken IDs
            self._get_primary_subgraph()
            self._get_infinity_subgraph()

            if self.is_cross_edge is True:
                source_needs_twins = self._check_need_source_twins()
                if source_needs_twins is True:
                    self._create_twin_for_source()

            # Find a winner path
            while self.winner_path is None:
                # Get valid paths at distance
                if self.is_cross_edge:
                    self.get_candidates_cross()
                else:
                    self.get_candidates_standard()

                # Pick a winner and break out of loop if successful
                if self.pick_winner():
                    # Add winner path to MGRAPH
                    self.add_winner_to_mgraph()

                    # Purge infinity paths before moving on to next edge
                    self._purge_infinity_coords()

                    # Replace infinity paths that may now be under taken due to previous iteration
                    self._check_replace_infinities()

                    # Update infinity
                    self.mgraph.define_infinity()

                    # End iteration
                    break

                # Increase distance if no path is found or fail if max distance is reached
                self.increase_d_or_fail_loop()

            # Update timer
            _, self.duration_iter = datetime_manager(t_1=self.t_1_iter)

            # Log & visualise
            vol = len(self.winner_path.path) - (2 if self.is_cross_edge else 1)
            logger.info("│   │   └── Vol: %s. Duration: %s.", vol, self.duration_iter)
            if self._kwargs["debug"] > 2:
                bgraph = self.create_bgraph(is_final_vis=False, verbose=False)
                bgraph.vis()

        # Nullify any partial BGRAPH created during build
        self.iter_bgraph = None

    def get_candidates_standard(self):
        """Identify the valid paths for a single iteration of a standard edge."""
        # Reset valid paths to clear room for iteration
        self.valid_paths, self.forbidden_paths = ({}, [])
        self.forbidden_coords = self.mgraph.get_flat_infinity_coords(
            skip_ids=tuple(self.mgraph_u_ids)
        )

        if self.u_zx_type in ["Y", "T"]:
            bad_first_moves = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, -1)]
            u_coords = [self.mgraph.graph.nodes[i]["coords"] for i in self.mgraph_u_ids]
            for coords in u_coords:
                x, y, z = coords
                self.forbidden_coords.update(
                    [(x + m_x, y + m_y, z + m_z) for m_x, m_y, m_z in bad_first_moves]
                )
                if self.u_zx_type == "T":
                    self.forbidden_coords.update([(x, y, z - i) for i in range(1, 3)])

        # Get all paths
        paths = multi_source_dijkstra_path(
            self.subgraph,
            sources=self.mgraph_u_ids,
            target_ids=self.valid_target_ids,
            target_zx_type=self.v_zx_type,
            cutoff=self.d,
            node_coords=nx.get_node_attributes(self.subgraph, "coords"),
            forbidden_coords=self.forbidden_coords,
            hdm=self.is_hadamard,
        )

        self.valid_paths = {k: v for k, v in paths.items() if v[-1] in self.valid_target_ids}
        if self.v_zx_type in ["Y", "T", "XZ"]:
            temp_paths = {}
            for k, p in self.valid_paths.items():
                x, y, z = self.mgraph.graph.nodes[p[-1]]["coords"]
                neigh_z = self.mgraph.graph.nodes[p[-2]]["coords"][2]
                if self.v_zx_type == "T" and neigh_z > z:
                    if self.mgraph.check_coords_taken((x, y, z - 1)) is False:
                        if self.mgraph.check_coords_taken((x, y, z - 2)) is False:
                            temp_paths[k] = p
                elif self.v_zx_type == "XZ" and neigh_z < z:
                    temp_paths[k] = p
                elif self.v_zx_type == "Y" and neigh_z != z:
                    temp_paths[k] = p
            self.valid_paths = temp_paths

        # Examine each valid paths for clashes
        self.distill_valid_paths()

    def get_candidates_cross(self):
        """Identify the valid paths for a single iteration of a standard edge."""
        # Calculate a reasonable cutoff distance
        cutoff, d = (0, 0)
        for u in self.mgraph_u_ids:
            for v in self.mgraph_v_ids:
                try:
                    d = nx.shortest_path_length(self.subgraph, source=u, target=v)
                except nx.NetworkXNoPath:
                    pass
        cutoff = max(d * 6, cutoff)

        # Get shortest path between source and target
        path_found, self.candidates, self.forbidden_paths = (False, [], [])
        for u in self.mgraph_v_ids:
            self.forbidden_coords = self.mgraph.get_flat_infinity_coords(
                skip_ids=tuple([*self.mgraph_u_ids, *self.mgraph_v_ids])
            )

            self.valid_paths, last_p = ([], [])
            while True:
                # Purge path holder to avoid mix-ups
                p = []

                # Get shortest path given constraints
                try:
                    _, p = multi_source_dijkstra(
                        self.subgraph,
                        sources=self.mgraph_u_ids,
                        target=u,
                        cutoff=cutoff,
                        node_coords=nx.get_node_attributes(self.subgraph, "coords"),
                        forbidden_coords=self.forbidden_coords,
                        forbidden_paths=self.forbidden_paths,
                        hdm=self.is_hadamard,
                    )
                    self.valid_paths = {p[-1]: p}
                except nx.NetworkXNoPath:
                    self.forbidden_coords = set()
                    break

                # Break if paths start repeating
                if p == last_p:
                    break
                last_p = p

                # Examine valid path for clashes
                self.distill_valid_paths()

                # Return True if any valid paths make it to candidates
                if len(self.candidates) > 0:
                    path_found = True
                    break

            if path_found is True:
                break

    def distill_valid_paths(self):
        """Distill valid paths into candidate paths."""
        # Clear key variables to avoid mix-ups
        self.candidates: list[CandidatePath] = []

        # Examine valid paths one by one
        for p in self.valid_paths.values():
            # Scan for twins before checking anything
            self._scan_for_twins(p)

            # Check if path respects pre-existing infinity paths
            if self.check_path_to_infinities(p) is False:
                self.forbidden_paths.append(p)
                continue

            # Check if source keeps or can replace infinity
            if self.check_source_infinity(p) is False:
                self.forbidden_paths.append(p[:-2])
                self.forbidden_paths.append(p)
                continue

            # Check if target has enough paths to infinity
            if self.check_target_infinity(p) is False:
                self.forbidden_paths.append(p)
                continue

            # Check that path does not clash against infinity paths
            if self.promote_to_candidate(p) is False:
                self.forbidden_paths.append(p)
                continue

    def get_infinity_path(
        self,
        mgraph_u_ids: list[int],
        forbidden_coords: set[StandardCoord] = set(),
        top_infinity=True,
    ) -> list[int]:
        """Calculate a single infinity path from all possible sources to an arbitrary ID."""

        # Create an empty list for edges that risk repeat coordinates in paths
        forbidden_edges, all_u_coords = ([], [])

        def custom_weights(u: int, v: int, _: dict):
            """Calculate the weights for the path search function."""

            if all_coords[u] in forbidden_coords:
                return None

            if all_coords[v] in forbidden_coords:
                return None

            if "_sentinel_" not in (u, v):
                if ((self.mgraph.graph.nodes[u]["coords"] in all_u_coords) is True) and (
                    (self.mgraph.graph.nodes[v]["coords"] in all_u_coords) is True
                ):
                    return None

            if (u, v) in forbidden_edges:
                return None

            return 1

        # Get a path from any ID to infinity
        for u in mgraph_u_ids:
            # Add taken coords to any incoming infinity paths clashes
            forbidden_coords = forbidden_coords | {
                self.mgraph.graph.nodes[i]["coords"] for i in self.mgraph.taken_ids
            }
            forbidden_coords.discard(self.mgraph.graph.nodes[u]["coords"])

            # Create an array with coords of all u_ids to ensure only one is hit
            all_u_coords = [self.mgraph.graph.nodes[i]["coords"] for i in mgraph_u_ids]

            # Default to empty path
            path_to_sentinel = []

            # Add a `sentinel` node "behind" infinity nodes
            sentinel = "_sentinel_"
            self.infinity_subgraph.add_node(sentinel, mgraph_ids=[], coords=None, original=False)
            [
                self.infinity_subgraph.add_edge(i, sentinel, e_type="SIMPLE", weight=0)
                for i in (
                    self.mgraph.infinity_ids_top
                    if top_infinity
                    else self.mgraph.infinity_ids_top | self.mgraph.infinity_ids_bottom
                )
            ]

            # Get shortest path to sentinel or return empty list
            repeat = True
            try:
                all_coords = nx.get_node_attributes(self.infinity_subgraph, "coords")
                while repeat:
                    path_to_sentinel = nx.shortest_path(
                        self.infinity_subgraph,
                        source=u,
                        target=sentinel,
                        weight=custom_weights,
                    )

                    # Ensure path has no repeat coordinates
                    if path_to_sentinel:
                        p_coords = [
                            self.mgraph.graph.nodes[i]["coords"] for i in path_to_sentinel[:-1]
                        ]
                        repeat_coords = [i for i in p_coords if p_coords.count(i) > 1]

                        # Accept edge if it does not have repeat coordinates
                        if repeat_coords == []:
                            repeat = False
                        # Ban the edge causing repeat coordinates and repeat
                        else:
                            repeat = True
                            first = p_coords.index(repeat_coords[0])
                            second = p_coords.index(repeat_coords[0], first + 1)
                            forbidden_edges.append(
                                (path_to_sentinel[second - 1], path_to_sentinel[second])
                            )

            except nx.NetworkXNoPath as _:
                pass

            # Remove sentinel
            self.infinity_subgraph.remove_node(sentinel)
            if repeat is False:
                break

        return path_to_sentinel[:-1]

    def update_iter_meta(self):
        """Update key characteristics defining behaviour for an arbitrary iteration in the algorithm's main loop."""

        # Hadamard and cross edge flags
        self.is_hadamard = self.base_graph.edges[self.u, self.v]["e_type"] == "HADAMARD"
        self.is_cross_edge = (self.u in self.completed_ids and self.v in self.completed_ids) and (
            (self.u, self.v) not in self.completed_edges
        )

        # Source info
        self.mgraph_u_ids = self.zx_to_mgraph_ids[self.u]
        self.u_zx_block = self.base_graph.nodes[self.u]["zx_block"]
        self.u_zx_type = self.u_zx_block.zx_type

        # Target info
        self.mgraph_v_ids = self.zx_to_mgraph_ids[self.v]
        self.v_zx_block = self.base_graph.nodes[self.v]["zx_block"]
        self.v_zx_type = self.v_zx_block.zx_type
        self.valid_target_ids = self.mgraph.get_ids_by_type(self.v_zx_block.zx_type)

        # Loop bounds
        self.d, self.max_d, self.winner_path = (
            2 if self.v in self.t_patterns else 1,
            20 if self.is_cross_edge is False else 1,
            None,
        )

    def check_path_to_infinities(self, p: list[int]) -> bool:
        """Promote a valid path to candidate if it clears checks against infinity paths."""
        # Check clashes against all infinity paths except infinity paths of source and target
        clashes = self.mgraph.check_clash_infinity_coords(
            p, u_ids=self.mgraph_u_ids, v_ids=self.mgraph_v_ids
        )

        # Try exchanging outer infinity paths if there are conflicts
        if len(clashes) > 0:
            # Identify the conflicting infinity
            conflict_id, alt_path = self.identify_conflict_infinity(
                p,
                pre_existing_clashes=clashes,
                skip_ids=set(self.mgraph_u_ids) | set(self.mgraph_v_ids),
                include_alt_path=False,
            )

            # Replace infinity path for conflicting ID if path is possible
            if conflict_id is not None and len(alt_path) > 1:
                new_clashes = self.replace_conflict_infinity(
                    p,
                    conflict_id,
                    alt_path,
                    mgraph_u_ids=self.mgraph_u_ids,
                    mgraph_v_ids=self.mgraph_v_ids,
                )

                # Reject if replacement infinity creates other conflicts
                if len(new_clashes) > 0:
                    self.forbidden_coords.update(clashes)
                    return False

                # Approve if no conflicts found for replacement infinity
                return True

            # Reject if no alternative infinity is available
            self.forbidden_coords.update(clashes)

            return False

        return True

    def check_target_infinity(self, p: list[int]) -> bool:
        """Check if an arbitrary cube has enough paths to infinity."""
        # Handle special blocks quickly by not returning any infinity path
        self.v_infinity_p = []
        if self.v_zx_type in ["O", "XZ", "Y"] or self.pending[self.v] <= 1:
            return True

        # Skip if prexistent infinity path is still valid
        clashes = set()
        for i in set([p[-1], *self.mgraph_v_ids]):
            if i in self.mgraph.infinity_coords:
                p_coords: set[StandardCoord] = {
                    self.mgraph.graph.nodes[c]["coords"] for c in p[:-1]
                }
                try:
                    infinity_coords = set(self.mgraph.infinity_coords[p[-1]])
                    clashes = p_coords & infinity_coords
                    if len(clashes) == 0:
                        self.v_infinity_p = [-1]
                        return True
                except KeyError:
                    pass

        # Create a set containing coords blocked by path
        forbidden_coords = {self.mgraph.graph.nodes[i]["coords"] for i in p[:-1]}

        # Find an infinity path for tentative target
        self.v_infinity_p = []
        # print(self.mgraph.infinity_coords, self.mgraph_u_ids[0])
        u_inf_coords = (
            {self.mgraph.graph.nodes[i]["coords"] for i in self.u_infinity_p[1:]}
            if (
                self.u_infinity_p not in [[], [-1]]
                or self.mgraph_u_ids[0] not in self.mgraph.infinity_coords
            )
            else set(self.mgraph.infinity_coords[self.mgraph_u_ids[0]])
        )
        prev_p = None
        while forbidden_coords:
            # Find a path to any infinity point
            self.v_infinity_p = self.get_infinity_path(
                mgraph_u_ids=(
                    [*self.mgraph_v_ids, *self.v_twins] if self.is_cross_edge is True else [p[-1]]
                ),
                forbidden_coords=forbidden_coords,
                top_infinity=(
                    False
                    if (
                        self.v in self.inputs
                        or (
                            self.v in self.t_patterns
                            and self.mgraph.graph.nodes[p[-1]]["coords"][-1] != 0
                        )
                    )
                    else True
                ),
            )
            if self.v_infinity_p in ([], prev_p):
                return False
            prev_p = self.v_infinity_p

            # Check for overlaps with other infinity paths
            new_clashes = self.mgraph.check_clash_infinity_coords(
                self.v_infinity_p,
                u_ids=self.mgraph_u_ids,
                v_ids=[*self.mgraph_v_ids, *self.v_twins],
            )

            # Check for distant clashes with source infinity
            clashes_with_source = (
                set([self.mgraph.graph.nodes[i]["coords"] for i in self.v_infinity_p])
                & u_inf_coords
            )
            if len(clashes_with_source) > 0:
                repeat = False
                for i in self.v_infinity_p[:2]:
                    if self.mgraph.graph.nodes[i]["coords"] in clashes_with_source:
                        pass
                    else:
                        repeat = True
                        forbidden_coords.update(clashes_with_source)
                        break
                if repeat is True:
                    continue

            # Update forbidden coords if path clashes exist
            pre_alt_p = None
            if new_clashes:
                infinity_coords = {self.mgraph.graph.nodes[i]["coords"] for i in self.v_infinity_p}
                for i, coords in self.mgraph.infinity_coords.items():
                    i_clashes = infinity_coords & set(coords)
                    other_infinity_coords = self.mgraph.get_flat_infinity_coords(
                        skip_ids=tuple([i])
                    )
                    if len(i_clashes) > 0:
                        i_zx = self.mgraph_to_zx_ids[i]
                        alt_p = self.get_infinity_path(
                            mgraph_u_ids=self.zx_to_mgraph_ids[i_zx],
                            forbidden_coords=(
                                forbidden_coords
                                | new_clashes
                                | infinity_coords
                                | i_clashes
                                | other_infinity_coords
                            ),
                            top_infinity=False
                            if self.v in self.inputs or self.v in self.outputs
                            else True,
                        )
                        if alt_p == pre_alt_p:
                            break

                        if alt_p != []:
                            self.infinity_replacements[i] = alt_p
                            return True
                        else:
                            forbidden_coords.update(new_clashes)

            else:
                # Check standard edges for second infinity
                if self.is_cross_edge is False or self.v in self.t_patterns:
                    extra_infinity_p = []
                    if self.is_cross_edge is False:
                        extra_infinity_p = self.get_infinity_path(
                            mgraph_u_ids=[p[-1]],
                            forbidden_coords=(
                                forbidden_coords
                                | {
                                    self.mgraph.graph.nodes[i]["coords"]
                                    for i in self.v_infinity_p[1:]
                                }
                            ),
                            top_infinity=False if self.v in self.inputs else True,
                        )

                    # Accept if we make it all the way here
                    if self.v in self.t_patterns:
                        infinity_coords = {
                            self.mgraph.graph.nodes[i]["coords"] for i in self.v_infinity_p[1:]
                        }
                        extra_infinity_p = self.get_infinity_path(
                            mgraph_u_ids=self.v_twins,
                            forbidden_coords=forbidden_coords | infinity_coords,
                            top_infinity=True,
                        )

                    if extra_infinity_p == []:
                        return False

                return True

    def check_source_infinity(self, p: list[int]) -> bool:
        """Check if source has enough paths to infinity."""
        # Clear source infinity to avoid mix-ups
        self.u_infinity_p = []

        # Skip if only one edge is left
        if self.v_zx_type in ["Y", "XZ"] or self.pending[self.u] <= 1:
            return True

        # Skip if prexistent infinity path is still valid
        clashes, conflict_ids = (set(), [])
        for i in self.mgraph_u_ids:
            if i in self.mgraph.infinity_coords:
                p_coords: set[StandardCoord] = {self.mgraph.graph.nodes[c]["coords"] for c in p[1:]}
                infinity_coords_set = set(self.mgraph.infinity_coords[i])
                clashes = p_coords & infinity_coords_set
                if len(clashes) == 0:
                    self.u_infinity_p = [-1]
                    break
                else:
                    conflict_ids.append(i)

        # Flag if broken infinity is needed
        if len(clashes) > 0:
            # Find alternative paths
            new_clashes = p_coords.copy()
            skip_ids = (
                tuple([*self.mgraph_u_ids, *self.v_twins])
                if self.is_cross_edge
                else tuple(self.mgraph_u_ids)
            )
            forbidden_coords = p_coords | self.mgraph.get_flat_infinity_coords(skip_ids=skip_ids)
            prev_p = None

            while len(new_clashes) > 0:
                # Find a path to any infinity point
                self.u_infinity_p = self.get_infinity_path(
                    mgraph_u_ids=self.u_twins,
                    forbidden_coords=forbidden_coords,
                    top_infinity=False if self.u in self.inputs else True,
                )
                if self.u_infinity_p in ([], prev_p):
                    return False

                # Check for overlaps with other infinity paths
                prev_p = self.u_infinity_p
                new_clashes = self.mgraph.check_clash_infinity_coords(
                    self.u_infinity_p, u_ids=self.u_twins, v_ids=self.mgraph_v_ids
                )

                # Identify & try resolving conflicts if clashes exist
                if len(new_clashes) > 0:
                    # Identify conflicting ID & potential alternative path
                    conflict_id, alt_path = self.identify_conflict_infinity(
                        self.u_infinity_p,
                        forbidden_coords=forbidden_coords,
                        pre_existing_clashes=new_clashes,
                    )

                    if conflict_id is None:
                        forbidden_coords.update(new_clashes)

                    # Replace infinity path and check again
                    else:
                        new_clashes = self.replace_conflict_infinity(
                            self.u_infinity_p,
                            conflict_id,
                            alt_path,
                            mgraph_u_ids=[*self.mgraph_u_ids, *self.u_twins],
                            mgraph_v_ids=self.mgraph_v_ids,
                        )

                        # Update forbidden coords if replacement fails
                        if len(new_clashes) > 0:
                            forbidden_coords.update(new_clashes)

        return True

    def promote_to_candidate(self, p: list[int]):
        """Promote a valid path to candidate if it clears checks against infinity paths."""
        if self.v_zx_type in ["O", "T", "XZ", "Y"] or self.v_infinity_p is not None:
            # Determine distance between target and BGRAPH centre
            x_mean: float = np.mean(list(self.mgraph.taken_coords_by_axis["x"]))
            y_mean: float = np.mean(list(self.mgraph.taken_coords_by_axis["y"]))
            z_mean: float = np.mean(list(self.mgraph.taken_coords_by_axis["z"]))
            centre_coords: tuple[float, float, float] = (x_mean, y_mean, z_mean)
            d_v_to_centre = get_euclidean(self.mgraph.graph.nodes[p[-1]]["coords"], centre_coords)

            # Package info of source and target needed in the value function
            u_meta: dict[str, int] = {
                "zx_type": self.types[self.u],
                "qubit": self.qubits[self.u] if self.u in self.qubits else None,
                "row": self.rows[self.u] if self.u in self.rows else None,
                "coords": self.mgraph.graph.nodes[p[0]]["coords"],
                "d_to_centre": None,
            }
            v_meta: dict[str, int] = {
                "zx_type": self.types[self.v],
                "qubit": self.qubits[self.v] if self.v in self.qubits else None,
                "row": self.rows[self.v] if self.v in self.rows else None,
                "coords": self.mgraph.graph.nodes[p[-1]]["coords"],
                "d_to_centre": d_v_to_centre,
                "force_down": True if self.v in self.t_patterns else False,
            }

            candidate_path = CandidatePath(
                path=p,
                u_infinity_p=self.u_infinity_p,
                v_infinity_p=self.v_infinity_p,
                u_meta=u_meta,
                v_meta=v_meta,
                u_twins=self.u_twins,
                v_twins=self.v_twins,
                infinity_replacements=self.infinity_replacements,
                weights=[self._kwargs["path_len_weight"]],
            )
            self.infinity_replacements = {}
            self.candidates.append(candidate_path)
            return True

        # Return failure otherwise
        return False

    def pick_winner(self):
        """Pick a winner from the primary list of candidate paths."""
        if self.candidates:
            self.winner_path = max(self.candidates)
            if len(self.winner_path.infinity_replacements) > 0:
                for i, p in self.winner_path.infinity_replacements.items():
                    self.mgraph.infinity_coords[i] = [
                        self.mgraph.graph.nodes[i]["coords"] for i in p
                    ]
            return True
        return False

    def add_winner_to_mgraph(self):
        """Add winner path to MGRAPH."""
        # Update base ZX graph nodes
        self.update_base_graph(
            u=self.u,
            u_mgraph_ids=self.winner_path.u_twins,
            u_pending=-1,
            v=self.v,
            v_mgraph_ids=self.winner_path.v_twins,
            v_pending=-1,
        )
        self.winner_paths[(self.u, self.v)] = self.winner_path

        # Update MGRAPH
        if self.winner_path.u_infinity_p != [-1]:
            base_twin_id = self.zx_to_mgraph_ids[self.u][0]
            self.mgraph.add_to_infinity_coords(base_twin_id, self.winner_path.u_infinity_p)
        if self.winner_path.v_infinity_p != [-1]:
            if self.v in self.zx_to_mgraph_ids:
                base_twin_id = self.zx_to_mgraph_ids[self.v][0]
            else:
                raise ValueError("self.v not in bgraph_to_mgraph_ids. SHOULD NOT HAVE HAPPENED!")
            self.mgraph.add_to_infinity_coords(base_twin_id, self.winner_path.v_infinity_p)

        for i in self.winner_path.path:
            # Extract coords
            x, y, z = self.mgraph.graph.nodes(data="coords")[i]

            # Update tracker for max. taken Z coordinate
            self.max_z = max(self.max_z, z)

            # Reduce number of pending for source node
            if i == self.winner_path.path[0]:
                self.mgraph_to_zx_ids[i] = self.u
                if i not in self.zx_to_mgraph_ids[self.u]:
                    self.zx_to_mgraph_ids[self.u].append(i)
            # Flag edge to current ID in path as taken
            else:
                # Set edge to prior as taken
                # Applies irrespectively of whether node is intermediate or target
                prev_id = self.winner_path.path[self.winner_path.path.index(i) - 1]
                self.mgraph.graph.edges[prev_id, i]["taken"] = True

                # Remove other cubes at same coords as taken cube
                # Applies irrespectively of whether node is intermediate or target
                self.mgraph.remove_by_coords((x, y, z), skip_ids=set([i]))

                # Update MGRAPH node as taken
                self.mgraph.update_node(i, taken=True)

                # Update target node
                if i == self.winner_path.path[-1]:
                    # Flag as taken and write ZX id
                    self.mgraph.update_node(i, taken=True, zx_id=self.v)

                    # Exchange ZX block across base graph and MGRAPH if applicable
                    if self.v_zx_type in ["O", "T", "XZ", "Y"]:
                        if self.v_zx_type in ["O", "Y", "T"]:
                            fulfill_kinds = self.v_zx_block.get_fulfillment_kinds
                        else:
                            ref_neigh_id = self.winner_path.path[-2]
                            ref_kind = self.mgraph.graph.nodes[ref_neigh_id]["zx_block"].kind
                            fulfill_kinds = [ref_kind[:2] + "*"]

                        new_block = self.mgraph.block_registry.get_create(kind=fulfill_kinds[0])
                        self.mgraph.graph.nodes[i]["zx_block"] = new_block
                        self.base_graph.nodes[self.v]["zx_block"] = new_block

        # Add all nodes in path to various MGRAPH taken ID/coords trackers
        [self.mgraph.add_to_taken(i) for i in self.winner_path.path]

    def update_base_graph(
        self,
        u: int,
        u_mgraph_ids: list[int],
        u_pending: int | None = None,
        v: int | None = None,
        v_mgraph_ids: list[int] | None = None,
        v_pending: int | None = None,
    ):
        """Update base ZX graph nodes."""
        # Source
        for i in u_mgraph_ids:
            if i not in self.zx_to_mgraph_ids[u]:
                self.zx_to_mgraph_ids[u].append(i)
            self.mgraph_to_zx_ids[i] = u
        if u_pending is not None:
            if u_pending < 0:
                self.pending[u] += u_pending

        # Target
        if v is not None and v_mgraph_ids is not None:
            for i in v_mgraph_ids:
                if i not in self.zx_to_mgraph_ids[v]:
                    self.zx_to_mgraph_ids[v].append(i)
                self.mgraph_to_zx_ids[i] = v
        if v_pending is not None:
            if v_pending < 0:
                self.pending[v] += v_pending

        # IDs to completed set as applicable
        self.completed_ids.add(u)
        if v is not None:
            self.completed_ids.add(v)
            self.completed_edges.add((u, v))

    def update_mgraph_node(
        self,
        mgraph_id: int,
        taken: bool = False,
        zx_id: int | None = None,
        infinity_ids: list[int] | None = None,
    ):
        """Update an MGRAPH node."""
        # Update node
        self.mgraph.update_node(mgraph_id, taken=taken, zx_id=zx_id)
        self.mgraph.add_to_taken(mgraph_id)

        # Update infinity path if applicable
        if infinity_ids is not None:
            self.mgraph.add_to_infinity_coords(mgraph_id, infinity_ids)

    def increase_d_or_fail_loop(self):
        """Decide whether to continue an iteration of declare failure."""
        if self.d == self.max_d:
            _, self.duration_iter = datetime_manager(t_1=self.t_1_iter)
            raise ValueError(
                f"ERROR. Max search distance exceeded for: {self.u}->{self.v}. Duration: {self.duration_iter}.\n"
            )
        else:
            self.d += 1

    def identify_conflict_infinity(
        self,
        p: list[int],
        forbidden_coords: set[StandardCoord] = set(),
        pre_existing_clashes: set[StandardCoord] = set(),
        skip_ids: set[int] = set(),
        include_alt_path: bool = True,
    ) -> tuple[int | None, list[int] | None]:
        """Identify the specific source of a conflict between a path and infinity paths."""
        # Identify conflict
        potential_path_coords = {self.mgraph.graph.nodes[i]["coords"] for i in p}

        # Identify the conflicting infinity
        for k, v in self.mgraph.infinity_coords.items():
            # Skip non-applicable IDs
            if k in skip_ids:
                continue

            # Add infinity coords for current ID to pre-existing clashes
            clashes = pre_existing_clashes & set(v)

            # Find alternative infinity path for current ID if it has clashes
            if len(clashes) > 0:
                # Identify all twins of source for current path
                bgraph_id = self.mgraph_to_zx_ids[k]
                k_twins = self.zx_to_mgraph_ids[bgraph_id]

                # Find alternative infinity path starting at any valid twin source
                clashes = (
                    forbidden_coords | potential_path_coords
                    if include_alt_path is True
                    else pre_existing_clashes
                )
                alt_path = self.get_infinity_path(
                    mgraph_u_ids=k_twins,
                    forbidden_coords=clashes,
                    top_infinity=False if bgraph_id in self.inputs else True,
                )

                # Return current ID if it allows an alternative path
                if len(alt_path) > 1:
                    return k, alt_path

        # Return false if identification fails
        return None, None

    def replace_conflict_infinity(
        self,
        p: list[int],
        conflict_id: int,
        alt_path: list[int],
        mgraph_u_ids=list[int],
        mgraph_v_ids=list[int],
    ) -> set[StandardCoord] | set:
        """Replace an infinity path for a given node and check conflicts with other infinities."""
        self.mgraph.infinity_coords[conflict_id] = [
            self.mgraph.graph.nodes[i]["coords"] for i in alt_path
        ]
        return self.mgraph.check_clash_infinity_coords(p, u_ids=mgraph_u_ids, v_ids=mgraph_v_ids)

    def create_bgraph(self, is_final_vis=True, iter_fail=False, verbose: bool = True) -> BlockGraph:
        """Create a BGRAPH at any arbitrary point of build."""
        vis_data = {
            "base_graph": self.base_graph,
            "mgraph_to_zx_ids": self.mgraph_to_zx_ids,
            "completed_edges": self.completed_edges,
            "qubits": self.qubits,
            "rows": self.rows,
            "phases": self.phases,
            "curr_edge_ids": self.winner_path.path if self.winner_path is not None else [],
            "is_cross_edge": self.is_cross_edge,
            "msc_blocks": self.msc_blocks,
            "is_final_vis": is_final_vis,
            "iter_fail": iter_fail,
        }

        return BlockGraph(
            self.mgraph, vis_data, graph_name=self.graph_name, verbose=verbose, **self._kwargs
        )

    def _prep_trackers(self):
        """Initialise key trackers explicitly for readability."""
        # ZX trackers
        self.ids: set[int] = set(self.base_graph.nodes())
        self.types: dict[int, str] = {
            i: b.zx_type for i, b in self.base_graph.nodes(data="zx_block")
        }
        self.qubits: dict[int, int] = self.aug_zx.qubits
        self.rows: dict[int, int] = self.aug_zx.rows
        self.inputs: list[int] = self.aug_zx.inputs
        self.outputs: list[int] = self.aug_zx.outputs
        self.phases: dict[int, int | Fraction] = self.aug_zx.phases.copy()
        self.degrees: dict[int, int] = {k: v for k, v in self.base_graph.degree()}
        self.e_types: dict[tuple[int, int], str] = {
            (u, v): t for u, v, t in self.base_graph.edges(data="e_type")
        }

        # PyZX -> Base Graph transformations
        self.base_graph_duplicates: dict[int, list[int]] = {k: [k] for k in self.ids}

        # ID correlations
        self.zx_to_mgraph_ids: dict[int, list[int]] = {k: [] for k in self.ids}
        self.mgraph_to_zx_ids: dict[int, int] = {}
        self.forbidden_ids: dict[tuple[int, int], set[int]] = {}
        self.infinity_replacements: dict[int, list[StandardCoord]] = {}

        # BFS management
        self.is_hadamard: bool = False
        self.is_cross_edge: bool = False
        self.run_success: bool = False
        self.predecessors: dict[int, set[int]] = {}
        self.successors: dict[int, set[int]] = {}
        self.max_z: int = 0
        self.winner_path: bool = None

        # Completion
        self.pending: dict[int, int] = self.degrees.copy()
        self.completed_ids: set[int] = set()
        self.completed_edges: set[tuple[int, int]] = set()
        self.winner_paths: dict[tuple[int, int], CandidatePath] = {}

        # S-gates
        self.s_gates: set[int] = {i for i, ph in self.phases.items() if ph == Fraction(1, 2)}
        self.s_patterns: dict[int, list[tuple[int, int]]] = {}
        self.y_cubes: dict[int, int] = {}

        # T-gates
        self.t_gates: set[int] = {i for i, ph in self.phases.items() if ph == Fraction(1, 4)}
        self.t_patterns: dict[int, list[tuple[int, int]]] = {}
        self.msc_blocks: dict[int, int] = {}
        self.t_conditionals: dict[int, int] = {}
        self.msc_factory: dict[int, StandardCoord] = {}

    def _prep_max_legs_per_spider(self):
        """Ensure all spiders in the input ZX graph have at most four edges."""
        # Initialise twin tracker
        self.new_twin_ids: dict[int, list[int]] = {}

        # ID S-gates w. degree > 3 or spiders w. degree > 4 or
        s_gates_more_than_three = [
            k
            for k, v in self.aug_zx.phases.items()
            if (v == Fraction(1, 2) and self.aug_zx.degrees[k] > 3)
        ]
        spiders_more_than_four = [k for k, v in self.aug_zx.degrees.items() if v > 4]

        # If either happens
        if s_gates_more_than_three or spiders_more_than_four:
            # Special method for single spider graphs
            non_boundary_spiders = [k for k, v in self.types.items() if v != "O"]
            if len(non_boundary_spiders) == 1:
                self.new_twin_ids = max_four_edges_single_spider_graph(
                    self.base_graph, self.block_registry, self.aug_zx
                )

            # Generic method for all other graphs
            else:
                self.new_twin_ids = max_four_edges_random(
                    self.base_graph,
                    self.block_registry,
                    self.aug_zx,
                    s_gates_more_than_three=s_gates_more_than_three,
                )

            # Update any trackers that might have changed from transformations
            self._update_base_trackers(update_duplicates=True)

    def _prep_s_t_gates(self):
        """Convert spiders with phases to Y- and T-cube patterns."""
        # Resolve S-gates
        for spider_id in self.s_gates:
            handle_s_spider(
                self.base_graph,
                self.block_registry,
                spider_id,
                self.phases,
                self.qubits,
                self.rows,
                self.s_patterns,
                self.y_cubes,
            )

        # Resolve T-gates
        for spider_id in self.t_gates:
            handle_t_spider(
                self.base_graph,
                self.block_registry,
                spider_id,
                self.phases,
                self.qubits,
                self.rows,
                self.inputs,
                self.t_patterns,
                self.msc_blocks,
                self.t_conditionals,
                self.predecessors,
            )

        # Add time dependencies
        if self.t_gates:
            try:
                self._prep_predecessors()
            except Exception as e:
                logger.warning("Error calculating time dependencies: %s", e)

        # Update trackers to reflect changes
        self._update_base_trackers()

    def _prep_predecessors(self):
        """Build a dictionary of cubes with PREDECESSORs."""
        # Wipe clean any pre-existent predecessors dependencies
        self.predecessors = {}

        # Build PREDECESSORS dictionary if Pauli webs are available
        if self.aug_zx.order and self.aug_zx.zwebs and self.aug_zx.xwebs:
            for t_gate_id in self.order:
                if t_gate_id in (*self.xwebs, *self.zwebs):
                    if t_gate_id in self.xwebs:  # Add IDs in path of X webs
                        self.predecessors[self.t_conditionals[t_gate_id]].update(
                            chain.from_iterable(self.xwebs[t_gate_id].half_edges())
                        )
                    if t_gate_id in self.zwebs:  # Add IDs in path of Z webs
                        self.predecessors[self.t_conditionals[t_gate_id]].update(
                            chain.from_iterable(self.zwebs[t_gate_id].half_edges())
                        )

            # Build inverse SUCCESSOR dependencies
            self._prep_successors()

    def _prep_successors(self):
        """Build a dictionary containing any cubes with SUCCESORs."""
        if self.predecessors:
            for k, predecessors in self.predecessors.items():
                for predecessor in predecessors:
                    if predecessor in self.successors:
                        self.successors[predecessor].update([k])
                    else:
                        self.successors[predecessor] = set([k])

    def _prep_first(self):
        """Prefill first ID, kind, and coords."""
        logger.info("├── Placing 1st block.")
        self._get_first_id()
        self._get_first_kind()
        self._get_first_coords()

    def _prep_queue(self):
        """Define the graph traversing order (queue)."""
        self.queue = queue_precalc(
            self.base_graph,
            self.first_id,
            self.rows,
            self.qubits,
            self.inputs,
            self.outputs,
            self._kwargs["graph_traverse_mode"],
            other_first_ids=self.all_first_ids,
            s_patterns=self.s_patterns,
            t_patterns=self.t_patterns,
        )
        logger.info("├── Pre-generating queue.")
        logger.info("│   └── Queue (length): %s", len(self.queue))

    def _update_base_trackers(self, update_duplicates: bool = False):
        """Update ID trackers to match changes in input graph."""
        # Default
        self.ids = set(self.base_graph.nodes())
        self.types = {k: zx_block.zx_type for k, zx_block in self.base_graph.nodes(data="zx_block")}
        self.degrees = {k: self.base_graph.degree(k) for k in self.base_graph.nodes()}
        self.e_types = {(u, v): attrs["e_type"] for u, v, attrs in self.base_graph.edges(data=True)}
        self.pending = self.degrees.copy()

        # Introduce any new IDs into BGRAPH to MGRAPH ID correlations
        for k in self.ids:
            if k in self.zx_to_mgraph_ids:
                continue
            else:
                self.zx_to_mgraph_ids[k] = []

        # Twins if applicable
        if update_duplicates:
            for k, new_twins in self.new_twin_ids.items():
                if k in self.base_graph_duplicates:
                    self.base_graph_duplicates[k].extend(list(new_twins))
                else:
                    self.base_graph_duplicates[k] = list(new_twins)
                for twin_id in new_twins:
                    self.qubits[twin_id] = self.aug_zx.qubits[k]
                    self.rows[twin_id] = self.aug_zx.rows[k]
                    self.phases[twin_id] = 0

    def _purge_infinity_coords(self):
        """Clean infinity coords from entries no longer needed."""
        rm_ids = {
            i
            for i in self.base_graph.nodes
            if (i not in self.inputs and i not in self.outputs and self.pending[i] <= 0)
        }
        self.mgraph.purge_infinity_coords(rm_ids)

    def _check_replace_infinities(self):
        """Check for infinity paths that need replacement and replace."""
        # Determine if there are conflicts
        rm_ids, rm_coords = (set(), set())
        for i, p in self.mgraph.infinity_coords.items():
            bgraph_id = self.mgraph_to_zx_ids[i]
            mgraph_ids = self.zx_to_mgraph_ids[bgraph_id]
            exempt_coords = {self.mgraph.graph.nodes[i]["coords"] for i in mgraph_ids}

            taken_coords_pruned = self.mgraph.taken_coords - exempt_coords
            for coord in p[1:]:
                if coord in taken_coords_pruned:
                    rm_ids.add(i)
                    rm_coords.add(coord)

        for i in rm_ids:
            # Link to BGRAPH ID
            bgraph_id = self.mgraph_to_zx_ids[i]

            # Remove current source from coordinates to check for clashes
            u_coords: StandardCoord = self.mgraph.graph.nodes[i]["coords"]
            rm_coords_cc = rm_coords.copy()
            rm_coords_cc.discard(u_coords)

            # Try getting a path that avoids conflict coordinates
            infinity_path_ids = []
            new_clashes = set(rm_coords_cc)
            forbidden_coords = set(rm_coords_cc)
            while new_clashes:
                # Find a path to any infinity point
                infinity_path_ids = self.get_infinity_path(
                    mgraph_u_ids=[i],
                    forbidden_coords=forbidden_coords,
                    top_infinity=False if bgraph_id in self.inputs else True,
                )

                # Check for overlaps with other infinity paths
                new_clashes = self.mgraph.check_clash_infinity_coords(infinity_path_ids, u_ids=[i])
                if new_clashes:
                    forbidden_coords.update(new_clashes)
                else:
                    self.mgraph.add_to_infinity_coords(i, infinity_path_ids)

    def _scan_for_twins(self, p: list[int]) -> tuple[list[int], list[int]]:
        """Scan for twins arising naturally as part of a path."""
        # self.u_twins, self.v_twins = self.mgraph.scan_for_twins(p, self.u_zx_type, self.v_zx_type)

        # Each end is returned as twin by default
        self.u_twins, self.v_twins = ([*self.mgraph_u_ids, p[0]], [*self.mgraph_v_ids, p[-1]])

        # Quick exit if path has no intermediate IDs
        if len(p) <= 2:
            return

        # Exhaust u_twins in path unless edge is cross
        p_coords: set[StandardCoord] = {self.mgraph.graph.nodes[i]["coords"] for i in p[1:]}
        if self.u_infinity_p != [-1]:
            forbidden_coords = p_coords | self.mgraph.get_flat_infinity_coords(
                skip_ids=tuple([self.mgraph_u_ids])
            )

            for idx, i in enumerate(p[1:-1]):
                if self.mgraph.graph[p[idx]][i]["e_type"] == "HADAMARD":
                    break
                if self.mgraph.graph.nodes[i]["zx_block"].zx_type == self.u_zx_type:
                    if i not in self.u_twins:
                        self.u_twins.append(i)

                        if self.is_cross_edge:
                            self.u_infinity_p = self.get_infinity_path(
                                mgraph_u_ids=[i],
                                forbidden_coords=forbidden_coords,
                                top_infinity=False if self.u in self.inputs else True,
                            )
                            if self.u_infinity_p != []:
                                break

        # Add v_twins for rest of path
        if self.v_infinity_p != [-1]:
            for idx, i in enumerate(p[1:-1][::-1]):
                if self.mgraph.graph[p[::-1][idx]][i]["e_type"] == "HADAMARD":
                    break
                if self.mgraph.graph.nodes[i]["zx_block"].zx_type == self.v_zx_type:
                    if p.index(i) > p.index(self.u_twins[-1]):
                        self.v_twins.append(i)

    def _check_need_source_twins(self) -> list[int]:
        """Check if any open cubes need twins."""
        if self.is_cross_edge and self.is_hadamard:
            # Get all infinity coords currently in place
            forbidden_coords = self.mgraph.get_flat_infinity_coords()

            pending = self.pending[self.u]
            if pending is not None and pending > 1:
                second_infinity = self.get_infinity_path(
                    self.mgraph_u_ids,
                    forbidden_coords=forbidden_coords,
                    top_infinity=False if self.u in self.inputs else True,
                )
                if second_infinity == []:
                    return True
        return False

    def _create_twin_for_source(self):
        """Create a twin for any arbitrary node."""
        # Update user

        # Get acceptable targets for twin
        valid_twin_ids = self.mgraph.get_ids_by_type(self.u_zx_block.zx_type)

        # Get list of infinity coords and remove coords of current
        forbidden_coords_for_twin = (
            self.mgraph.get_flat_infinity_coords(skip_ids=self.mgraph_u_ids)
            | self.mgraph.taken_coords
        )

        # Get a path to a valid twin
        for d in range(1, 6):
            # Get all paths
            paths = multi_source_dijkstra_path(
                self.infinity_subgraph,
                sources=self.mgraph_u_ids,
                target_ids=valid_twin_ids,
                target_zx_type=self.u_zx_type,
                cutoff=d,
                node_coords=nx.get_node_attributes(self.infinity_subgraph, "coords"),
                forbidden_coords=forbidden_coords_for_twin,
                hdm=False,
            )
            valid_twin_paths = {k: v for k, v in paths.items() if v[-1] in valid_twin_ids}

            # Examine each valid paths for clashes
            twin_created, twin_infinity_path_ids = (False, [])
            for twin_p in valid_twin_paths.values():
                # Add path to forbidden coords
                forbidden_coords = forbidden_coords_for_twin | {
                    self.mgraph.graph.nodes[i]["coords"] for i in twin_p[:-1]
                }

                # Find an infinity path for tentative target
                last_p = []
                while True:
                    twin_infinity_path_ids = self.get_infinity_path(
                        mgraph_u_ids=[twin_p[-1]],
                        forbidden_coords=forbidden_coords,
                        top_infinity=False if self.u in self.inputs else True,
                    )

                    if twin_infinity_path_ids in ([], last_p):
                        break
                    last_p = twin_infinity_path_ids

                    # Check for overlaps with other infinity paths
                    new_clashes = self.mgraph.check_clash_infinity_coords(
                        twin_infinity_path_ids, u_ids=self.mgraph_u_ids
                    )

                    # Update forbidden coords if path clashes exist
                    if new_clashes:
                        forbidden_coords.update(new_clashes)
                    else:
                        # Checkfor second infinity
                        second_infinity = self.get_infinity_path(
                            mgraph_u_ids=[twin_p[-1]],
                            forbidden_coords=(
                                forbidden_coords
                                | {
                                    self.mgraph.graph.nodes[i]["coords"]
                                    for i in twin_infinity_path_ids[1:]
                                }
                            ),
                            top_infinity=False if self.u in self.inputs else True,
                        )
                        if second_infinity == []:
                            break

                        # Accept if we make it all the way here
                        for c, idx in enumerate(twin_p):
                            if idx != twin_p[0]:
                                self.mgraph.graph.edges[twin_p[c - 1], twin_p[c]]["taken"] = True
                            self.mgraph.update_node(idx, taken=True)
                            self.mgraph.add_to_taken(idx)
                            x, y, z = self.mgraph.graph.nodes[idx]["coords"]
                            self.mgraph.remove_by_coords((x, y, z), skip_ids=set([idx]))
                        self.zx_to_mgraph_ids[self.u].append(twin_p[-1])
                        self.mgraph_to_zx_ids[twin_p[-1]] = self.u
                        self.mgraph.graph.nodes[twin_p[-1]]["zx_id"] = self.u
                        self.mgraph.infinity_coords[self.mgraph_u_ids[0]] = [
                            self.mgraph.graph.nodes[i]["coords"] for i in twin_infinity_path_ids
                        ]
                        twin_created = True
                        break

                if twin_created is True:
                    if self._kwargs["debug"] > 2:
                        bgraph = self.create_bgraph(is_final_vis=False, verbose=False)
                        bgraph.vis()
                    break

            if twin_created is True:
                break

        # Update search and infinity subgraphs
        self._get_primary_subgraph()
        self._get_infinity_subgraph()

    def _get_first_id(self):
        """Define the ID to use as source for traversing the input ZX graph."""
        self.first_id, self.all_first_ids = pick_first_id(
            self.base_graph,
            self._kwargs["first_id_strategy"],
            self.qubits,
            self.rows,
            self.inputs,
            s_gates=self.s_gates,
            t_gates=self.t_gates,
            override_first_id=self._kwargs["first_cube"][0],
        )
        logger.info("│   └── 1st ID/IDs: %s, %s.", self.first_id, self.all_first_ids)

    def _get_first_kind(self):
        """Define the kind to use as kind for the first block."""
        self.first_kind, self.all_first_kinds = pick_first_kind(
            self.base_graph,
            self.all_first_ids,
            override_first_kind=self._kwargs["first_cube"][1],
        )
        logger.info("│   └── 1st kind/kinds: %s, %s.", self.first_kind, self.all_first_kinds)

    def _get_first_coords(self):
        """Define the coordinates for the first placement."""
        self.first_coords = (
            0 if self.mgraph.bounds.x <= 1 else self.mgraph.bounds.x // 2,
            0 if self.mgraph.bounds.y <= 1 else self.mgraph.bounds.y // 2,
            1,
        )
        logger.info("│   └── 1st coords: %s.", self.first_coords)

    def _get_primary_subgraph(self):
        """Reduce search space to an applicable MGRAPH subgraph."""
        # Remove taken IDs from IDs to subgraph from
        subgraph_ids = self.mgraph.graph.nodes - self.mgraph.taken_ids

        # Remove source and target if applicable
        if self.u is not None:
            [subgraph_ids.add(i) for i in self.zx_to_mgraph_ids[self.u]]
        if self.v is not None:
            [subgraph_ids.add(i) for i in self.zx_to_mgraph_ids[self.v]]

        # Get a subgraph without the removed IDs
        first_subgraph = self.mgraph.graph.subgraph(subgraph_ids)

        # Return in full if edge is Hadamard
        if self.is_hadamard:
            self.subgraph = first_subgraph
        # Reduce further if edge is not Hadamard
        else:
            unfrozen_first_subgraph = nx.Graph(first_subgraph)
            self.subgraph = unfrozen_first_subgraph.edge_subgraph(self.mgraph.simple_edges)

    def _get_infinity_subgraph(self):
        """Update the subgraph used to search for infinity paths."""
        self.infinity_subgraph = nx.Graph(
            self.mgraph.graph.edge_subgraph([e for e in self.mgraph.simple_edges])
        )


#######
# AUX #
#######
@dataclass(order=True)
class CandidatePath:
    """A path between the cubes corresponding to two nodes/spiders in the input ZX graph."""

    path: list[int] = field(compare=False)
    u_infinity_p: list[StandardCoord] = field(compare=False)
    v_infinity_p: list[StandardCoord] = field(compare=False)
    u_meta: dict[str, int] = field(compare=False)
    v_meta: dict[str, int] = field(compare=False)
    u_twins: list[int] = field(compare=False)
    v_twins: list[int] = field(compare=False)
    infinity_replacements: dict[int, list[StandardCoord]] = field(compare=False)
    weights: list[int | float] = field(compare=False)
    value: float = field(init=False, compare=True)

    def __post_init__(self):
        # Discount length of path
        path_len_penalty = (len(self.path) - 1) * self.weights[0]

        # Discount length of infinity path
        infinity_path_len_penalty = len(self.v_infinity_p) * -0.1

        # Nudge up/side/downwards depending on row difference
        z_push = 0
        if len(self.u_meta) > 0 and len(self.v_meta) > 0:
            z = self.v_meta["coords"][2]
            row_diff = self.v_meta["row"] - self.u_meta["row"]
            z_push = max(z, 1) * (1 if row_diff > 0 else -1)

            if self.v_meta["force_down"] is True:
                z_push = z * -3

        gravity = self.v_meta["d_to_centre"] * -2 if self.v_meta["zx_type"] != "O" else 2

        # Calculate net value
        self.value = path_len_penalty + infinity_path_len_penalty + gravity + z_push
