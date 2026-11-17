"""Primary build management (ZX Graph + MGRAPH -> BGRAPH).

This file contains classes and methods that altogether manage the process
of building a `BlockGraph` from an `AugmentedZXGraph`

Usage:
    Call the main `CompileManager` class programmatically from a separate script.

"""

import logging
from itertools import chain
from pathlib import Path

import networkx as nx

from topologiq.core.bgraph import BlockGraph
from topologiq.core.blocks import ZXBlockRegistry
from topologiq.core.candidate import CandidatePath
from topologiq.core.dijkstra import multi_source_dijkstra, multi_source_dijkstra_path
from topologiq.core.first import pick_first_coords, pick_first_id, pick_first_kind
from topologiq.core.infinity import get_infinity_p, id_conflict_infinity, replace_conflict_infinity
from topologiq.core.iter import get_edge_meta, get_loop_meta, get_u_meta, get_v_meta, pack_iter_meta
from topologiq.core.kwargs import check_assemble_kwargs
from topologiq.core.mgraph import MetaGraph
from topologiq.core.queue import get_nx_cycles, queue_precalc
from topologiq.core.trackers import (
    get_trackers_adjust,
    get_trackers_bfs,
    get_trackers_bfs_completion,
    get_trackers_derivative,
    get_trackers_derivative_empty,
    get_trackers_foundation,
    get_trackers_i_o_phases,
    get_trackers_s_gates,
    get_trackers_t_gates,
)
from topologiq.core.transform import handle_s_spider, handle_t_spider, max_edge_enforce
from topologiq.input.zx_manager import AugmentedZXGraph
from topologiq.utils.classes import StandardCoord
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
        self.place_first()

        # Traverse queue
        self.traverse_queue()

        # End timer
        _, self.duration_build = datetime_manager(t_1=self.t_1_build)
        logger.info("└─ %ss.\n", self.duration_build)

        # Create BGRAPH
        bgraph = self.create_bgraph()

        return bgraph

    def place_first(self):
        """Define and place the very first cube of the blockgraph."""
        # Prelims
        self.t_1_iter, _ = datetime_manager()
        logger.info("├── Placing first block.")

        # Edge/iteration meta-params
        self.is_cross, self.is_hdm, self.v = (False, False, None)

        # Inject boundary block if first kind is boundary
        if self.first_kind in ["OOO", "YYO", "TTO"]:
            alt_block = self.mgraph.block_registry.get_create(kind=self.first_kind)
            mgraph_id = min(self.mgraph.block_coords[self.first_coords])
            self.mgraph.g.nodes[mgraph_id]["zx_block"] = alt_block
        else:
            mgraph_ids = [
                i
                for i in self.mgraph.block_coords[self.first_coords]
                if self.mgraph.g.nodes[i]["zx_block"].kind == self.first_kind
            ]

            mgraph_id = None
            for i in mgraph_ids:
                zx_block = self.mgraph.g.nodes[i]["zx_block"]
                if zx_block.get_fulfillment_kinds[0] == zx_block.kind:
                    mgraph_id = i
                    break

        # Remove non-applicable MGRAPH blocks
        self.mgraph.rm_by_coords(
            self.first_coords,
            skip_ids=set([mgraph_id]),
            rm_below=3 if self.first_kind == "TTO" else 0,
        )

        # Create infinity path emanating from first cube
        self.mgraph.update_infinity_subgraph()
        self.v_infinity_p = get_infinity_p(
            self.mgraph,
            self.mgraph.infinity_subgraph,
            mgraph_u_ids=[mgraph_id],
            top_infinity=self._set_infinity_policy(u=self.first_id),
        )
        if self.v_infinity_p == []:
            raise ValueError("No infinity path for first block.")

        # Update MGRAPH and base ZX graph
        self.update_mgraph_node(
            mgraph_id, taken=True, zx_id=self.first_id, infinity_ids=self.v_infinity_p
        )
        self.update_base_graph(self.first_id, u_mgraph_ids=[mgraph_id], u_pending_adj=0)

        # End timer
        _, self.t_iter = datetime_manager(t_1=self.t_1_iter)
        logger.info(
            "│   └── ID: %s (MGRAPH:%s). Duration: %ss.", self.first_id, mgraph_id, self.t_iter
        )

    def traverse_queue(self):
        """Exhaust the pre-built queue placing nodes iteratively."""
        # Update user
        logger.info("├── Traversing queue.")

        # Loop over queue
        for self.u, self.v in self.queue:
            # Start timer
            self.t_1_iter, self.t_iter = datetime_manager()

            # Check and expand MGRAPH if needed
            if self.max_z > self.mgraph.max_z - 5:
                self.mgraph.expand_mgraph()

            # Update key characteristics for current iteration
            self.update_iter_meta()
            logger.info("│   ├── %s (%s)->%s (%s).", self.u, self.u_zx_type, self.v, self.v_zx_type)
            logger.info("│   │   ├── HDM: %s. Cross: %s.", self.is_hdm, self.is_cross)

            # Reduce size of search graph & avoid taken IDs
            self.mgraph.update_primary_subgraph(
                self.u, self.v, self.to_mgraph_ids, include_hadamards=self.is_hdm
            )
            self.mgraph.update_infinity_subgraph()

            # Check if source needs a twin
            if self.is_cross is True:
                source_needs_twins = self._check_need_u_twins()
                if source_needs_twins is True:
                    self._create_u_twin()

            # Find a winner path
            while self.winner_p is None:
                # Get valid paths at distance
                if self.is_cross:
                    self.get_candidates_cross()
                else:
                    self.get_candidates_standard()

                # Pick a winner and break out of loop if successful
                if self.pick_winner():
                    # Add winner path to MGRAPH
                    self.add_winner_p()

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
            _, self.t_iter = datetime_manager(t_1=self.t_1_iter)

            # Log & visualise
            vol = len(self.winner_p.path) - (2 if self.is_cross else 1)
            logger.info("│   │   └── Vol: %s. Duration: %s.", vol, self.t_iter)
            if self._kwargs["debug"] > 2:
                bgraph = self.create_bgraph(is_final_vis=False, verbose=False)
                bgraph.vis()

        # Nullify any partial BGRAPH created during build
        self.iter_bgraph = None

    def update_iter_meta(self):
        """Update key characteristics defining behaviour for an arbitrary iteration in the algorithm's main loop."""
        # Edge
        self.is_hdm, self.is_cross, self.winner_p, self.p_coords, self.infinity_replace = (
            get_edge_meta(self.base_graph, self.u, self.v, self.complete_ids, self.complete_edges)
        )

        # Source
        self.mgraph_u_ids, self.u_zx_block, self.u_zx_type = get_u_meta(
            self.base_graph, self.u, self.to_mgraph_ids
        )

        # Target
        self.mgraph_v_ids, self.v_zx_block, self.v_zx_type, self.valid_target_ids = get_v_meta(
            self.mgraph, self.base_graph, self.v, self.to_mgraph_ids
        )

        # Loop
        self.d, self.max_d = get_loop_meta(self.v, self.t_pats, self.is_cross)

    def get_candidates_standard(self):
        """Identify the valid paths for a single iteration of a standard edge."""
        # Reset valid paths to clear room for iteration
        self.valid_paths, self.forbid_paths = ({}, [])
        self.forbid_coords = self.mgraph.get_flat_infinity_coords(skip_ids=tuple(self.mgraph_u_ids))

        if self.u_zx_type in ["Y", "T"]:
            bad_first_moves = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, -1)]
            u_coords = [self.mgraph.g.nodes[i]["coords"] for i in self.mgraph_u_ids]
            for coords in u_coords:
                x, y, z = coords
                self.forbid_coords.update(
                    [(x + m_x, y + m_y, z + m_z) for m_x, m_y, m_z in bad_first_moves]
                )
                if self.u_zx_type == "T":
                    self.forbid_coords.update([(x, y, z - i) for i in range(1, 3)])

        # Get all paths
        paths = multi_source_dijkstra_path(
            self.mgraph.subgraph,
            sources=self.mgraph_u_ids,
            target_ids=self.valid_target_ids,
            target_zx_type=self.v_zx_type,
            cutoff=self.d,
            node_coords=nx.get_node_attributes(self.mgraph.subgraph, "coords"),
            forbid_coords=self.forbid_coords,
            hdm=self.is_hdm,
        )

        self.valid_paths = {k: v for k, v in paths.items() if v[-1] in self.valid_target_ids}
        if self.v_zx_type in ["Y", "T", "XZ"]:
            temp_paths = {}
            for k, p in self.valid_paths.items():
                x, y, z = self.mgraph.g.nodes[p[-1]]["coords"]
                neigh_z = self.mgraph.g.nodes[p[-2]]["coords"][2]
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
                    d = nx.shortest_path_length(self.mgraph.subgraph, source=u, target=v)
                except nx.NetworkXNoPath:
                    pass
        cutoff = max(d * 6, cutoff)

        # Get shortest path between source and target
        path_found, self.candidates, self.forbid_paths = (False, [], [])
        for u in self.mgraph_v_ids:
            self.forbid_coords = self.mgraph.get_flat_infinity_coords(
                skip_ids=tuple([*self.mgraph_u_ids, *self.mgraph_v_ids])
            )

            self.valid_paths, last_p = ([], [])
            while True:
                # Purge path holder to avoid mix-ups
                p = []

                # Get shortest path given constraints
                try:
                    _, p = multi_source_dijkstra(
                        self.mgraph.subgraph,
                        sources=self.mgraph_u_ids,
                        target=u,
                        cutoff=cutoff,
                        node_coords=nx.get_node_attributes(self.mgraph.subgraph, "coords"),
                        forbid_coords=self.forbid_coords,
                        forbid_paths=self.forbid_paths,
                        hdm=self.is_hdm,
                    )
                    self.valid_paths = {p[-1]: p}
                except nx.NetworkXNoPath:
                    self.forbid_coords = set()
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
            # Extract path coords
            self.p_coords, self.p_coords_no_u, self.p_coords_no_v = self.mgraph.get_p_coords_trims(
                p
            )

            # Scan for twins before checking anything
            self._scan_for_twins(p)

            # Check if path respects pre-existing infinity paths
            if self.check_infinity_p(p) is False:
                self.forbid_paths.append(p)
                continue

            # Check if source keeps or can replace infinity
            if self.check_u_infinity(p) is False:
                self.forbid_paths.append(p[:-2])
                self.forbid_paths.append(p)
                continue

            # Check if target has enough paths to infinity
            if self.check_v_infinity(p) is False:
                self.forbid_paths.append(p)
                continue

            # Check that path does not clash against infinity paths
            if self.promote_to_candidate(p) is False:
                self.forbid_paths.append(p)
                continue

    def check_infinity_p(self, p: list[int]) -> bool:
        """Promote a valid path to candidate if it clears checks against infinity paths."""
        # Check clashes against all infinity paths except infinity paths of source and target
        clashes = self.mgraph.check_infinity_clashes(
            p, u_ids=self.mgraph_u_ids, v_ids=self.mgraph_v_ids
        )

        # Try exchanging outer infinity paths if there are conflicts
        if len(clashes) > 0:
            skip_ids = set(self.mgraph_u_ids) | set(self.mgraph_v_ids)
            return self.id_replace_conflict_infinity(
                p, clashes=clashes, skip_ids=skip_ids, include_alt_path=False, rm_conflict_u_v="u_v"
            )

        return True

    def check_v_infinity(self, p: list[int]) -> bool:
        """Check if an arbitrary cube has enough paths to infinity."""
        # Skip for special blocks not requiring checks
        self.v_infinity_p = []
        if self._skip_check(u_or_v="v") is True:
            return True

        # Skip if pre-existing infinity still valid
        infinity_valid_skip, _ = self._pre_existing_infinity_valid(p, u_or_v="v")
        if infinity_valid_skip is True:
            return True

        # Find an infinity path for tentative target
        if self.u_infinity_p in [[], [-1]] and self.mgraph_u_ids[0] in self.mgraph.infinity_coords:
            u_inf_coords = set(self.mgraph.infinity_coords[self.mgraph_u_ids[0]])
        else:
            u_inf_coords = self.mgraph.get_p_coords(self.u_infinity_p[1:])

        prev_p = None
        forbid_coords = self.p_coords_no_v.copy()
        while forbid_coords:
            # Find a path to any infinity point
            self.v_infinity_p = get_infinity_p(
                self.mgraph,
                self.mgraph.infinity_subgraph,
                mgraph_u_ids=self.v_twins if self.is_cross is True else [p[-1]],
                forbid_coords=forbid_coords,
                top_infinity=self._set_infinity_policy(v=p[-1]),
            )
            if self.v_infinity_p in ([], prev_p):
                return False
            prev_p = self.v_infinity_p
            v_inf_coords, v_inf_coords_no_u, _ = self.mgraph.get_p_coords_trims(self.v_infinity_p)

            # Check for overlaps with other infinity paths
            new_clashes = self.mgraph.check_infinity_clashes(
                self.v_infinity_p, u_ids=self.mgraph_u_ids, v_ids=self.v_twins
            )

            # Check for distant clashes with source infinity
            clashes_with_source = v_inf_coords & u_inf_coords
            if len(clashes_with_source) > 0:
                repeat = False
                for i in self.v_infinity_p[:2]:
                    if self.mgraph.g.nodes[i]["coords"] in clashes_with_source:
                        pass
                    else:
                        repeat = True
                        forbid_coords.update(clashes_with_source)
                        break
                if repeat is True:
                    continue

            # Update forbidden coords if path clashes exist
            pre_alt_p = None
            if new_clashes:
                go_out = True
                for i, coords in self.mgraph.infinity_coords.items():
                    if i in [*self.mgraph_u_ids, *self.mgraph_v_ids]:
                        continue
                    i_clashes = v_inf_coords & set(coords)
                    joint_clashes = forbid_coords | new_clashes | v_inf_coords | i_clashes
                    if len(i_clashes) > 0:
                        i_zx = self.to_zx_ids[i]
                        forbid_other = self.mgraph.get_flat_infinity_coords(skip_ids=tuple([i]))
                        alt_p = get_infinity_p(
                            self.mgraph,
                            self.mgraph.infinity_subgraph,
                            mgraph_u_ids=self.to_mgraph_ids[i_zx],
                            forbid_coords=joint_clashes | forbid_other,
                            top_infinity=self._set_infinity_policy(u=self.u, v=self.v),
                        )
                        if alt_p == pre_alt_p:
                            break

                        if alt_p != []:
                            self.infinity_replace[i] = alt_p
                        else:
                            forbid_coords.update(new_clashes)
                            go_out = False
                if go_out is True:
                    return True

            else:
                # Check standard edges for second infinity
                if self.is_cross is False or self.v in self.t_pats:
                    extra_infinity_p = []
                    extra_infinity_p = get_infinity_p(
                        self.mgraph,
                        self.mgraph.infinity_subgraph,
                        mgraph_u_ids=[p[-1]] if self.is_cross is False else self.v_twins,
                        forbid_coords=forbid_coords | v_inf_coords_no_u,
                        top_infinity=self._set_infinity_policy(
                            u=(self.v if self.is_cross is False else None)
                        ),
                    )
                    if extra_infinity_p == []:
                        return False

                return True

    def check_u_infinity(self, p: list[int]) -> bool:
        """Check if source has enough paths to infinity."""
        # Prelims
        self.u_infinity_p, clashes = ([], set())

        # Skip for special blocks not requiring checks or if pre-existing infinity still valid
        if self._skip_check(u_or_v="u") is True:
            return True

        # Skip if pre-existing infinity still valid
        _, clashes = self._pre_existing_infinity_valid(p, u_or_v="u")

        # Flag if broken infinity is needed
        self.forbid_coords = set()
        if len(clashes) > 0:
            # Find alternative paths
            new_clashes = self.p_coords_no_u.copy()
            skip_ids = (
                tuple([*self.mgraph_u_ids, *self.v_twins])
                if self.is_cross
                else tuple(self.mgraph_u_ids)
            )
            self.forbid_coords = self.p_coords_no_u | self.mgraph.get_flat_infinity_coords(
                skip_ids=skip_ids
            )
            prev_p = None

            while len(new_clashes) > 0:
                # Find a path to any infinity point
                self.u_infinity_p = get_infinity_p(
                    self.mgraph,
                    self.mgraph.infinity_subgraph,
                    mgraph_u_ids=self.u_twins,
                    forbid_coords=self.forbid_coords,
                    top_infinity=self._set_infinity_policy(u=self.u),
                )
                if self.u_infinity_p in ([], prev_p):
                    u_infinity_p_wild_card = get_infinity_p(
                        self.mgraph,
                        self.mgraph.infinity_subgraph,
                        mgraph_u_ids=self.u_twins,
                        forbid_coords=self.p_coords_no_u,
                        top_infinity=self._set_infinity_policy(u=self.u),
                    )
                    wild_infinity_coords = self.mgraph.get_p_coords(u_infinity_p_wild_card[1:])
                    if u_infinity_p_wild_card == []:
                        return False
                    else:
                        # xyz
                        go_out = True
                        for i, coords in self.mgraph.infinity_coords.items():
                            if i in [*self.mgraph_u_ids, *self.mgraph_v_ids]:
                                continue
                            i_clashes = wild_infinity_coords & set(coords)
                            joint_clashes = self.p_coords_no_u | i_clashes
                            if len(i_clashes) > 0:
                                i_zx = self.to_zx_ids[i]
                                alt_p = get_infinity_p(
                                    self.mgraph,
                                    self.mgraph.infinity_subgraph,
                                    mgraph_u_ids=self.to_mgraph_ids[i_zx],
                                    forbid_coords=joint_clashes
                                    | self.mgraph.get_flat_infinity_coords(
                                        skip_ids=self.to_mgraph_ids[i_zx]
                                    ),
                                    top_infinity=self._set_infinity_policy(u=self.u, v=self.v),
                                )
                                if alt_p != []:
                                    self.infinity_replace[i] = alt_p
                                else:
                                    go_out = False
                    if go_out is True:
                        self.u_infinity_p = u_infinity_p_wild_card
                        return True
                    return False

                # Check for overlaps with other infinity paths
                prev_p = self.u_infinity_p
                new_clashes = self.mgraph.check_infinity_clashes(
                    self.u_infinity_p, u_ids=self.u_twins, v_ids=self.mgraph_v_ids
                )

                # Identify & try resolving conflicts if clashes exist
                if len(new_clashes) > 0:
                    _ = self.id_replace_conflict_infinity(
                        self.u_infinity_p,
                        forbid_coords=self.forbid_coords,
                        clashes=new_clashes,
                        rm_conflict_u_v="v",
                    )

        return True

    def promote_to_candidate(self, p: list[int]):
        """Promote a valid path to candidate if it clears checks against infinity paths."""
        if self.v_zx_type in ["O", "T", "XZ", "Y"] or self.v_infinity_p is not None:
            select_zx_trackers = (self.types, self.qubits, self.rows, self.t_pats)
            graph_pack = (self.nx_cycles, self.to_zx_ids, self.to_mgraph_ids)
            u_pack = (self.u, self.u_infinity_p, self.u_twins)
            v_pack = (self.v, self.v_infinity_p, self.v_twins)
            u_meta, v_meta = pack_iter_meta(
                self.mgraph, p, graph_pack, u_pack, v_pack, select_zx_trackers
            )

            candidate_path = CandidatePath(
                path=p,
                u_meta=u_meta,
                v_meta=v_meta,
                infinity_replace=self.infinity_replace,
                weights={
                    "path_len_weight": self._kwargs["path_len_weight"],
                    "broken_beams_weight": self._kwargs["broken_beams_weight"],
                    "zx_stretch": self._kwargs["zx_stretch"],
                    "gravity": self._kwargs["gravity"],
                },
            )
            self.infinity_replace = {}
            self.candidates.append(candidate_path)
            return True

        # Return failure otherwise
        return False

    def pick_winner(self):
        """Pick a winner from the primary list of candidate paths."""
        if self.candidates:
            self.winner_p = max(self.candidates)
            if len(self.winner_p.infinity_replace) > 0:
                for i, p in self.winner_p.infinity_replace.items():
                    self.mgraph.infinity_coords[i] = [self.mgraph.g.nodes[i]["coords"] for i in p]
            return True
        return False

    def add_winner_p(self):
        """Add winner path to MGRAPH."""
        # Update base ZX graph nodes
        self.update_base_graph(u=self.u)
        self.winner_paths[(self.u, self.v)] = self.winner_p

        # Update MGRAPH
        if self.winner_p.u_meta["infinity_p"] != [-1]:
            base_twin_id = self.to_mgraph_ids[self.u][0]
            self.mgraph.add_to_infinity_coords(base_twin_id, self.winner_p.u_meta["infinity_p"])
        if self.winner_p.v_meta["infinity_p"] != [-1]:
            if self.v in self.to_mgraph_ids:
                base_twin_id = self.to_mgraph_ids[self.v][0]
            else:
                raise ValueError("self.v not in bgraph_to_mgraph_ids. SHOULD NOT HAVE HAPPENED!")
            self.mgraph.add_to_infinity_coords(base_twin_id, self.winner_p.v_meta["infinity_p"])

        for i in self.winner_p.path:
            # Update tracker for max. taken Z coordinate
            self.max_z = max(self.max_z, self.mgraph.g.nodes(data="coords")[i][-1])

            # Reduce number of pending for source node
            if i == self.winner_p.path[0]:
                self.to_zx_ids[i] = self.u
                if i not in self.to_mgraph_ids[self.u]:
                    self.to_mgraph_ids[self.u].append(i)

            # Update all nodes in path for any block that is not the source
            else:
                # Set edge to prior as taken
                prev_id = self.winner_p.path[self.winner_p.path.index(i) - 1]
                self.mgraph.g.edges[prev_id, i]["taken"] = True

                # Add block/coordinate to taken trackers
                self.mgraph.add_to_taken(i)

                # Update target node
                if i == self.winner_p.path[-1]:
                    # Update MGRAPH node & remove other blocks at coords
                    self.mgraph.update_node(
                        i,
                        taken=True,
                        zx_id=self.v,
                        rm_others_at_coords=True,
                        rm_below=3 if self.v_zx_type == "T" else 0,
                    )

                    # Exchange ZX block across base graph and MGRAPH if applicable
                    if self.v_zx_type in ["O", "T", "XZ", "Y"]:
                        if self.v_zx_type in ["O", "Y", "T"]:
                            fulfill_kinds = self.v_zx_block.get_fulfillment_kinds
                        else:
                            ref_neigh_id = self.winner_p.path[-2]
                            ref_kind = self.mgraph.g.nodes[ref_neigh_id]["zx_block"].kind
                            fulfill_kinds = [ref_kind[:2] + "*"]

                        new_block = self.mgraph.block_registry.get_create(kind=fulfill_kinds[0])
                        self.mgraph.g.nodes[i]["zx_block"] = new_block
                        self.base_graph.nodes[self.v]["zx_block"] = new_block
                else:
                    # Update MGRAPH node as taken & remove other blocks at coords
                    self.mgraph.update_node(i, taken=True, rm_others_at_coords=True)

    def update_base_graph(
        self, u: int, u_mgraph_ids: list[int] | None = None, u_pending_adj: int = -1
    ):
        """Update base ZX graph nodes."""
        # Source
        for i in u_mgraph_ids if u_mgraph_ids is not None else self.winner_p.u_meta["twins"]:
            if i not in self.to_mgraph_ids[u]:
                self.to_mgraph_ids[u].append(i)
            self.to_zx_ids[i] = u
        if u_pending_adj != 0:
            self.pending[u] += u_pending_adj

        # Target
        if self.v is not None:
            if self.winner_p.v_meta["twins"] is not None:
                for i in self.winner_p.v_meta["twins"]:
                    if i not in self.to_mgraph_ids[self.v]:
                        self.to_mgraph_ids[self.v].append(i)
                    self.to_zx_ids[i] = self.v
            self.pending[self.v] -= 1

        # IDs to completed set as applicable
        self.complete_ids.add(u)
        if self.v is not None:
            self.complete_ids.add(self.v)
            self.complete_edges.add((u, self.v))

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
            _, self.t_iter = datetime_manager(t_1=self.t_1_iter)
            raise ValueError(f"ERROR. Max distance: {self.u}->{self.v}. Duration: {self.t_iter}\n")
        self.d += 1

    def id_replace_conflict_infinity(
        self,
        p: list[int],
        forbid_coords: set[StandardCoord] = set(),
        clashes: set[StandardCoord] = set(),
        skip_ids: set[int] = set(),
        include_alt_path: bool = True,
        rm_conflict_u_v: str = "",
    ):
        """Identify and replace the specific source of a conflict between a path and infinity paths."""
        # Identify the conflicting infinity
        conflict_id, alt_path = id_conflict_infinity(
            self.mgraph,
            self.mgraph.infinity_subgraph,
            p,
            self.to_zx_ids,
            self.to_mgraph_ids,
            forbid_coords=forbid_coords,
            pre_existing_clashes=clashes,
            skip_ids=skip_ids,
            include_alt_path=include_alt_path,
            inputs=self.inputs,
        )

        # Replace infinity path for conflicting ID if path is possible
        if conflict_id is not None and len(alt_path) > 1:
            # OPTIONAL. Delete pre-existing u or v infinity if alt_path clashes against them
            # Note. Block runs only if method is called prior to checking infinity coords for u and v
            #   if u and v are possible for a given path, they'll be replaced later in the process.
            if "u" in rm_conflict_u_v or "v" in rm_conflict_u_v:
                alt_path_coords = self.mgraph.get_p_coords(alt_path)
                if "u" in rm_conflict_u_v:
                    u_clashes = (
                        set(self.mgraph.infinity_coords[self.mgraph_u_ids[0]]) & alt_path_coords
                    )
                    if u_clashes:
                        alt_u_infinity_p = get_infinity_p(
                            self.mgraph,
                            self.mgraph.infinity_subgraph,
                            mgraph_u_ids=self.u_twins,
                            forbid_coords=self.forbid_coords
                            | u_clashes
                            | self.mgraph.get_flat_infinity_coords(
                                skip_ids=tuple(self.mgraph_u_ids)
                            )
                            | self.p_coords_no_u,
                            top_infinity=False,
                        )
                        if alt_u_infinity_p != []:
                            self.mgraph.infinity_coords[self.mgraph_u_ids[0]] = [
                                self.mgraph.g.nodes[i]["coords"] for i in alt_u_infinity_p
                            ]

                        if alt_u_infinity_p == []:
                            return False
                if "v" in rm_conflict_u_v:
                    v_clashes = (
                        set(self.mgraph.infinity_coords[self.mgraph_v_ids[0]]) & alt_path_coords
                    )
                    if v_clashes:
                        del self.mgraph.infinity_coords[self.mgraph_v_ids[0]]

            new_clashes = replace_conflict_infinity(
                self.mgraph,
                p,
                conflict_id,
                alt_path,
                mgraph_u_ids=self.mgraph_u_ids,
                mgraph_v_ids=self.mgraph_v_ids,
            )

            # Reject if replacement infinity creates other conflicts
            if len(new_clashes) > 0:
                self.forbid_coords.update(clashes)
                return False

            # Approve if no conflicts found for replacement infinity
            return True

        # Reject if no alternative infinity is available
        self.forbid_coords.update(clashes)
        return False

    def create_bgraph(self, is_final_vis=True, iter_fail=False, verbose: bool = True) -> BlockGraph:
        """Create a BGRAPH at any arbitrary point of build."""
        vis_data = {
            "base_graph": self.base_graph,
            "to_zx_ids": self.to_zx_ids,
            "complete_edges": self.complete_edges,
            "qubits": self.qubits,
            "rows": self.rows,
            "phases": self.phases,
            "curr_edge_ids": self.winner_p.path if self.winner_p is not None else [],
            "is_cross": self.is_cross,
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
        self.ids, self.qubits, self.rows = get_trackers_foundation(self.aug_zx, self.base_graph)
        self.inputs, self.outputs, self.phases = get_trackers_i_o_phases(self.aug_zx)
        self.types, self.degrees, self.pending, self.e_types = get_trackers_adjust(self.base_graph)

        # ID correlations
        self.base_graph_twins, self.to_mgraph_ids = get_trackers_derivative(self.ids)
        self.to_zx_ids, self.forbidden_ids = get_trackers_derivative_empty()
        self.s_gates, self.s_pats, self.y_blocks = get_trackers_s_gates(self.phases)
        self.t_gates, self.t_pats, self.msc_blocks, self.conditionals = get_trackers_t_gates(
            self.phases
        )

        # BFS management
        self.is_hdm, self.is_cross, self.max_z, self.pre, self.post = get_trackers_bfs()
        self.winner_p, self.complete_ids, self.complete_edges, self.winner_paths = (
            get_trackers_bfs_completion()
        )

    def _prep_max_legs_per_spider(self):
        """Ensure all spiders in the input ZX graph have at most four edges."""
        self.new_twin_ids = max_edge_enforce(
            self.base_graph, self.block_registry, self.aug_zx, self.types
        )
        if self.new_twin_ids != {}:
            self._update_trackers(update_duplicates=True)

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
                self.s_pats,
                self.y_blocks,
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
                self.t_pats,
                self.msc_blocks,
                self.conditionals,
                self.pre,
            )

        # Add time dependencies
        if self.t_gates:
            try:
                self._prep_predecessors()
            except Exception as e:
                logger.warning("Error calculating time dependencies: %s", e)

        # Update trackers to reflect changes
        self._update_trackers()

    def _prep_predecessors(self):
        """Build a dictionary of cubes with PREDECESSORs."""
        # Wipe clean any pre-existent predecessors dependencies
        self.pre = {}

        # Build PREDECESSORS dictionary if Pauli webs are available
        if self.aug_zx.order and self.aug_zx.zwebs and self.aug_zx.xwebs:
            for t_gate_id in self.order:
                if t_gate_id in (*self.xwebs, *self.zwebs):
                    if t_gate_id in self.xwebs:  # Add IDs in path of X webs
                        self.pre[self.conditionals[t_gate_id]].update(
                            chain.from_iterable(self.xwebs[t_gate_id].half_edges())
                        )
                    if t_gate_id in self.zwebs:  # Add IDs in path of Z webs
                        self.pre[self.conditionals[t_gate_id]].update(
                            chain.from_iterable(self.zwebs[t_gate_id].half_edges())
                        )

            # Build inverse SUCCESSOR dependencies
            self._prep_successors()

    def _prep_successors(self):
        """Build a dictionary containing any cubes with SUCCESORs."""
        if self.pre:
            for k, predecessors in self.pre.items():
                for predecessor in predecessors:
                    if predecessor in self.post:
                        self.post[predecessor].update([k])
                    else:
                        self.post[predecessor] = set([k])

    def _prep_first(self):
        """Prefill first ID, kind, and coords."""
        logger.info("├── Placing 1st block.")

        # ID
        self.first_id, self.all_first_ids = pick_first_id(
            self.base_graph,
            self._kwargs["first_id_strategy"],
            self.qubits,
            self.rows,
            self.inputs,
            s_gates=self.s_gates,
            t_gates=self.t_gates,
            override=self._kwargs["first_cube"][0],
        )
        logger.info("│   └── 1st ID/IDs: %s, %s.", self.first_id, self.all_first_ids)

        # Kind
        self.first_kind, self.all_first_kinds = pick_first_kind(
            self.base_graph, self.all_first_ids, override=self._kwargs["first_cube"][1]
        )
        logger.info("│   └── 1st kind/kinds: %s, %s.", self.first_kind, self.all_first_kinds)

        # Coords
        self.first_coords = pick_first_coords(self.mgraph.bounds.x, self.mgraph.bounds.x)
        logger.info("│   └── 1st coords: %s.", self.first_coords)

    def _prep_queue(self):
        """Define the graph traversing order (queue)."""
        self.nx_cycles = get_nx_cycles(
            self.base_graph, self.first_id, self._kwargs["graph_traverse_mode"]
        )
        self.queue = queue_precalc(
            self.base_graph,
            self.first_id,
            self.rows,
            self.qubits,
            self.inputs,
            self.outputs,
            self._kwargs["graph_traverse_mode"],
            other_first_ids=self.all_first_ids,
            s_pats=self.s_pats,
            t_pats=self.t_pats,
            nx_cycles=self.nx_cycles,
            priority_ports=self._kwargs["priority_ports"],
        )
        logger.info("├── Pre-generating queue.")
        logger.info("│   └── Queue (length): %s", len(self.queue))

    def _set_infinity_policy(self, u: int | None = None, v: int | None = None) -> bool:
        if v is not None:
            if self.v in self.inputs:
                return False
            if self.v in self.t_pats and self.mgraph.g.nodes[v]["coords"][-1] != 0:
                return False
            if self._kwargs["enforce_io"] is False:
                if v in self.base_graph or v in self.to_zx_ids:
                    if self.pending[self.v] <= 2 and self.is_cross is False:
                        last_ids = [
                            i
                            for i in self.base_graph.neighbors(
                                v if v in self.base_graph else self.to_zx_ids[v]
                            )
                            if i not in self.complete_ids and i != self.u
                        ]
                        if len(last_ids) == 1:
                            last_neigh_id = last_ids[0]
                            if self.base_graph.nodes[last_neigh_id]["zx_block"].zx_type == "O":
                                return False

        if u is not None:
            if u in self.inputs:
                return False
            if self._kwargs["enforce_io"] is False:
                if u in self.to_zx_ids or u in self.base_graph:
                    if self.pending[u] <= 2 and self.is_cross is False:
                        last_ids = [
                            i
                            for i in self.base_graph.neighbors(
                                u if u in self.base_graph else self.to_zx_ids[u]
                            )
                            if i not in self.complete_ids and i != self.v
                        ]
                        if len(last_ids) == 1:
                            last_neigh_id = last_ids[0]
                            if self.base_graph.nodes[last_neigh_id]["zx_block"].zx_type == "O":
                                return False
        return True

    def _update_trackers(self, update_duplicates: bool = False):
        """Update ID trackers to match changes in input graph."""
        # Default
        self.ids = set(self.base_graph.nodes())
        self.types = {k: zx_block.zx_type for k, zx_block in self.base_graph.nodes(data="zx_block")}
        self.degrees = {k: self.base_graph.degree(k) for k in self.base_graph.nodes()}
        self.e_types = {(u, v): attrs["e_type"] for u, v, attrs in self.base_graph.edges(data=True)}
        self.pending = self.degrees.copy()

        # Introduce any new IDs into BGRAPH to MGRAPH ID correlations
        for k in self.ids:
            if k in self.to_mgraph_ids:
                continue
            else:
                self.to_mgraph_ids[k] = []

        # Twins if applicable
        if update_duplicates:
            for k, new_twins in self.new_twin_ids.items():
                if k in self.base_graph_twins:
                    self.base_graph_twins[k].extend(list(new_twins))
                else:
                    self.base_graph_twins[k] = list(new_twins)
                for i, twin_id in enumerate(new_twins):
                    self.qubits[twin_id] = self.aug_zx.qubits[k] + (0.3 * (i + 1))
                    self.rows[twin_id] = self.aug_zx.rows[k] + (0.3 * (i + 1))
                    self.phases[twin_id] = 0

    def _purge_infinity_coords(self):
        """Clean infinity coords from entries no longer needed."""
        rm_ids = {
            i
            for i in self.base_graph.nodes
            if (i not in self.inputs and i not in self.outputs and self.pending[i] <= 0)
        }
        mgraph_rm_ids = set()
        [mgraph_rm_ids.update(self.to_mgraph_ids[i]) for i in rm_ids]

        self.mgraph.purge_infinity_coords(mgraph_rm_ids)

    def _check_replace_infinities(self):
        """Check for infinity paths that need replacement and replace."""
        # Determine if there are conflicts
        rm_ids, rm_coords = (set(), set())
        for i, p in self.mgraph.infinity_coords.items():
            bgraph_id = self.to_zx_ids[i]
            mgraph_ids = self.to_mgraph_ids[bgraph_id]
            exempt_coords = {self.mgraph.g.nodes[i]["coords"] for i in mgraph_ids}

            taken_coords_pruned = self.mgraph.taken_coords - exempt_coords
            for coord in p:
                if coord in taken_coords_pruned:
                    rm_ids.add(i)
                    rm_coords.add(coord)

        for i in rm_ids:
            # Link to BGRAPH ID
            bgraph_id = self.to_zx_ids[i]

            # Remove current source from coordinates to check for clashes
            u_coords: StandardCoord = self.mgraph.g.nodes[i]["coords"]
            rm_coords_cc = rm_coords.copy()
            rm_coords_cc.discard(u_coords)

            # Try getting a path that avoids conflict coordinates
            infinity_path_ids = []
            new_clashes = set(rm_coords_cc)
            forbid_coords = set(rm_coords_cc)
            while new_clashes:
                # Find a path to any infinity point
                infinity_path_ids = get_infinity_p(
                    self.mgraph,
                    self.mgraph.infinity_subgraph,
                    mgraph_u_ids=[i],
                    forbid_coords=forbid_coords,
                    top_infinity=self._set_infinity_policy(u=bgraph_id),
                )

                # Check for overlaps with other infinity paths
                new_clashes = self.mgraph.check_infinity_clashes(infinity_path_ids, u_ids=[i])
                if new_clashes:
                    forbid_coords.update(new_clashes)
                else:
                    self.mgraph.add_to_infinity_coords(i, infinity_path_ids)

    def _skip_check(self, u_or_v: str = "u") -> bool:
        """Skip checks if non-applicable."""
        # Skip if only one completion left
        if self.pending[self.u if u_or_v == "u" else self.v] <= 1:
            if u_or_v == "u":
                return True
            if u_or_v == "v" and (self._kwargs["enforce_io"] is False or self.v_zx_type != "O"):
                return True

        # Skip if target is Y or XZ (conditional)
        if self.v_zx_type in ["Y", "XZ"] or (
            self.v_zx_type == "O" and self._kwargs["enforce_io"] is False
        ):
            if self.v_zx_type == "O":
                if u_or_v == "v":
                    return True
            else:
                return True

        return False

    def _pre_existing_infinity_valid(self, p: list[int], u_or_v: str) -> bool:
        """Determine if pre-existing infinity is valid or establish clashes."""
        clashes = set()
        for i in self.mgraph_u_ids if u_or_v == "u" else set([p[-1], *self.mgraph_v_ids]):
            if i in self.mgraph.infinity_coords:
                try:
                    p_coords_set = self.p_coords_no_u if u_or_v == "u" else self.p_coords_no_v
                    infinity_coords_set = set(
                        self.mgraph.infinity_coords[i]
                        if u_or_v == "u"
                        else self.mgraph.infinity_coords[p[-1]]
                    )
                    new_clashes = p_coords_set & infinity_coords_set
                    if len(new_clashes) == 0:
                        if u_or_v == "u":
                            self.u_infinity_p = [-1]
                        else:
                            self.v_infinity_p = [-1]
                        return True, clashes
                    else:
                        clashes.update(new_clashes)
                except KeyError:
                    pass

        return False, clashes

    def _scan_for_twins(self, p: list[int]) -> tuple[list[int], list[int]]:
        """Scan for twins arising naturally as part of a path."""

        # Each end is returned as twin by default
        self.u_twins, self.v_twins = ([*self.mgraph_u_ids, p[0]], [*self.mgraph_v_ids, p[-1]])

        # Quick exit if path has no intermediate IDs
        if len(p) <= 2:
            return

        # Exhaust u_twins in path unless edge is cross
        if self.u_infinity_p != [-1] or self.is_cross:
            forbid_coords = self.p_coords_no_u | self.mgraph.get_flat_infinity_coords(
                skip_ids=tuple([self.mgraph_u_ids])
            )

            for idx, i in enumerate(p[1:-1]):
                if self.mgraph.g[p[idx]][i]["e_type"] == "HADAMARD":
                    break
                if self.mgraph.g.nodes[i]["zx_block"].zx_type == self.u_zx_type:
                    if i not in self.u_twins:
                        self.u_twins.append(i)

                        if self.is_cross:
                            self.u_infinity_p = get_infinity_p(
                                self.mgraph,
                                self.mgraph.infinity_subgraph,
                                mgraph_u_ids=[i],
                                forbid_coords=forbid_coords,
                                top_infinity=self._set_infinity_policy(u=self.u),
                            )
                            if self.u_infinity_p != []:
                                break

        # Add v_twins for rest of path
        if self.v_infinity_p != [-1]:
            for idx, i in enumerate(p[1:-1][::-1]):
                if self.mgraph.g[p[::-1][idx]][i]["e_type"] == "HADAMARD":
                    break
                if self.mgraph.g.nodes[i]["zx_block"].zx_type == self.v_zx_type:
                    if p.index(i) > p.index(self.u_twins[-1]):
                        self.v_twins.append(i)

    def _check_need_u_twins(self) -> list[int]:
        """Check if any open cubes need twins."""
        if self.is_cross and self.is_hdm:
            # Get all infinity coords currently in place
            forbid_coords = self.mgraph.get_flat_infinity_coords()
            pending = self.pending[self.u]
            if pending is not None and pending > 1:
                second_infinity = get_infinity_p(
                    self.mgraph,
                    self.mgraph.infinity_subgraph,
                    self.mgraph_u_ids,
                    forbid_coords=forbid_coords,
                    top_infinity=self._set_infinity_policy(u=self.u),
                )
                if second_infinity == []:
                    return True
        return False

    def _create_u_twin(self):
        """Create a twin for any arbitrary node."""
        # Update user

        # Get acceptable targets for twin
        valid_twin_ids = self.mgraph.get_ids_by_type(self.u_zx_block.zx_type)

        # Get list of infinity coords and remove coords of current
        forbid_coords_for_twin = (
            self.mgraph.get_flat_infinity_coords(skip_ids=self.mgraph_u_ids)
            | self.mgraph.taken_coords
        )

        # Get a path to a valid twin
        for d in range(1, 6):
            # Get all paths
            paths = multi_source_dijkstra_path(
                self.mgraph.infinity_subgraph,
                sources=self.mgraph_u_ids,
                target_ids=valid_twin_ids,
                target_zx_type=self.u_zx_type,
                cutoff=d,
                node_coords=nx.get_node_attributes(self.mgraph.infinity_subgraph, "coords"),
                forbid_coords=forbid_coords_for_twin,
                hdm=False,
            )
            valid_twin_paths = {k: v for k, v in paths.items() if v[-1] in valid_twin_ids}

            # Examine each valid paths for clashes
            twin_created, twin_infinity_p = (False, [])
            for twin_p in valid_twin_paths.values():
                # Add path to forbidden coords
                forbid_coords = forbid_coords_for_twin | self.mgraph.get_p_coords(twin_p[:-1])

                # Find an infinity path for tentative target
                last_p = []
                while True:
                    twin_infinity_p = get_infinity_p(
                        self.mgraph,
                        self.mgraph.infinity_subgraph,
                        mgraph_u_ids=[twin_p[-1]],
                        forbid_coords=forbid_coords,
                        top_infinity=self._set_infinity_policy(u=self.u),
                    )

                    if twin_infinity_p in ([], last_p):
                        break
                    last_p = twin_infinity_p

                    # Check for overlaps with other infinity paths
                    new_clashes = self.mgraph.check_infinity_clashes(
                        twin_infinity_p, u_ids=self.mgraph_u_ids
                    )

                    # Update forbidden coords if path clashes exist
                    if new_clashes:
                        forbid_coords.update(new_clashes)
                    else:
                        # Checkfor second infinity
                        second_infinity = get_infinity_p(
                            self.mgraph,
                            self.mgraph.infinity_subgraph,
                            mgraph_u_ids=[twin_p[-1]],
                            forbid_coords=(
                                forbid_coords | self.mgraph.get_p_coords(twin_infinity_p[1:])
                            ),
                            top_infinity=self._set_infinity_policy(u=self.u),
                        )
                        if second_infinity == []:
                            break

                        # Accept if we make it all the way here
                        for c, idx in enumerate(twin_p):
                            if idx != twin_p[0]:
                                self.mgraph.g.edges[twin_p[c - 1], twin_p[c]]["taken"] = True
                            self.mgraph.update_node(idx, taken=True)
                            self.mgraph.add_to_taken(idx)
                            x, y, z = self.mgraph.g.nodes[idx]["coords"]
                            self.mgraph.rm_by_coords((x, y, z), skip_ids=set([idx]))
                        self.to_mgraph_ids[self.u].append(twin_p[-1])
                        self.to_zx_ids[twin_p[-1]] = self.u
                        self.mgraph.g.nodes[twin_p[-1]]["zx_id"] = self.u
                        self.mgraph.infinity_coords[self.mgraph_u_ids[0]] = (
                            self.mgraph.get_p_coords(twin_infinity_p)
                        )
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
        self.mgraph.update_primary_subgraph(
            self.u, self.v, self.to_mgraph_ids, include_hadamards=self.is_hdm
        )
        self.mgraph.update_infinity_subgraph()
