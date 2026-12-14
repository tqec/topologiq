"""`MetaGraph` creation and management.

This file contains classes and methods that create lattice surgery primitives
and topologically-correct 3D paths in between them given (x, y, z) bounds.
The process is designed so that path-creation is exhaustive: a `MetaGraph`
is a high-level digital twin of the space of logical possibilities
inside a given chip for a given error correction code.

Usage:
    Call the main `MetaGraph` class programmatically from a separate script.

"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import networkx as nx
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from topologiq.core.blocks import ZXBlock, ZXBlockRegistry
from topologiq.utils.classes import StandardCoord
from topologiq.utils.file import (
    check_mgraph_in_store,
    retrieve_mgraph_from_store,
    save_mgraph_to_store,
)
from topologiq.utils.time import datetime_manager

##########
# LOGGER #
##########
logger = logging.getLogger(__name__)


########################
# LEAN MGRAPH REGISTRY #
########################
class MetaGraphManager:
    """Manager to create or retrieve MetaGraphs."""

    def __init__(
        self, num_patch_x: int, num_patch_y: int, num_patch_z: int, force_gen: bool = False
    ):
        """Initialise MGRAPH manager with a single MGRAPH instance."""

        # Start timer
        self.t_1, self.duration = datetime_manager()

        # Update user
        logger.info("INITIALISING MGRAPH.")
        logger.info("├── %s-by-%s patches, by-%s rounds.", num_patch_x, num_patch_y, num_patch_z)

        # Init foundational atributes
        self.num_patch_x = num_patch_x
        self.num_patch_y = num_patch_y
        self.num_patch_z = num_patch_z
        self.force_gen = force_gen

        # MGRAPH
        self.get_create()

        # End timer
        _, self.duration = datetime_manager(t_1=self.t_1)

        # Update user
        logger.info("├── %s.", self.mgraph.g)
        logger.info("└─ %ss.\n", self.duration)

    def get_create(self):
        """Retrieve an existing MetaGraph or create a new one."""
        # Retrieve from store if available
        if self.force_gen is False:
            if check_mgraph_in_store(self.num_patch_x, self.num_patch_y, self.num_patch_z) is True:
                self.mgraph = retrieve_mgraph_from_store(
                    self.num_patch_x, self.num_patch_y, self.num_patch_z
                )
                return

        # Create if not available from store or generation is explicitly requested
        self.mgraph = MetaGraph(
            num_patch_x=self.num_patch_x, num_patch_y=self.num_patch_y, num_patch_z=self.num_patch_z
        )


########################
# PRIMARY MGRAPH CLASS #
########################
class MetaGraph:
    """NX graph with valid X/Z path combinations within given `GraphBounds`.

    Note. The `MetaGraph` respects topological rules defined externally in `./blocks.py`,
    which are specific to the surface code. It might be possible to extend the `MetaGraph`
    to other error correction codes by changing the blocks this class relies upon.

    """

    def __init__(self, num_patch_x: int, num_patch_y: int, num_patch_z: int):
        """Initialise with empty NX graph."""
        # Init foundational attributes
        self.g = nx.Graph()
        self.bounds = GraphBounds(x=num_patch_x - 1, y=num_patch_y - 1, z=2)
        self.src_coords: StandardCoord = (0, 0, 0)

        # Initialise `ZXBlock` registry
        self.block_registry = ZXBlockRegistry()
        self.src_blocks = [
            self.block_registry.get_create(kind=kind) for kind in self.block_registry.all_kinds
        ]

        # Create a bunch of trackers
        self.taken_ids: set[int] = set()
        self.taken_ids_extended: set[int] = set()
        self.taken_coords: set[StandardCoord] = set()
        self.taken_coords_by_axis: dict[str, set[int]] = {
            "x": set(),
            "y": set(),
            "z": set(),
        }
        self.max_id, self.nxt_id, self.max_z = (0, 0, 0)
        self.highest_block_z = 0
        self.block_coords: dict[tuple[StandardCoord, set[int]]] = {}
        self.simple_edges: set[tuple[int, int]] = set()
        self.infinity_coords: dict[int, list[StandardCoord]] = {}
        self.infinity_coords_bottom: dict[int, list[StandardCoord]] = {}
        self.infinity_ids_top: set[int] = set()
        self.infinity_ids_bottom: set[int] = set()
        self.top_ids: set[int] = set()
        self.bottom_ids: set[int] = set()

        # Populate NX graph
        self.node_maker()
        self.edge_maker()
        self.graph_prune()

        # Define infinity
        self.define_infinity()

        # Extract SIMPLE edges into a list of their own
        self.update_simple_edges()

        # Keep a template MGRAPH (used for enlarging MGRAPH)
        self.create_expansion_template()

        # Increase height of MGRAPH until target Z is reached
        while self.bounds.z < num_patch_z:
            self.expand_mgraph()

        # Save to permanent memory for repeat usage
        save_mgraph_to_store(self, num_patch_x, num_patch_y, num_patch_z)

    def node_maker(self):
        """Fill graph with all possible nodes in all possible coordinates."""

        # Initialise coordinate grid
        mp_grid = np.mgrid[
            0 : self.bounds.x + 1,
            0 : self.bounds.y + 1,
            0 : self.bounds.z,
        ]
        self.coord_grid = mp_grid.T.reshape(-1, 3)

        # Loop over possible coords
        for coords in self.coord_grid:
            # On each coord, loop over all possible blocks
            for zx_block in self.src_blocks:
                # Extract coords into individual axes
                x, y, z = coords.tolist()

                # Add to trackers
                if (x, y, z) in self.block_coords:
                    self.block_coords[(x, y, z)].add(self.nxt_id)
                else:
                    self.block_coords[(x, y, z)] = set([self.nxt_id])

                # Add node at coordinates
                self.g.add_node(
                    self.nxt_id,
                    zx_id=None,
                    zx_block=zx_block,
                    coords=(x, y, z),
                    taken=False,
                )
                self.nxt_id += 1
        self.max_id = max(self.g.nodes)
        self.max_z = self.g.nodes[self.max_id]["coords"][2]

    def edge_maker(self, connect_id: int | None = None):
        """Connect nodes in graph where connections are possible.

        Args:
            connect_id (optional): Add edges to a specific node (rather than to all nodes).

        """
        if connect_id is not None:
            u_block = self.g.nodes[connect_id]["zx_block"]
            u_coords = self.g.nodes[connect_id]["coords"]
            self.connect_to_adjacent(connect_id, u_block, u_coords)
        else:
            for u, attrs in self.g.nodes(data=True):
                u_block = attrs["zx_block"]
                u_coords = attrs["coords"]
                self.connect_to_adjacent(u, u_block, u_coords)
                if u_coords[2] == self.bounds.z - 1:
                    self.top_ids.add(u)

    def define_infinity(self):
        """Define the IDs of the nodes with highest Z-coords."""

        # Find a reasonably high point above all taken coordinates
        inf_z = self.bounds.z - 1

        # Build set containing all cubes at max Z coord
        infinity: set[StandardCoord] = {
            (x, y, inf_z) for x in range(0, self.bounds.x + 1) for y in range(0, self.bounds.y + 1)
        }
        self.infinity_ids_top: set[int] = {
            i for coords in infinity for i in self.block_coords[coords]
        }

        # Build set containing all cubes at min Z coord
        infinity: set[StandardCoord] = {
            (x, y, 0) for x in range(0, self.bounds.x + 1) for y in range(0, self.bounds.y + 1)
        }
        self.infinity_ids_bottom: set[int] = {
            i for coords in infinity for i in self.block_coords[coords]
        }

    def create_expansion_template(self):
        """Create a copy of the original MGRAPH."""
        self.expansion_template = self.g.copy()
        self.expansion_template_height = self.bounds.z

    def expand_mgraph(self, extend_paths: bool = True):
        """Expand MGRAPH."""
        # Extract template into an expansion NX graph
        expansion_mgraph = self.expansion_template.copy()

        # Relabel IDs to avoid conflicts with primary MGRAPH
        self.nxt_id = self.max_id + 1
        relabel_map = {i: self.nxt_id + c for c, i in enumerate(self.g.nodes)}
        expansion_mgraph = nx.relabel_nodes(expansion_mgraph, relabel_map)
        self.max_id = max(expansion_mgraph.nodes)

        # Relabel expansion graph coordinates
        for i in expansion_mgraph.nodes:
            # Extract coords
            x, y, z = expansion_mgraph.nodes[i]["coords"]

            # Track bottom ids
            if z == 0:
                self.bottom_ids.add(i)

            # Add to coords trackers
            if (x, y, z + self.bounds.z) in self.block_coords:
                self.block_coords[(x, y, z + self.bounds.z)].add(i)
            else:
                self.block_coords[(x, y, z + self.bounds.z)] = set([i])

            # Reposition
            expansion_mgraph.nodes[i]["coords"] = (x, y, z + self.bounds.z)

        # Join expansion template into primary MGRAPH
        self.g = nx.compose(self.g, expansion_mgraph)

        # Connect top of original MGRAPH with bottom of expansion MGRAPH
        for i in self.top_ids:
            u_block = self.g.nodes[i]["zx_block"]
            u_coords = self.g.nodes[i]["coords"]
            self.connect_to_adjacent(i, u_block, u_coords, only_up=True)

        # Update the upper bound on Z-axis
        self.bounds.z += self.expansion_template_height

        # Update top nodes
        self.max_z = self.bounds.z - 1
        self.top_ids = {i for i, c in expansion_mgraph.nodes(data="coords") if c[2] == self.max_z}
        self.define_infinity()

        # Extend infinity paths
        if extend_paths is True:
            self.extend_infinity_paths()

    def extend_infinity_paths(self, flush_up: bool = False):
        """Extend infinity paths to cover all time."""
        for k, v in self.infinity_coords.items():
            if v == []:
                continue
            last_x, last_y, last_z = v[-1]
            for i in list(range(last_z + 1, self.max_z)):
                self.infinity_coords[k].append((last_x, last_y, i))

    def update_simple_edges(self):
        """Get a list of edge pairs containing no Hadamard edges."""
        self.simple_edges = {(u, v) for u, v, ty in self.g.edges(data="e_type") if ty == "SIMPLE"}

    def update_primary_subgraph(
        self,
        u: int | None,
        v: int | None,
        zx_to_mgraph_ids: dict[int, list[int]],
        include_hadamards: bool = False,
    ):
        """Reduce search space to an applicable MGRAPH subgraph."""
        # Remove taken IDs from IDs to subgraph from
        subgraph_ids = self.g.nodes - self.taken_ids

        # Remove source and target if applicable
        if u is not None:
            [subgraph_ids.add(i) for i in zx_to_mgraph_ids[u]]
        if v is not None:
            [subgraph_ids.add(i) for i in zx_to_mgraph_ids[v]]

        # Get a subgraph without the removed IDs
        first_subgraph = self.g.subgraph(subgraph_ids)

        # Return in full if edge is Hadamard
        if include_hadamards:
            self.subgraph = first_subgraph
        # Reduce further if edge is not Hadamard
        else:
            unfrozen_first_subgraph = nx.Graph(first_subgraph)
            self.subgraph = unfrozen_first_subgraph.edge_subgraph(self.simple_edges)

    def update_infinity_subgraph(self):
        """Update the subgraph used to search for infinity paths."""
        self.infinity_subgraph = nx.Graph(self.g.edge_subgraph([e for e in self.simple_edges]))

    def connect_to_adjacent(
        self, u: int, u_block: ZXBlock, u_coords: StandardCoord, only_up: bool = False
    ):
        """Connect a single (source) node to applicable adjacent nodese."""

        # Extract coords
        u_x, u_y, u_z = u_coords

        # Get move vectors for source block
        u_move_vectors = u_block.get_move_vectors

        # Loop over all move vectors
        for move_vector in u_move_vectors:
            if only_up is True and move_vector[2] != 1:
                continue

            # Determine target coordinates
            move_x, move_y, move_z = move_vector
            v_coords = (u_x + move_x, u_y + move_y, u_z + move_z)

            # Skip iteration if target would be out of bounds (no nodes to be found)
            if v_coords[0] < 0 or v_coords[1] < 0 or v_coords[2] < 0:
                continue
            elif (
                v_coords[0] > self.bounds.x
                or v_coords[1] > self.bounds.y
                or v_coords[2] > self.bounds.z
            ):
                continue

            # Get next possible kinds with and without Hadamard
            nxt_blocks = u_block.nxt_kinds(move_vector)
            nxt_blocks_w_hadamard = u_block.nxt_kinds(move_vector, is_hadamard=True)
            nxt_kinds = [b.kind for b in nxt_blocks]
            nxt_kinds_w_hadamard = [b.kind for b in nxt_blocks_w_hadamard]

            # Skip connectivity check if adjacent coordinate is not in graph
            if v_coords not in self.block_coords:
                continue

            # Check connectivity vis-a-vis all neighbours in adjacent coordinate
            tentative_v_ids = self.block_coords[v_coords]
            for v in tentative_v_ids:
                # Get block
                v_block = self.g.nodes(data="zx_block")[v]

                # Skip boundary-boundary edges
                if u_block.zx_type == "O" and v_block.zx_type == "O":
                    continue

                # Get OK next kinds with and without Hadamard
                can_connect = v_block.kind in nxt_kinds
                can_connect_w_hadamard = v_block.kind in nxt_kinds_w_hadamard

                # Check if connection is possible without Hadamard
                if can_connect:
                    self.g.add_edge(
                        u,
                        v,
                        e_type="SIMPLE",
                        taken=False,
                        faux=False,
                        head_coords=None,
                        tail_coords=None,
                        kind=None,
                    )

                # Check if connection is possible with Hadamard
                if u_block.zx_type != "O" and can_connect_w_hadamard:
                    self.g.add_edge(
                        u,
                        v,
                        e_type="HADAMARD",
                        taken=False,
                        faux=False,
                        head_coords=None,
                        tail_coords=None,
                        kind=None,
                    )

        # Update simple edges to consider new connections
        self.update_simple_edges()

    def rm_by_coords(
        self,
        coords: StandardCoord,
        skip_ids: set[int] = set(),
        rm_below: int = 0,
    ):
        """Remove all nodes at a given coordinate.

        Args:
            coords: The coordinates for insertion.
            skip_ids (optional): IDs to exempt from removal.
            completed_edges (optional): Edge pairs that have been completed.
            rm_below (optional): Number of time steps below coords to clear of blocks.

        """
        for i in self.block_coords[coords] - skip_ids:
            self.g.remove_node(i)
            self.block_coords[coords].discard(i)
            if i in self.infinity_ids_top:
                self.infinity_ids_top.discard(i)
            if i in self.infinity_ids_bottom:
                self.infinity_ids_bottom.discard(i)
            if i in self.top_ids:
                self.top_ids.discard(i)

        if rm_below > 0:
            x, y, z = coords
            for i in range(1, rm_below):
                if (x, y, z - i) in self.block_coords:
                    self.rm_by_coords((x, y, z - i))

    def add_by_coords(
        self,
        coords: StandardCoord,
        new_kind: str,
        add_id: int | None = None,
        remove_current: bool = False,
    ):
        """Inject a new cube at given coordinates.

        Args:
            coords: The coordinates for insertion.
            new_kind: The kind of the cube to be inserted.
            add_id (optional): A specific ID to assign to the new block.
            remove_current (optional): Whether to remove all other cubes at coordinate.

        """

        # Create the new ZX block
        new_block = self.block_registry.get_create(kind=new_kind)

        # Remove nodes at coords if applicable
        if remove_current:
            self.rm_by_coords(coords=coords)

        # Determine new ID if not given
        if add_id is None:
            add_id = max(self.g.nodes) + 1

        # Add node at coordinates
        self.g.add_node(
            add_id,
            zx_id=None,
            zx_block=new_block,
            coords=coords,
            taken=False,
        )
        if coords in self.block_coords:
            self.block_coords[coords].add(add_id)
        else:
            self.block_coords[coords] = set([add_id])

        # Connect node to MGRAPH
        self.edge_maker(connect_id=add_id)

    def check_coords_taken(self, coords: StandardCoord) -> bool:
        """Check if a given coordinate has any taken block."""
        for i in self.get_ids_by_coords(coords):
            if self.g.nodes[i]["taken"] is True:
                return True
        return False

    def graph_prune(self):
        """Identify and prune graph of any disconnected subgraphs."""
        # Determine if all nodes are connected
        is_connected = nx.is_connected(self.g)

        # Prune disconnected subgraphs if graph is not fully connected
        if not is_connected:
            connected_components = nx.connected_components(self.g)
            sorted_components = sorted(connected_components, key=len, reverse=True)
            for component in sorted_components:
                chosen_component = component
                if 0 in component:
                    break
            for v in self.g:
                if v not in chosen_component:
                    self.g.remove_node(v)

    def get_ids_by_coords(self, coords: StandardCoord) -> list[int]:
        """Get IDs of all blocks at a given coord.

        Args:
            coords: The coordinates to look at.

        """
        return {i for i, c in self.g.nodes(data="coords") if c == coords}

    def get_ids_by_type(self, target_type: str, remove_taken: bool = True):
        """Get a subgraph of the MGRAPH based on node ZX type.

        Args:
            target_type: The ZX type to determine inclusion in the subgraph.
            remove_taken (optional): Whether to remove taken nodes.

        """

        # Reject if target type is not applicable
        if target_type not in ["X", "Y", "Z", "T", "XZ", "O"]:
            raise ValueError(f"Cannot get a subgraph for requested ZX type: {target_type}")

        # Get list of applicable IDs
        if target_type in ["X", "Z"]:
            applicable_ids = {
                i for i, b in self.g.nodes(data="zx_block") if b.zx_type == target_type
            }
        else:
            applicable_ids = {
                i for i, b in self.g.nodes(data="zx_block") if b.zx_type in ["X", "Z"]
            }

        # Remove any taken IDs if applicable
        if remove_taken:
            applicable_ids = applicable_ids - self.taken_ids
        return applicable_ids

    def get_block_coords(self, p: list[int]):
        """Get the individual coordinates of arbitrary node IDs."""
        return {k: self.g.nodes[k]["coords"] for k in p}

    def get_p_coords(self, ids: list[int]) -> set[int]:
        """Get the coordinates along an arbitrary path."""
        return {self.g.nodes[k]["coords"] for k in ids}

    def get_p_coords_trims(self, ids: list[int]) -> tuple[list[int], set[int], set[int]]:
        """Get the coordinates along an arbitrary path."""
        p_coords = [self.g.nodes[k]["coords"] for k in ids]
        return set(p_coords), set(p_coords[1:]), set(p_coords[:-1])

    def update_node(
        self,
        i: int,
        taken: bool | None = None,
        zx_id: int | None = None,
        rm_others_at_coords: bool = False,
        rm_below: int = 0,
    ):
        """Update the completion attributes of an arbitrary node."""
        # Adjust taken status
        if taken is not None:
            self.g.nodes[i]["taken"] = taken

        # Sync ID with `zx_in`
        if zx_id is not None:
            self.g.nodes[i]["zx_id"] = zx_id

        if rm_others_at_coords is True:
            self.rm_by_coords(
                self.g.nodes[i]["coords"],
                skip_ids=set([i]),
                rm_below=rm_below,
            )

        self.highest_block_z = max(self.highest_block_z, self.g.nodes[i]["coords"][-1])

    def add_to_taken(self, i: int):
        """Add coordinates to taken."""
        # Add ID to taken
        self.taken_ids.add(i)

        # Extract coordinates of corresponding node
        x, y, z = self.g.nodes[i]["coords"]

        # Add coordinates to taken trackers
        self.taken_coords.add((x, y, z))
        self.taken_coords_by_axis["x"].add(x)
        self.taken_coords_by_axis["y"].add(y)
        self.taken_coords_by_axis["z"].add(z)

    def add_to_infinity_coords(self, i, infinity_path_ids: list[int], down_infinity: bool = False):
        """Add or replace infinity path for an arbitrary node."""
        if down_infinity is False:
            self.infinity_coords[i] = [self.g.nodes[i]["coords"] for i in infinity_path_ids]
        else:
            self.infinity_coords_bottom[i] = [self.g.nodes[i]["coords"] for i in infinity_path_ids]

    def purge_infinity_coords(self, rm_ids: set[int], pending_ids=set()):
        """Remove infinity paths no longer needed."""
        # Remove infinity paths of completed nodes
        self.infinity_coords = {
            i: p
            for i, p in self.infinity_coords.items()
            if ((i not in rm_ids and p != []) or i in pending_ids)
        }

    def get_flat_infinity_coords(
        self, skip_ids: tuple[int] = (), bottom_infinities: bool = False
    ) -> set[StandardCoord]:
        """Create a flat set containing all IDs across all infinity paths."""
        if bottom_infinities is False:
            return {
                coord for i, p in self.infinity_coords.items() for coord in p if i not in skip_ids
            }
        else:
            return {
                coord
                for i, p in self.infinity_coords_bottom.items()
                for coord in p
                if i not in skip_ids
            }

    def check_infinity_clashes(
        self, p: list[int], u_ids: list[int] | None = None, v_ids: list[int] | None = None
    ) -> set[StandardCoord] | set:
        """Check if an arbitrary path clashes against any path in infinity paths."""
        # Get path coords
        p_coords = {self.g.nodes[i]["coords"] for i in p}
        # Exclude applicable nodes
        skip_ids = []
        if u_ids is not None:
            skip_ids.extend(u_ids)
        if v_ids is not None:
            skip_ids.extend(v_ids)
        # Get flat infinity w/o source and target infinity paths
        flat_infinity = self.get_flat_infinity_coords(skip_ids=tuple(skip_ids))
        # Return intersection
        return flat_infinity & p_coords

    def scan_for_twins(self, p: list[int], u_type: str, v_type: str) -> tuple[list[int], list[int]]:
        """Scan for twins contained organically inside a path."""
        # Quick exit if path has no intermediate IDs
        if len(p) <= 2:
            return [p[0]], [p[-1]]

        # Add to u_twins or v_twins iteratively until indexes overlap
        u_twins, v_twins = ([p[0]], [p[-1]])
        for idx, i in enumerate(p[1:-1]):
            if self.g[p[idx]][i]["e_type"] == "HADAMARD":
                break
            if self.g.nodes[i]["zx_block"].zx_type == u_type:
                if i not in u_twins:
                    u_twins.append(i)
        for idx, i in enumerate(p[1:-1][::-1]):
            if self.g[p[::-1][idx]][i]["e_type"] == "HADAMARD":
                break
            if self.g.nodes[i]["zx_block"].zx_type == v_type:
                if p.index(i) > p.index(u_twins[-1]):
                    v_twins.append(i)

        return u_twins, v_twins

    def vis_3d(self):
        """Visualises the `MetaGraph` by itself.

        AI disclaimer:
            category: Coding partner (see CONTRIBUTING.md for details).
            model: Gemini, 3.6 Flash.

        """

        # Get positions
        node_xyz = np.array([self.g.nodes[v]["coords"] for v in sorted(self.g)])

        # Determine bounding dimensions
        max_x, max_y, max_z = node_xyz.max(axis=0).astype(int) + 1

        # Default size & colours
        cube_size = 0.8
        margin = (1.0 - cube_size) / 2.0

        # Build custom grid steps with explicit inner cube boundaries and gaps
        x_steps = np.sort(np.append(np.arange(max_x) + margin, np.arange(max_x) + 1 - margin))
        y_steps = np.sort(np.append(np.arange(max_y) + margin, np.arange(max_y) + 1 - margin))
        z_steps = np.sort(np.append(np.arange(max_z) + margin, np.arange(max_z) + 1 - margin))
        x, y, z = np.meshgrid(x_steps, y_steps, z_steps, indexing="ij")

        filled = np.zeros((2 * max_x - 1, 2 * max_y - 1, 2 * max_z - 1), dtype=bool)
        filled[
            node_xyz[:, 0].astype(int) * 2,
            node_xyz[:, 1].astype(int) * 2,
            node_xyz[:, 2].astype(int) * 2,
        ] = True

        # Set colours
        colors = np.empty((*filled.shape, 4), dtype=np.float32)
        colors[filled] = [0.9, 0.9, 0.9, 0.3]

        # Create figure
        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")

        # Plot nodes as voxels
        ax.voxels(x, y, z, filled, facecolors=colors, edgecolor=None)

        # Plot edges (shifted to match centre of resized voxels)
        segments = np.array(
            [
                [
                    np.array(self.g.nodes[u]["coords"]) + 0.5,
                    np.array(self.g.nodes[v]["coords"]) + 0.5,
                ]
                for u, v in self.g.edges()
            ]
        )

        if len(segments) > 0:
            edge_collection = Line3DCollection(segments, colors="gray", linewidths=0.1, alpha=0.3)
            ax.add_collection3d(edge_collection)

        # Stretch bounding box to match data's aspect ratio
        ax.set_box_aspect((max_x, max_y, max_z))

        # Format gridlines and ticks
        ax.grid(False)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.zaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")

        # Show figure
        fig.tight_layout()
        plt.show()


#######
# AUX #
#######
@dataclass
class GraphBounds:
    """Size-determined bounds for the target chip.

    Atttributes:
        x: Maximum allowed graph span along the X-axis.
        y: Maximum allowed graph span along the Y-axis.
        z (optional): Maximum allowed graph span along the Z-axis (time).

    """

    x: int
    y: int
    z: int
