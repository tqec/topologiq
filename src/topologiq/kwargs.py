"""Hyperparameters used variously across Topologiq, passed as KWARGs across Topologiq.

Usage:
    KWARGs will **always** auto-complete against the defaults in this file.
    You can also override KWARGS by feeding them to the MetaGraph during initialisation.

Example:
    The following demonstrates how you would call and use hyperparameters.

    ::

        # Import specific hyperparameters
        from topologiq.kwargs import PATH_LEN_WEIGHT, BROKEN_BEAMS_WEIGHT

        # Overwrite some KWARGs
        # Note. KWARGs not given explicitly autocomplete using the defaults in this file
        kwargs = {
            "path_len_weight": PATH_LEN_WEIGHT - 1
            "debug": 3
        }
        meta_graph = MetaGraph(l, w, **kwargs)


"""

# Value function weights
# PATH_LEN [int, negative]: Punish long paths
# BORKEN_BEAMS [int, negative]: Punish paths that break many beams
# GRAVITY [int, positive]: Reward paths that stay closer to a specific gravity point
# Z_STRETCH [int, positive]: Increase lengths of some paths along Z-axi
PATH_LEN_WEIGHT = -1
BROKEN_BEAMS_WEIGHT = -1
Z_STRETCH = 0
GRAVITY = 0

# Strategy to select the ID of the first spider to process
# - first-spider: Select lowest ID non-boundary spider (typically first spider on first qubit)
# - random: Pick randomly from all non-boundary spiders
# - centrality-random: Pick randomly from a list of central spiders
# - centrality-majority: Use a majority vote from several centrality measures
# - central-qubit: Lowest ID in most central qubit (defined as the qubit with most CNOTs)
# - central-in-first-cycle: Pick the central spider from the first cycle in graph (per nx.cycle_basis).
FIRST_ID_STRATEGY = "first-spider"

# Strategy for graph traversing
# - bfs: Standard BFS tree search including cross edges
# - bfs-cross: Standard BFS giving priority to cross edges
# - bfs-cycles: BFS per cycles (per nx.cycle_basis) with bridge recovery subroutine (to join disconnected cycles) and boundary handling at the end
# - bfs-layers: BFS per layers (ZX rows) in the graph, with some modifications to not miss out on early layers
# - tfs: A modified BFS that traverses the central qubit and places T- and S-gates before traversing the rest of the graph.
GRAPH_TRAVERSE_MODE = "bfs-cross"

# Single seed to use across any randomised operations
SEED = None

# Turn debug mode on, with increasing level of stringency: 0 -> 4
DEBUG = 0

# Override value for first cube placement
FIRST_CUBE = (None, None)

# Default vis options
ANIMATE = None

# Whether to check and add twins
TWINS = True

# Whether to trigger any post-processing
POST_PROCESS = False
