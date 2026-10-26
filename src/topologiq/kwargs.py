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

# GRAPH NAME
GRAPH_NAME = "computation"

# VALUE FUNCTION WEIGHTS
# PATH_LEN [int, negative]: Punish long paths.
# BORKEN_BEAMS [int, negative]: Punish paths that break many beams.
# GRAVITY [int, positive]: Reward paths that stay closer to a specific gravity point.
# Z_STRETCH [int, positive]: Increase lengths of some paths along Z-axiS.
PATH_LEN_WEIGHT: int = -1
BROKEN_BEAMS_WEIGHT: int = -1
Z_STRETCH: int = 0
GRAVITY: int = 0

# FIRST ID SELECTION STRATEGY
# Strategy to select the ID of the first spider to process.
# - first-spider: Select lowest ID non-boundary spider (typically first spider on first qubit).
# - random: Pick randomly from all non-boundary spiders.
# - centrality-random: Pick randomly from a list of central spiders.
# - centrality-majority: Use a majority vote from several centrality measures.
# - central-qubit: Lowest ID in most central qubit (defined as the qubit with most CNOTs).
# - central-in-first-cycle: Pick the central spider from the first cycle in graph (per nx.cycle_basis).
FIRST_ID_STRATEGY = "first-spider"

# GRAPH TRAVERSE MODE
# Strategy used to traverse the tree of the input ZX graph.
# - bfs: Standard BFS tree search including cross edges.
# - bfs-cross: Standard BFS giving priority to cross edges.
# - bfs-cycles: BFS per cycles (per nx.cycle_basis) with bridge recovery subroutine (to join disconnected cycles) and boundary handling at the end.
# - bfs-layers: BFS per layers (ZX rows) in the graph, with some modifications to not miss out on early layers.
# - tfs: A modified BFS that traverses the central qubit and places T- and S-gates before traversing the rest of the graph.
GRAPH_TRAVERSE_MODE = "bfs-cross"

# ENFORCE INPUTS/OUTPUTS (I/O)
# If active, inputs get an infinity path downwards and outputs an infinity path upwards.
# Helpful to ensure inputs and outputs are accessible in time.
ENFORCE_IO = True

# USE INPUT GRAPH STRUCTURE
# If active, value function will use the structure of the input ZX graph to nudge placements
USE_INPUT_GRAPH_STRUCTURE = True

# DEBUG MODE
# Enables logging and visualisations.
# Increasing level of stringency: 0 -> 4.
DEBUG = 0

# FIRST CUBE OVERRIDE
# Enforces a specific ID and kind for the choice of first kind.
FIRST_CUBE: tuple[int | None, str | None] = (None, None)

# ANIMATION MODE
# Turns on animations and determines format ("GIF", "MP4").
ANIMATE: str | None = None

# POST-PROCESSING MODE
# Whether to trigger any control/post-processing transformations
POST_PROCESS: bool = False

# GLOBAL SEED
# A seed to use for any random choices across the algorithm.
# Note. This is almost a legacy KWARG. Any random choices left are optional.
SEED: int | None = None

# UNIQUE RUN IDENTIFIER
# A specific value to use as ID when logging stats
UNIQUE_RUN_ID: int | str | None = None
