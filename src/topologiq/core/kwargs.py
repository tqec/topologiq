"""Read and/or auto-complete incoming KWARGs.

This file contains core-utilities to auto-assemble KWARGs against defaults in `./kwargs.py`
using `check_assemble_kwargs`. If `check_assemble_kwargs` is given any pre-existing
KWARGs dictionary, the entries in that dictionary override defaults. The best
practice is therefore to give `check_assemble_kwargs` a dictionary containing
only items that should override defaults and let it auto-complete the rest.

Usage:
    Call `check_assemble_kwargs()` programmatically from a separate script.

"""

from topologiq.kwargs import (
    ANIMATE,
    BROKEN_BEAMS_WEIGHT,
    DEBUG,
    ENFORCE_IO,
    FIRST_CUBE,
    FIRST_ID_STRATEGY,
    GRAPH_TRAVERSE_MODE,
    GRAVITY,
    PATH_LEN_WEIGHT,
    POST_PROCESS,
    PRIORITY_PORTS,
    SEED,
    SPATIAL_Y,
    UNIQUE_RUN_ID,
    ZX_STRETCH,
)


##################
# KWARGs MANAGER #
##################
def check_assemble_kwargs(**kwargs) -> dict[str, any]:
    """Check if all kwargs are present and add any missing.

    Args:
        **kwargs: See `./kwargs.py` for a comprehensive breakdown.
            NB! If an arbitrary kwarg is not given explicitly, this function will auto-complete it based on
            on `./src/topologiq/kwargs.py`.

    """

    switch_first_spider_strategy = {
        "bfs-cycles": "central-in-first-cycle",
        "tfs": "central-qubit",
    }

    if len(kwargs) == 0:
        kwargs = {
            "path_len_weight": PATH_LEN_WEIGHT,
            "broken_beams_weight": BROKEN_BEAMS_WEIGHT,
            "zx_stretch": ZX_STRETCH,
            "gravity": GRAVITY,
            "first_id_strategy": (
                FIRST_ID_STRATEGY
                if GRAPH_TRAVERSE_MODE not in switch_first_spider_strategy
                else switch_first_spider_strategy[kwargs["graph_traverse_mode"]]
            ),
            "graph_traverse_mode": GRAPH_TRAVERSE_MODE,
            "priority_ports": PRIORITY_PORTS,
            "enforce_io": ENFORCE_IO,
            "spatial_y": SPATIAL_Y,
            "debug": DEBUG,
            "first_cube": FIRST_CUBE,
            "animate": ANIMATE,
            "post_process": POST_PROCESS,
            "seed": SEED,
            "unique_run_id": UNIQUE_RUN_ID,
        }
    else:
        if "path_len_weight" not in kwargs:
            kwargs["path_len_weight"] = PATH_LEN_WEIGHT
        if "broken_beams_weight" not in kwargs:
            kwargs["broken_beams_weight"] = BROKEN_BEAMS_WEIGHT
        if "zx_stretch" not in kwargs:
            kwargs["zx_stretch"] = ZX_STRETCH
        if "gravity" not in kwargs:
            kwargs["gravity"] = GRAVITY
        if "first_id_strategy" not in kwargs:
            kwargs["first_id_strategy"] = (
                FIRST_ID_STRATEGY
                if GRAPH_TRAVERSE_MODE not in switch_first_spider_strategy
                else switch_first_spider_strategy[kwargs["graph_traverse_mode"]]
            )
        if "graph_traverse_mode" not in kwargs:
            kwargs["graph_traverse_mode"] = GRAPH_TRAVERSE_MODE
        if "priority_ports" not in kwargs:
            kwargs["priority_ports"] = PRIORITY_PORTS
        if "enforce_io" not in kwargs:
            kwargs["enforce_io"] = ENFORCE_IO
        if "spatial_y" not in kwargs:
            kwargs["spatial_y"] = SPATIAL_Y
        if "debug" not in kwargs:
            kwargs["debug"] = DEBUG
        if "first_cube" not in kwargs:
            kwargs["first_cube"] = FIRST_CUBE
        if "animate" not in kwargs:
            kwargs["animate"] = ANIMATE
        if "post_process" not in kwargs:
            kwargs["post_process"] = POST_PROCESS
        if "seed" not in kwargs:
            kwargs["seed"] = SEED
        if "unique_run_id" not in kwargs:
            kwargs["unique_run_id"] = None

    return kwargs
