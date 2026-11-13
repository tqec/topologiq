"""Utilities to assist file management.

Usage:
    Call any function/class from a separate script.

"""

from __future__ import annotations

import logging
import os
import pickle
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from topologiq.core.mgraph import MetaGraph

#########
# PATHS #
#########
REPO_ROOT: Path = Path(__file__).resolve().parents[3]
MGRAPH_STORE = REPO_ROOT / "assets/mgraph/"


##########
# LOGGER #
##########
logger = logging.getLogger(__name__)


##########
# MGRAPH #
##########
def save_mgraph_to_store(mgraph: MetaGraph, num_patch_x: int, num_patch_y: int, num_patch_z: int):
    """Save an MGRAPH object to permanent storage."""
    os.makedirs(MGRAPH_STORE, exist_ok=True)
    with open(MGRAPH_STORE / f"{num_patch_x}_{num_patch_y}_{num_patch_z}.pkl", "wb") as f:
        pickle.dump(mgraph, f)


def check_mgraph_in_store(num_patch_x: int, num_patch_y: int, num_patch_z: int) -> bool:
    """Check if an MGRAPH is available from permanent storage."""
    if os.path.isfile(MGRAPH_STORE / f"{num_patch_x}_{num_patch_y}_{num_patch_z}.pkl"):
        return True
    return False


def retrieve_mgraph_from_store(num_patch_x: int, num_patch_y: int, num_patch_z: int) -> MetaGraph:
    """Retrieve an MGRAPH from permanent storage."""
    with open(MGRAPH_STORE / f"{num_patch_x}_{num_patch_y}_{num_patch_z}.pkl", "rb") as f:
        mgraph = pickle.load(f)  # noqa: S301  (internally created object)
    return mgraph


###################
# TEMPORARY FILES #
###################
def rm_temp_files(temp_dir_path: Path):
    """Remove any temporary files created during run."""
    try:
        if temp_dir_path.exists():
            logger.debug("Removing temporary directory %s", temp_dir_path)
            shutil.rmtree(temp_dir_path)
    except (ValueError, FileNotFoundError) as e:
        logger.warning("Unable to delete temp files/directory %s: %s", temp_dir_path, e)
