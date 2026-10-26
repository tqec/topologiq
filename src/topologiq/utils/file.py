"""Utilities to assist file management.

Usage:
    Call any function/class from a separate script.

"""

import logging
import shutil
from pathlib import Path

##########
# LOGGER #
##########
logger = logging.getLogger(__name__)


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
