"""Optional utility to allow user to automatically configure logging to recommended settings.

Usage:
    Call any function/class from a separate script.

"""

import logging


###########
# SETTERS #
###########
def setup_logging(level: str = "INFO"):
    """Set logging configuration to maximum verbosity."""
    if level == "INFO":
        level = logging.INFO
    elif level == "WARNING":
        level = logging.WARNING
    else:
        level = logging.ERROR
    logging.basicConfig(level=level, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
