# ============================================================
# Logger central du projet
# Usage :  from app.utils.logger import get_logger
#          log = get_logger(__name__)
# ============================================================

import logging

def get_logger(name: str = "diasporaconnect") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                                datefmt="%H:%M:%S")
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger
