import logging
import os
import colorlog
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SHAPE_DIV = int(os.environ.get("SHAPE_DIV", "1"))


def setup_logging():
    root = logging.getLogger()

    if root.handlers:
        return

    handler = colorlog.StreamHandler()
    handler.setFormatter(
        colorlog.ColoredFormatter(
            "%(log_color)s[%(levelname)-8s]%(reset)s "
            "%(cyan)s%(filename)s:%(lineno)d%(reset)s "
            "- %(message)s",
        )
    )

    root.addHandler(handler)

    level = os.getenv("LOGLEVEL", "INFO").upper()
    root.setLevel(getattr(logging, level, logging.INFO))
