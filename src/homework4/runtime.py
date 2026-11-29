"""Process setup shared by the command line entry points."""

import logging
import os
import sys

import torch


def setup_logging() -> None:
    """Log INFO and above to stdout with timestamps."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )


def enable_determinism(seed: int) -> None:
    """Seed torch and force deterministic CUDA kernels, so reruns on the same
    hardware and library versions give identical results.

    Args:
        seed: Seed for torch.
    """
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
