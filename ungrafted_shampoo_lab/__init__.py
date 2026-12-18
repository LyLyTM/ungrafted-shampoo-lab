"""Toy simulation of Ungrafted Shampoo vs catastrophic forgetting."""

from .core import (OPTIMIZERS, Optimizer, make_tasks, protection_factor,
                   summarize, task_grad, task_loss, train)

__all__ = ["OPTIMIZERS", "Optimizer", "make_tasks", "protection_factor",
           "summarize", "task_grad", "task_loss", "train"]
__version__ = "0.1.0"
