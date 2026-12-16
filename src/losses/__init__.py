"""Training losses."""

from .gan_losses import AdversarialLoss, CycleConsistencyLoss, IdentityLoss

__all__ = ["AdversarialLoss", "CycleConsistencyLoss", "IdentityLoss"]
