"""One file per family of encoders. `frozenmri.registry` builds each encoder by name."""
from .base import Encoder

__all__ = ["Encoder"]
