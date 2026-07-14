"""Delta-PINN 3D Stokes validation package."""
from . import fem, eigen, geometry, wss  # noqa: F401

__all__ = ["fem", "eigen", "geometry", "wss"]
__version__ = "0.1.0"
