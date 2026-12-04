"""Specialty module registry.

Simple dict-based registry for discovering and accessing specialty modules.
Adding a new specialty = creating a module folder and calling register().
"""
import logging

from app.specialties.base import SpecialtyModule

logger = logging.getLogger("medixai")


class SpecialtyRegistry:
    """Thread-safe registry for specialty modules."""

    def __init__(self) -> None:
        self._modules: dict[str, SpecialtyModule] = {}

    def register(self, name: str, module: SpecialtyModule) -> None:
        """Register a specialty module by name.
        
        Raises ValueError if name is already registered.
        """
        if name in self._modules:
            raise ValueError(f"Specialty '{name}' is already registered.")
        self._modules[name] = module
        logger.info(f"Registered specialty module: {name}")

    def get(self, name: str) -> SpecialtyModule:
        """Get a registered specialty module.
        
        Raises KeyError if not found.
        """
        if name not in self._modules:
            raise KeyError(f"Specialty '{name}' is not registered.")
        return self._modules[name]

    def list_specialties(self) -> list[str]:
        """List all registered specialty names."""
        return list(self._modules.keys())

    def has(self, name: str) -> bool:
        """Check if a specialty is registered."""
        return name in self._modules

    def count(self) -> int:
        """Return the number of registered specialties."""
        return len(self._modules)


# Global registry instance
registry = SpecialtyRegistry()
