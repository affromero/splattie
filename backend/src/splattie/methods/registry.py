"""Registry for available asset generation methods."""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import TYPE_CHECKING

from splattie.types import AssetType, MethodInfo

if TYPE_CHECKING:
    from splattie.methods.base import AssetGenerationMethod


class MethodRegistry:
    """Singleton registry for asset generation methods."""

    def __init__(self) -> None:
        self._methods: MutableMapping[str, type[AssetGenerationMethod]] = {}
        self._instances: MutableMapping[str, AssetGenerationMethod] = {}
        self._secondary: set[str] = set()

    def register(self, method_cls: type[AssetGenerationMethod]) -> type[AssetGenerationMethod]:
        """Register a primary method class. Can be used as a decorator."""
        return self._register(method_cls, primary=True)

    def register_variant(self, method_cls: type[AssetGenerationMethod]) -> type[AssetGenerationMethod]:
        """Register an opt-in variant method that does not preempt primary category defaults."""
        return self._register(method_cls, primary=False)

    def _register(
        self,
        method_cls: type[AssetGenerationMethod],
        *,
        primary: bool,
    ) -> type[AssetGenerationMethod]:
        info = method_cls.__dict__.get("_info")
        if info is None:
            instance = method_cls()
            method_id = instance.info.id
        else:
            method_id = info.id
        self._methods[method_id] = method_cls
        if primary:
            self._secondary.discard(method_id)
        else:
            self._secondary.add(method_id)
        return method_cls

    def _ordered_ids(self) -> list[str]:
        """Return primary method IDs before opt-in variants."""
        primaries = [method_id for method_id in self._methods if method_id not in self._secondary]
        variants = [method_id for method_id in self._methods if method_id in self._secondary]
        return primaries + variants

    def get(self, method_id: str) -> AssetGenerationMethod:
        """Get or create a method instance."""
        if method_id not in self._instances:
            if method_id not in self._methods:
                msg = f"Unknown method: {method_id}. Available: {list(self._methods.keys())}"
                raise KeyError(msg)
            self._instances[method_id] = self._methods[method_id]()
        return self._instances[method_id]

    def for_asset_type(self, asset_type: AssetType) -> AssetGenerationMethod:
        """Return the registered method for an asset category (head/body/object).

        Lets the API select by category so the method behind a category can change
        without altering the endpoint URL. Primary methods take precedence over
        opt-in variants regardless of import order.
        """
        for method_id in self._ordered_ids():
            instance = self.get(method_id)
            if instance.info.asset_type == asset_type:
                return instance
        available = [(m.id, m.asset_type.value) for m in self.list_available()]
        msg = f"No method registered for asset type {asset_type.value!r}. Available: {available}"
        raise KeyError(msg)

    def list_available(self) -> list[MethodInfo]:
        """List all registered methods."""
        return [self.get(method_id).info for method_id in self._ordered_ids()]

    @property
    def default_method_id(self) -> str | None:
        """Return the first primary registered method ID, or None."""
        ordered = self._ordered_ids()
        return ordered[0] if ordered else None


registry = MethodRegistry()
