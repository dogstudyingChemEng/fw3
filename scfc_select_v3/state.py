"""Uniform bindings for shared coefficients, residuals and isolated adapters."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

from .storage import serialized_bytes


@dataclass
class ParameterBinding:
    scene_id: str
    family: str  # A, B, C or D
    group_id: str | None = None
    coefficients: Any = None
    residual: Any = None
    full_adapter: str | None = None
    schema_id: str | None = None

    def to_record(self) -> dict[str, Any]:
        result = asdict(self)
        if self.coefficients is not None:
            result["coefficient_bytes"] = serialized_bytes(self.coefficients)
        if self.residual is not None:
            result["residual_bytes"] = serialized_bytes(self.residual)
        return result

    def deployment_bytes(self) -> int:
        """Standalone binding payload only; shared dictionary/router are excluded."""
        if self.family == "D":
            if not self.full_adapter:
                raise ValueError(f"D binding lacks an adapter: {self.scene_id}")
            from .storage import adapter_payload_bytes
            return adapter_payload_bytes(self.full_adapter)
        return (serialized_bytes(self.coefficients) if self.coefficients is not None else 0) + (serialized_bytes(self.residual) if self.residual is not None else 0)


@dataclass
class ParameterOrganizationState:
    groups: dict[str, Any] = field(default_factory=dict)
    bindings: dict[str, ParameterBinding] = field(default_factory=dict)
    schema_registry: Any = field(default_factory=dict)
    version: int = 0

    def bind(self, binding: ParameterBinding) -> None:
        self.bindings[binding.scene_id] = binding

    def binding_for(self, scene_id: str) -> ParameterBinding:
        return self.bindings[scene_id]

    def deployment_payload(self) -> dict[str, Any]:
        """Diagnostic state record; use deployment_files for portable artifacts."""
        return {
            "groups": self.groups,
            "bindings": {key: value.to_record() for key, value in sorted(self.bindings.items())},
            "schema_registry": self.schema_registry,
            "version": self.version,
        }

    def deployment_bytes(self, *, router: Any = None, schemas: Any = None) -> int:
        """Canonical portable bundle bytes, including every isolated adapter copy.

        Omitted router means an empty router; omitted schemas uses this state's
        registry. Pass the actual router to measure a complete routed deployment.
        """
        from .deployment import byte_count, deployment_files
        return byte_count(deployment_files(self, router=router, schemas=schemas))
