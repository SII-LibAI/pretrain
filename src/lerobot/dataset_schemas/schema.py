"""
Dataset Schema Configuration

DatasetSchema describes all configuration for a specific dataset:
- robot_type: Unique identifier for the dataset
- feature_mapping: State/action key name mapping
- image_mapping: Image key name mapping
- action_mask_spec: Action mask specification
- action_mode: Action representation mode, "joint" or "end_effector"

Design principles:
1. Each robot_type corresponds to one DatasetSchema (consistent with constants.py)
2. Supports configuration inheritance (different datasets of the same robot can share base config)
3. Supports YAML file loading, users don't need to modify source code
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, ClassVar, Optional

import torch

from lerobot.transforms.utils import make_bool_mask
from lerobot.utils.constants import ACTION, OBS_STATE

if TYPE_CHECKING:
    from .registry import SchemaRegistry


@dataclass
class DatasetSchema:
    """
    Dataset Schema Configuration
    
    Describes all configuration for a specific dataset, including key mappings and action mask.
    
    Attributes:
        robot_type: Dataset's robot_type identifier (unique key)
        feature_mapping: Feature key mapping {target_key: [source_keys]}
        image_mapping: Image key mapping {source_key: target_key}
        action_mask_spec: Action mask spec, e.g. [6, -1, 6, -1]
                          Positive values indicate delta action, negative values indicate absolute action
        action_reorder: Action reorder spec, e.g. [[0, 6, 0, 6], [7, 13, 6, 12], ...]
                        Each entry is [src_start, src_end, dst_start, dst_end].
                        Creates a zero tensor of target size and copies source slices to destination positions.
                        Allows gaps (zero-filled regions) in the output.
        state_reorder: State reorder spec, same format as action_reorder
        action_mode: Action representation mode, either "joint" or "end_effector"
        state_dim: Optional canonical state dimension used for schema validation
        action_dim: Optional canonical action dimension used for schema validation
        action_layout: Ordered semantic blocks in the canonical action vector
        description: Description string
        base_schema: Optional parent schema name (for configuration inheritance)
    """
    
    robot_type: str
    feature_mapping: dict[str, list[str]] = field(default_factory=dict)
    image_mapping: dict[str, str] = field(default_factory=dict)
    action_mask_spec: Optional[list[int]] = None
    action_reorder: Optional[list[list[int]]] = None
    state_reorder: Optional[list[list[int]]] = None
    action_mode: str = "joint"
    state_dim: Optional[int] = None
    action_dim: Optional[int] = None
    action_layout: list[dict[str, Any]] = field(default_factory=list)
    eef_quaternion_order: Optional[str] = None  # Source order for xyz+quaternion(+gripper) arms.
    eef_quaternion_starts: Optional[list[int]] = None
    unified_action_reorder: Optional[list[list[int]]] = None
    unified_state_reorder: Optional[list[list[int]]] = None
    unified_feature_mapping: dict[str, list[str]] = field(default_factory=dict)
    unified_action_mask_spec: Optional[list[int]] = None
    unified_action_mode: Optional[str] = None
    embodiment_name: str = ""
    description: str = ""
    base_schema: Optional[str] = None  # For configuration inheritance
    feature_dims: dict[str, int] = field(default_factory=dict)
    
    # Class-level cache
    _resolved_cache: ClassVar[dict[str, DatasetSchema]] = {}
    
    @property
    def action_mask(self) -> torch.BoolTensor:
        """Generate action mask tensor"""
        if self.action_mask_spec is None:
            # Default: all dimensions use delta action
            return torch.tensor([], dtype=torch.bool)
        return make_bool_mask(*self.action_mask_spec)
    
    def get_state_keys(self) -> list[str]:
        """Get state key list"""
        return self.feature_mapping.get(OBS_STATE, [OBS_STATE])
    
    def get_action_keys(self) -> list[str]:
        """Get action key list"""
        return self.feature_mapping.get(ACTION, [ACTION])

    def validate_feature_shapes(self, features: dict) -> None:
        """Validate declared raw vector widths for the selected state/action columns."""
        for key in self.get_state_keys() + self.get_action_keys():
            if key not in self.feature_dims:
                continue
            if key not in features:
                raise ValueError(f"{self.robot_type}: missing required feature {key}")
            expected = (self.feature_dims[key],)
            actual = tuple(features[key]["shape"])
            if actual != expected:
                raise ValueError(f"{self.robot_type}: {key} has shape {actual}, expected {expected}")

    def for_action_space(self, action_space: str) -> DatasetSchema:
        """Select the explicit 72D mapping without changing legacy schema consumers."""
        if action_space == "legacy":
            return self
        if action_space != "unified72":
            raise ValueError(f"Unknown action space: {action_space}")
        if self.unified_action_reorder is None or self.unified_state_reorder is None:
            raise ValueError(f"Schema {self.robot_type!r} has no unified72 state/action mapping")
        return replace(
            self,
            action_reorder=self.unified_action_reorder,
            state_reorder=self.unified_state_reorder,
            feature_mapping=self.unified_feature_mapping or self.feature_mapping,
            action_mask_spec=(self.unified_action_mask_spec if self.unified_action_mask_spec is not None
                              else self.action_mask_spec),
            action_mode=self.unified_action_mode or self.action_mode,
        )
    
    def resolve(self, registry: SchemaRegistry = None) -> DatasetSchema:
        """
        Resolve inheritance relationship and return complete schema
        
        If base_schema is set, will merge parent schema's configuration
        """
        if self.base_schema is None:
            return self
        
        # Check cache
        cache_key = f"{self.robot_type}_{id(self)}"
        if cache_key in self._resolved_cache:
            return self._resolved_cache[cache_key]
        
        # Get parent schema
        if registry is None:
            from .registry import get_registry
            registry = get_registry()
        
        parent = registry.get(self.base_schema)
        if parent is None:
            logger = __import__('logging').getLogger(__name__)
            logger.warning(f"Base schema '{self.base_schema}' not found for '{self.robot_type}'")
            return self
        
        # Recursively resolve parent schema
        parent = parent.resolve(registry)
        
        # Merge configurations
        merged = self._merge_with(parent)
        self._resolved_cache[cache_key] = merged
        return merged
    
    def _merge_with(self, parent: DatasetSchema) -> DatasetSchema:
        """Merge with parent schema's configuration"""
        merged_feature = {**parent.feature_mapping, **self.feature_mapping}
        merged_image = {**parent.image_mapping, **self.image_mapping}
        
        return DatasetSchema(
            robot_type=self.robot_type,
            feature_mapping=merged_feature,
            feature_dims={**parent.feature_dims, **self.feature_dims},
            image_mapping=merged_image,
            action_mask_spec=self.action_mask_spec or parent.action_mask_spec,
            action_reorder=self.action_reorder or parent.action_reorder,
            state_reorder=self.state_reorder or parent.state_reorder,
            action_mode=self.action_mode or parent.action_mode,
            state_dim=self.state_dim or parent.state_dim,
            action_dim=self.action_dim or parent.action_dim,
            action_layout=self.action_layout or parent.action_layout,
            eef_quaternion_order=self.eef_quaternion_order or parent.eef_quaternion_order,
            eef_quaternion_starts=self.eef_quaternion_starts or parent.eef_quaternion_starts,
            unified_action_reorder=self.unified_action_reorder or parent.unified_action_reorder,
            unified_state_reorder=self.unified_state_reorder or parent.unified_state_reorder,
            unified_feature_mapping=self.unified_feature_mapping or parent.unified_feature_mapping,
            unified_action_mask_spec=self.unified_action_mask_spec or parent.unified_action_mask_spec,
            unified_action_mode=self.unified_action_mode or parent.unified_action_mode,
            embodiment_name=self.embodiment_name or parent.embodiment_name,
            description=self.description or parent.description,
            base_schema=None,  # Already resolved, no longer needed
        )
    
    @classmethod
    def from_config(cls, config: dict) -> DatasetSchema:
        """Create from configuration dictionary"""
        # Handle action_mask_spec string format
        mask_spec = config.get("action_mask_spec")
        if isinstance(mask_spec, str):
            mask_spec = [int(x.strip()) for x in mask_spec.split(",")]
        
        # Handle feature_mapping
        feature_mapping = config.get("feature_mapping", {})
        
        # Handle image_mapping
        image_mapping = config.get("image_mapping", {})
        
        # Handle action_reorder: convert string format if needed
        action_reorder = config.get("action_reorder")
        if isinstance(action_reorder, str):
            # Parse format like "[[0,6],[7,13],[6,7],[13,14]]"
            import ast
            action_reorder = ast.literal_eval(action_reorder)
        
        # Handle state_reorder: same as action_reorder
        state_reorder = config.get("state_reorder")
        if isinstance(state_reorder, str):
            import ast
            state_reorder = ast.literal_eval(state_reorder)
        
        return cls(
            robot_type=config["robot_type"],
            feature_mapping=feature_mapping,
            feature_dims=config.get("feature_dims", {}),
            image_mapping=image_mapping,
            action_mask_spec=mask_spec,
            action_reorder=action_reorder,
            state_reorder=state_reorder,
            action_mode=config.get("action_mode", "joint"),
            state_dim=config.get("state_dim"),
            action_dim=config.get("action_dim"),
            action_layout=config.get("action_layout", []),
            eef_quaternion_order=config.get("eef_quaternion_order"),
            eef_quaternion_starts=config.get("eef_quaternion_starts"),
            unified_action_reorder=config.get("unified_action_reorder"),
            unified_state_reorder=config.get("unified_state_reorder"),
            unified_feature_mapping=config.get("unified_feature_mapping", {}),
            unified_action_mask_spec=config.get("unified_action_mask_spec"),
            unified_action_mode=config.get("unified_action_mode"),
            embodiment_name=config.get("embodiment_name", ""),
            description=config.get("description", ""),
            base_schema=config.get("base_schema"),
        )
    
    def to_config(self) -> dict:
        """Export to configuration dictionary"""
        result = {
            "robot_type": self.robot_type,
        }
        if self.feature_mapping:
            result["feature_mapping"] = self.feature_mapping
        if self.feature_dims:
            result["feature_dims"] = self.feature_dims
        if self.image_mapping:
            result["image_mapping"] = self.image_mapping
        if self.action_mask_spec:
            result["action_mask_spec"] = self.action_mask_spec
        if self.action_reorder:
            result["action_reorder"] = self.action_reorder
        if self.state_reorder:
            result["state_reorder"] = self.state_reorder
        if self.action_mode != "joint":
            result["action_mode"] = self.action_mode
        if self.state_dim is not None:
            result["state_dim"] = self.state_dim
        if self.action_dim is not None:
            result["action_dim"] = self.action_dim
        if self.action_layout:
            result["action_layout"] = self.action_layout
        if self.eef_quaternion_order is not None:
            result["eef_quaternion_order"] = self.eef_quaternion_order
        if self.eef_quaternion_starts is not None:
            result["eef_quaternion_starts"] = self.eef_quaternion_starts
        for name in ("unified_action_reorder", "unified_state_reorder", "unified_feature_mapping",
                     "unified_action_mask_spec", "unified_action_mode", "embodiment_name"):
            if getattr(self, name):
                result[name] = getattr(self, name)
        if self.description:
            result["description"] = self.description
        if self.base_schema:
            result["base_schema"] = self.base_schema
        return result
