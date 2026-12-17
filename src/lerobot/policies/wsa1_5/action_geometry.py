"""WSA action geometry in source feature order, with XYZW quaternions internally."""

import torch


EEF_STATS_REPRESENTATION = "eef_xyzw_absolute_quaternion_v1"
LEGACY_EEF_STATS_REPRESENTATION = "eef_xyzw_relative_quaternion_v1"


def quaternion_slices(dim, starts=None):
    if starts is not None:
        if any(start < 0 or start + 4 > dim for start in starts):
            raise ValueError(f"Quaternion offsets {starts} do not fit in {dim} dimensions")
        return tuple(slice(start, start + 4) for start in starts)
    if dim in (7, 8):
        return (slice(3, 7),)
    if dim in (14, 16):
        stride = dim // 2
        return (slice(3, 7), slice(stride + 3, stride + 7))
    raise ValueError(f"Expected one or two xyz+quaternion EEF blocks, got {dim} dimensions")


def unit_quaternion(quat):
    norm = quat.norm(dim=-1, keepdim=True)
    if not torch.isfinite(norm).all() or (norm <= 1e-6).any():
        raise ValueError("EEF pose contains a degenerate quaternion")
    quat = quat / norm
    return torch.where(quat[..., 3:] < 0, -quat, quat)


def eef_to_xyzw(value, order, starts=None):
    if order is None:
        return value
    if order not in {"xyzw", "wxyz"}:
        raise ValueError(f"Unknown EEF quaternion order {order!r}")
    result = value.clone()
    for slot in quaternion_slices(value.shape[-1], starts):
        quat = value[..., slot]
        if order == "wxyz":
            quat = quat[..., [1, 2, 3, 0]]
        result[..., slot] = unit_quaternion(quat)
    return result


def eef_from_xyzw(value, order, starts=None):
    if order is None:
        return value
    if order not in {"xyzw", "wxyz"}:
        raise ValueError(f"Unknown EEF quaternion order {order!r}")
    result = value.clone()
    for slot in quaternion_slices(value.shape[-1], starts):
        quat = unit_quaternion(value[..., slot])
        result[..., slot] = quat[..., [3, 0, 1, 2]] if order == "wxyz" else quat
    return result


def transform_action(action, state, schema, mode, *, inverse=False):
    """Apply or undo the schema-masked difference from the current state."""
    if mode == "abs":
        return action
    if mode != "delta":
        raise ValueError(f"Unknown action mode {mode!r}")
    mask = schema.action_mask.to(action.device)
    if mask.numel() != action.shape[-1] or state.shape[-1] != action.shape[-1]:
        raise ValueError("Delta action requires aligned state/action coordinates and an explicit mask")
    anchor = state.unsqueeze(-2)
    offset = torch.where(mask, anchor, 0)
    return action + offset if inverse else action - offset


def action_stats_metadata(schema, mode):
    if schema.eef_quaternion_order:
        return {"representation": EEF_STATS_REPRESENTATION, "action_mode": mode}
    return {}
