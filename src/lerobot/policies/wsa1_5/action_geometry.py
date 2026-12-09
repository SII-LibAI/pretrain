"""WSA action geometry in source feature order, with XYZW quaternions internally."""

import torch


EEF_STATS_REPRESENTATION = "eef_xyzw_relative_quaternion_v1"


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


def _multiply(left, right):
    lv, lw = left[..., :3], left[..., 3:]
    rv, rw = right[..., :3], right[..., 3:]
    xyz = lw * rv + rw * lv + torch.cross(lv.expand_as(rv), rv, dim=-1)
    return torch.cat((xyz, lw * rw - (lv * rv).sum(dim=-1, keepdim=True)), dim=-1)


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
    if order != "wxyz":
        return value
    result = value.clone()
    for slot in quaternion_slices(value.shape[-1], starts):
        result[..., slot] = value[..., slot][..., [3, 0, 1, 2]]
    return result


def transform_action(action, state, schema, mode, *, inverse=False):
    """Apply or undo the current-state anchored action transform in XYZW order."""
    order = schema.eef_quaternion_order
    starts = schema.eef_quaternion_starts
    if mode == "abs":
        return eef_to_xyzw(action, "xyzw", starts) if inverse and order else action
    if mode != "delta":
        raise ValueError(f"Unknown action mode {mode!r}")
    mask = schema.action_mask.to(action.device)
    if mask.numel() != action.shape[-1] or state.shape[-1] != action.shape[-1]:
        raise ValueError("Delta action requires aligned state/action coordinates and an explicit mask")
    anchor = state.unsqueeze(-2)
    offset = torch.where(mask, anchor, 0)
    result = action + offset if inverse else action - offset
    if order:
        for slot in quaternion_slices(action.shape[-1], starts):
            current = anchor[..., slot]
            target = unit_quaternion(action[..., slot])
            if inverse:
                relative = _multiply(current, target)
            else:
                conjugate = torch.cat((-current[..., :3], current[..., 3:]), dim=-1)
                relative = _multiply(conjugate, target)
            result[..., slot] = unit_quaternion(relative)
    return result


def action_stats_metadata(schema, mode):
    if schema.eef_quaternion_order:
        return {"representation": EEF_STATS_REPRESENTATION, "action_mode": mode}
    return {}
