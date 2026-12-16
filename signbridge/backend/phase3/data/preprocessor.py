"""Pose preprocessing pipeline: raw .pose -> model-ready modality tensors.

Processing order (see docs/phases/PHASE_3.md):
    1. Extract named pose components (by name, never by assumed flat offset)
    2. FPS normalization (interpolate to TARGET_FPS)
    3. Build confidence/validity masks (threshold CONFIDENCE_THRESHOLD)
    4. Compute valid spatial references (shoulder midpoint, per frame)
    5. Spatial normalization (image-space ref/scale shared by body-image/
       hands/face; a separate world-space ref/scale for body-world)
    6. Apply confidence masking (zero invalid coords, keep the mask)
    7. Temporal downsampling (factor 2, mask-aware pooling)
    8. Return tensors + masks (mask always accompanies the coordinates)

All named-component extraction is driven by the actual ``PoseHeader`` read
from each file — component order/offsets are never assumed to be fixed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from pose_format import Pose
from pose_format.pose_header import PoseHeader

from backend.core.logger import get_logger
from backend.phase3.constants import (
    CONFIDENCE_THRESHOLD,
    FACE_INDICES_FLAT,
    IMAGE_SHOULDER_LANDMARK_LEFT,
    IMAGE_SHOULDER_LANDMARK_RIGHT,
    MIN_SCALE,
    TARGET_FPS,
    TEMPORAL_DOWNSAMPLE_FACTOR,
)

logger = get_logger(__name__)

REQUIRED_COMPONENTS = (
    "POSE_LANDMARKS",
    "FACE_LANDMARKS",
    "LEFT_HAND_LANDMARKS",
    "RIGHT_HAND_LANDMARKS",
    "POSE_WORLD_LANDMARKS",
)


@dataclass
class ProcessedSample:
    """Model-ready output of the preprocessing pipeline for one sample."""

    body: np.ndarray  # (T, 198) float32
    body_valid: np.ndarray  # (T, 66) float32 {0,1}
    hands: np.ndarray  # (T, 126) float32
    hands_valid: np.ndarray  # (T, 42) float32 {0,1}
    face: np.ndarray  # (T, 204) float32
    face_valid: np.ndarray  # (T, 68) float32 {0,1}
    length: int
    source_fps: float
    source_num_frames: int
    warnings: list[str] = field(default_factory=list)


def get_component_slices(header: PoseHeader) -> dict[str, slice]:
    """Map component name -> slice into the flat (576-point) point axis.

    Built from the header actually read from the file, never assumed.
    """
    slices: dict[str, slice] = {}
    offset = 0
    for comp in header.components:
        n = len(comp.points)
        slices[comp.name] = slice(offset, offset + n)
        offset += n
    missing = [c for c in REQUIRED_COMPONENTS if c not in slices]
    if missing:
        raise ValueError(
            f"Pose file is missing required components: {missing}. Found: {list(slices)}"
        )
    return slices


def load_raw(pose: Pose) -> tuple[np.ndarray, np.ndarray, dict[str, slice]]:
    """Extract raw (T, 576, 3) coords and (T, 576) confidence from a Pose object.

    Squeezes the single-person axis and fills masked (undetected) points with 0
    — those points are separately identified as invalid via the confidence array.
    """
    slices = get_component_slices(pose.header)
    data = pose.body.data  # (T, people, 576, 3) masked array
    conf = pose.body.confidence  # (T, people, 576)
    if data.shape[1] != 1:
        raise ValueError(
            f"Expected single-person pose data, got {data.shape[1]} people"
        )
    coords = np.ma.filled(data[:, 0, :, :], 0.0).astype(np.float32)  # (T, 576, 3)
    confidence = np.asarray(conf[:, 0, :], dtype=np.float32)  # (T, 576)
    return coords, confidence, slices


def _resample_fps(
    coords: np.ndarray, confidence: np.ndarray, source_fps: float, target_fps: float
):
    """Validity-aware linear resampling of coords + confidence to target_fps.

    A target frame between source frames ``lo`` and ``hi`` (weight ``w`` towards ``hi``)
    is interpolated only where both bracketing points are valid. Where exactly one is
    valid, it takes that point if it is also the nearer one, otherwise it is invalid.
    Undetected points are zero-filled upstream, so blending them would drag coordinates
    towards the image origin while the blended confidence could still pass the threshold.
    Identity if source_fps == target_fps.
    """
    t_orig = coords.shape[0]
    if t_orig <= 1 or abs(source_fps - target_fps) < 1e-6:
        return coords, confidence

    duration = (t_orig - 1) / source_fps
    t_new = max(1, int(round(duration * target_fps)) + 1)
    src_times = np.arange(t_orig) / source_fps
    dst_times = np.clip(np.arange(t_new) / target_fps, src_times[0], src_times[-1])

    pos = np.interp(dst_times, src_times, np.arange(t_orig, dtype=np.float64))
    lo = np.clip(np.floor(pos).astype(np.int64), 0, t_orig - 1)
    hi = np.clip(lo + 1, 0, t_orig - 1)
    w = (pos - lo)[:, None]

    valid = confidence >= CONFIDENCE_THRESHOLD
    v_lo, v_hi = valid[lo], valid[hi]
    both = v_lo & v_hi
    take_lo = ~both & v_lo & (w < 0.5)
    take_hi = ~both & v_hi & (w >= 0.5)

    blend_c = (1 - w)[..., None] * coords[lo] + w[..., None] * coords[hi]
    blend_f = (1 - w) * confidence[lo] + w * confidence[hi]
    new_coords = np.where(
        both[..., None],
        blend_c,
        np.where(take_lo[..., None], coords[lo], np.where(take_hi[..., None], coords[hi], 0.0)),
    )
    new_conf = np.where(
        both, blend_f, np.where(take_lo, confidence[lo], np.where(take_hi, confidence[hi], 0.0))
    )
    return new_coords.astype(np.float32), new_conf.astype(np.float32)


def _fill_invalid_refs(ref: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Forward-fill then back-fill an invalid per-frame reference/scale array.

    Forward-fill propagates the last valid value to subsequent invalid frames.
    Back-fill then handles any leading frames (before the first valid frame)
    that forward-fill could not reach, using the next valid value instead.
    """
    out = ref.copy()
    t = out.shape[0]
    filled = valid.copy()

    last_valid_val = None
    for i in range(t):
        if valid[i]:
            last_valid_val = out[i].copy()
        elif last_valid_val is not None:
            out[i] = last_valid_val
            filled[i] = True

    next_valid_val = None
    for i in range(t - 1, -1, -1):
        if valid[i]:
            next_valid_val = out[i].copy()
        elif not filled[i] and next_valid_val is not None:
            out[i] = next_valid_val
            filled[i] = True

    return out


def _compute_shoulder_ref_scale(
    points: np.ndarray, point_confidence: np.ndarray, warnings: list[str], label: str
) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame shoulder-midpoint reference + Euclidean-distance scale.

    points: (T, 33, 3) POSE_LANDMARKS or POSE_WORLD_LANDMARKS.
    point_confidence: (T, 33) matching confidence.
    Degenerate/invalid frames fall back to the nearest valid frame's ref/scale.
    """
    left = points[:, IMAGE_SHOULDER_LANDMARK_LEFT, :]
    right = points[:, IMAGE_SHOULDER_LANDMARK_RIGHT, :]
    left_valid = (
        point_confidence[:, IMAGE_SHOULDER_LANDMARK_LEFT] >= CONFIDENCE_THRESHOLD
    )
    right_valid = (
        point_confidence[:, IMAGE_SHOULDER_LANDMARK_RIGHT] >= CONFIDENCE_THRESHOLD
    )

    ref = (left + right) / 2.0
    scale = np.linalg.norm(left - right, axis=-1)
    frame_valid = left_valid & right_valid & (scale >= MIN_SCALE)

    if not frame_valid.any():
        warnings.append(
            f"{label}: no frame had a valid shoulder reference; using identity normalization"
        )
        return np.zeros_like(ref), np.ones(ref.shape[0], dtype=np.float32)

    n_invalid = int((~frame_valid).sum())
    if n_invalid > 0:
        warnings.append(
            f"{label}: {n_invalid}/{len(frame_valid)} frames had degenerate shoulder refs, filled from nearest valid frame"
        )

    ref = _fill_invalid_refs(ref, frame_valid)
    scale = _fill_invalid_refs(scale[:, None], frame_valid)[:, 0]
    scale = np.maximum(scale, MIN_SCALE)
    return ref.astype(np.float32), scale.astype(np.float32)


def _normalize(points: np.ndarray, ref: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """(points - ref) / scale, broadcast over the point axis."""
    return (points - ref[:, None, :]) / scale[:, None, None]


def _mask_and_flatten(
    points: np.ndarray, point_valid: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Zero out invalid points, flatten (T, P, 3) -> (T, P*3), return validity (T, P) float."""
    masked = points * point_valid[:, :, None]
    t, p, d = masked.shape
    return masked.reshape(t, p * d).astype(np.float32), point_valid.astype(np.float32)


def _pool_pair(
    a: np.ndarray, a_mask: np.ndarray, b: np.ndarray | None, b_mask: np.ndarray | None
):
    """Mask-aware pooling of one or two frames' (P,) or (P*3,) values.

    If both valid: average. If only one valid: use it. If neither: zero.
    A ``None`` partner (odd-T final frame) is treated as entirely invalid.
    """
    if b is None:
        return a * a_mask, a_mask
    both = a_mask * b_mask
    only_a = a_mask * (1 - b_mask)
    only_b = (1 - a_mask) * b_mask
    pooled = both * ((a + b) / 2.0) + only_a * a + only_b * b
    mask = np.clip(a_mask + b_mask, 0, 1)
    return pooled, mask


def _temporal_downsample(
    coords: np.ndarray, valid: np.ndarray, num_points: int, factor: int
):
    """Mask-aware temporal pooling by ``factor`` (only factor=2 is used by spec).

    coords: (T, P*3) already confidence-masked. valid: (T, P) validity mask.
    Preserves the final real frame when T is odd (no artificial zero-padding).
    """
    assert factor == 2, "only factor=2 downsampling is specified"
    t = coords.shape[0]
    coords_pts = coords.reshape(t, num_points, 3)
    n_pairs = t // 2
    out_coords = np.empty((n_pairs + (t % 2), num_points, 3), dtype=np.float32)
    out_valid = np.empty((n_pairs + (t % 2), num_points), dtype=np.float32)

    for i in range(n_pairs):
        a, am = coords_pts[2 * i], valid[2 * i]
        b, bm = coords_pts[2 * i + 1], valid[2 * i + 1]
        pooled, mask = _pool_pair(a, am[:, None], b, bm[:, None])
        out_coords[i] = pooled
        out_valid[i] = mask[:, 0]

    if t % 2 == 1:
        out_coords[n_pairs] = coords_pts[t - 1] * valid[t - 1][:, None]
        out_valid[n_pairs] = valid[t - 1]

    return out_coords.reshape(out_coords.shape[0], num_points * 3), out_valid


class PosePreprocessor:
    """Full preprocessing pipeline from a loaded ``pose_format.Pose`` to model tensors."""

    def process(self, pose: Pose) -> ProcessedSample:
        warnings: list[str] = []
        source_fps = float(pose.body.fps)
        coords, confidence, slices = load_raw(pose)
        source_num_frames = coords.shape[0]

        # 2. FPS normalization
        coords, confidence = _resample_fps(coords, confidence, source_fps, TARGET_FPS)

        # 1(b)/3. Slice named components + build validity (post-resample confidence)
        body_img_pts = coords[:, slices["POSE_LANDMARKS"], :]
        body_img_conf = confidence[:, slices["POSE_LANDMARKS"]]
        body_world_pts = coords[:, slices["POSE_WORLD_LANDMARKS"], :]
        body_world_conf = confidence[:, slices["POSE_WORLD_LANDMARKS"]]
        left_hand_pts = coords[:, slices["LEFT_HAND_LANDMARKS"], :]
        left_hand_conf = confidence[:, slices["LEFT_HAND_LANDMARKS"]]
        right_hand_pts = coords[:, slices["RIGHT_HAND_LANDMARKS"], :]
        right_hand_conf = confidence[:, slices["RIGHT_HAND_LANDMARKS"]]
        face_all_pts = coords[:, slices["FACE_LANDMARKS"], :]
        face_all_conf = confidence[:, slices["FACE_LANDMARKS"]]
        face_pts = face_all_pts[:, FACE_INDICES_FLAT, :]
        face_conf = face_all_conf[:, FACE_INDICES_FLAT]

        # 4. Valid spatial references (image-space shared; world-space separate)
        image_ref, image_scale = _compute_shoulder_ref_scale(
            body_img_pts, body_img_conf, warnings, "image-space"
        )
        world_ref, world_scale = _compute_shoulder_ref_scale(
            body_world_pts, body_world_conf, warnings, "world-space"
        )

        # 5. Spatial normalization
        body_img_norm = _normalize(body_img_pts, image_ref, image_scale)
        body_world_norm = _normalize(body_world_pts, world_ref, world_scale)
        left_hand_norm = _normalize(left_hand_pts, image_ref, image_scale)
        right_hand_norm = _normalize(right_hand_pts, image_ref, image_scale)
        face_norm = _normalize(face_pts, image_ref, image_scale)

        # 6. Confidence masking (zero invalid + carry the mask)
        body_img_valid = body_img_conf >= CONFIDENCE_THRESHOLD
        body_world_valid = body_world_conf >= CONFIDENCE_THRESHOLD
        left_hand_valid = left_hand_conf >= CONFIDENCE_THRESHOLD
        right_hand_valid = right_hand_conf >= CONFIDENCE_THRESHOLD
        face_valid = face_conf >= CONFIDENCE_THRESHOLD

        body_img_flat, body_img_v = _mask_and_flatten(body_img_norm, body_img_valid)
        body_world_flat, body_world_v = _mask_and_flatten(
            body_world_norm, body_world_valid
        )
        hands_left_flat, hands_left_v = _mask_and_flatten(
            left_hand_norm, left_hand_valid
        )
        hands_right_flat, hands_right_v = _mask_and_flatten(
            right_hand_norm, right_hand_valid
        )
        face_flat, face_v = _mask_and_flatten(face_norm, face_valid)

        body_coords = np.concatenate(
            [body_img_flat, body_world_flat], axis=1
        )  # (T, 198)
        body_valid = np.concatenate([body_img_v, body_world_v], axis=1)  # (T, 66)
        hands_coords = np.concatenate(
            [hands_left_flat, hands_right_flat], axis=1
        )  # (T, 126)
        hands_valid = np.concatenate([hands_left_v, hands_right_v], axis=1)  # (T, 42)
        face_coords = face_flat  # (T, 204)
        face_valid = face_v  # (T, 68)

        # 7. Temporal downsampling (mask-aware, factor 2)
        body_coords, body_valid = _temporal_downsample(
            body_coords, body_valid, 66, TEMPORAL_DOWNSAMPLE_FACTOR
        )
        hands_coords, hands_valid = _temporal_downsample(
            hands_coords, hands_valid, 42, TEMPORAL_DOWNSAMPLE_FACTOR
        )
        face_coords, face_valid = _temporal_downsample(
            face_coords, face_valid, 68, TEMPORAL_DOWNSAMPLE_FACTOR
        )

        return ProcessedSample(
            body=body_coords,
            body_valid=body_valid,
            hands=hands_coords,
            hands_valid=hands_valid,
            face=face_coords,
            face_valid=face_valid,
            length=body_coords.shape[0],
            source_fps=source_fps,
            source_num_frames=source_num_frames,
            warnings=warnings,
        )
