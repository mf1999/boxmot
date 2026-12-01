"""Canonical algorithm settings for DeepOcSort."""

from __future__ import annotations

from dataclasses import dataclass, field

from boxmot.trackers.common.algorithm_config import TrackerConfig


@dataclass(frozen=True, slots=True, kw_only=True)
class DeepOcSortConfig(TrackerConfig):
    """Configure motion-direction matching and adaptive appearance weighting.

    Shared history and association settings are inherited from ``TrackerConfig``.

    Args:
        motion_fusion: First-pass Kalman association mode: off, gate, or blend.
        motion_fusion_lambda: Existing-cost weight when motion fusion blends costs.
        motion_fusion_only_position: Gate centers instead of full box geometry.
        fuse_detection_score: Weight first-pass geometry by detector confidence.
        fuse_iou: Fuse first-pass appearance costs with IoU before weighting.
        delta_t: Observation lookback in frames for estimating motion direction.
        inertia: Weight of the observed velocity-direction term in matching.
        w_association_emb: Base weight of appearance similarity during matching.
        alpha_fixed_emb: Previous-embedding weight for fully confident detections.
            Lower-confidence updates retain more of the previous embedding.
        aw_param: Similarity-ratio cutoff for reducing ambiguous appearance weights.
        use_embeddings: Use supplied appearance embeddings, generating missing
            embeddings from image frames with the configured ReID backend.
        aw_off: Disable adaptive weighting of appearance similarity.
        det_thresh: Minimum detection confidence for the shared tracking kernel.
        motion_fusion_gate_scale: Multiplier for the 95% chi-square gate of
            ``motion_fusion``. It has no effect when ``motion_fusion`` is ``off``.
        ocr_iou_threshold: Similarity threshold of the second (OCR) pass against
            the last observation. None uses ``iou_threshold``.
        emb_geometry_gate: First-pass appearance similarity counts only for pairs
            with a geometric similarity above this value.
        oru: Use observation-centric re-update after an occlusion gap.
        oru_max_obs: Length of the Kalman observation history. Each observed
            frame takes two entries, so ORU replays gaps up to about
            ``oru_max_obs - 2`` frames. A longer gap restores the frozen state.
        r_size_scale: Factor of the measurement noise of area and aspect ratio
            (XYSR filter only).
        q_area_velocity: Process noise of the area velocity (XYSR filter only),
            before ``kalman.noise.process_velocity_scale``.
    """

    delta_t: int = field(default=3, metadata={"gt": 0})
    inertia: float = field(default=0.2, metadata={"ge": 0})
    w_association_emb: float = field(default=0.75, metadata={"ge": 0})
    alpha_fixed_emb: float = field(default=0.95, metadata={"ge": 0.0, "le": 1.0})
    aw_param: float = field(default=0.5, metadata={"ge": 0})
    use_embeddings: bool = True
    aw_off: bool = False
    det_thresh: float = field(default=0.5, metadata={"ge": 0.0, "le": 1.0})

    motion_fusion: str = field(default="off", metadata={"choices": ("off", "gate", "blend")})
    motion_fusion_lambda: float = field(default=0.98, metadata={"ge": 0.0, "le": 1.0})
    motion_fusion_only_position: bool = False
    fuse_detection_score: bool = False
    fuse_iou: bool = False
    motion_fusion_gate_scale: float = field(default=1.0, metadata={"gt": 0.0})

    ocr_iou_threshold: float | None = None
    emb_geometry_gate: float = 0.0
    oru: bool = True
    oru_max_obs: int = field(default=50, metadata={"ge": 2})
    r_size_scale: float = field(default=10.0, metadata={"gt": 0.0})
    q_area_velocity: float = field(default=0.0001, metadata={"ge": 0.0})

    use_cmc: bool = True
    cmc_method: str = field(default="sof", metadata={"choices": ("ecc", "orb", "sof", "sift")})
    cmc_min_conf: float | None = field(default=None, metadata={"ge": 0.0, "le": 1.0})

__all__ = ("DeepOcSortConfig",)
