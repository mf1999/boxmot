"""
Live CLIP-ReID inference for BoxMOT 26 (sibenik fork).

BoxMOT 26 removed the CLIP-ReID backbone. The fork restores it from tag v18.0.0
in ``boxmot/reid/backbones/clip/``. This module is the smallest inference path
that reproduces the v18 embeddings bit for bit. It copies the v18 code of
``ReIDModelRegistry.build_model`` and ``load_pretrained_weights``,
``BaseModelBackend.__init__``, ``get_crops`` and ``get_features``, and
``PyTorchBackend.load_model`` and ``forward``. It does not use the v26
preprocessing, because the v26 resize and normalization differ.

Spec
~~~~
``spec`` is a dict with the keys ``name`` (CLIP model name), ``size`` (height,
width), ``mean``, ``std`` and ``neck_feat`` ("before" or "after"). It gives the
setup that trained the checkpoint. With ``spec=None``, the module keeps the v18
default: ViT-B/16, input 256x128 (256x256 when the file name has "veri" or
"vehicleid"), mean and std 0.5, neck feature "after".

Limits (not copied from v18): oriented boxes, the half-precision export paths
and the weight download. Only axis-aligned boxes ``[x1, y1, x2, y2]`` are valid.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import torch

# v18 core/config.py: the class count comes from the second part of the file name.
_NR_CLASSES = {"market1501": 751, "duke": 702, "veri": 576, "vehicleid": 576}


def _get_nr_classes(weights: Path) -> int:
    return _NR_CLASSES.get(weights.name.split("_")[1], 1)  # v18 behavior


def _build_model(weights: Path, spec: dict | None):
    from .backbones.clip.config.defaults import _C
    from .backbones.clip.make_model import make_model

    cfg = _C.clone()
    cfg.defrost()
    if spec is not None:
        cfg.MODEL.NAME = spec["name"]
        cfg.INPUT.SIZE_TRAIN = list(spec["size"])
        cfg.INPUT.SIZE_TEST = list(spec["size"])
        cfg.TEST.NECK_FEAT = spec["neck_feat"]
    elif "vehicleid" in weights.name or "veri" in weights.name:
        cfg.INPUT.SIZE_TRAIN = [256, 256]
        cfg.INPUT.SIZE_TEST = [256, 256]
    return make_model(cfg, num_class=_get_nr_classes(weights), camera_num=2, view_num=1)


def _load_pretrained_weights(model, weight_path: Path) -> None:
    # v18 ReIDModelRegistry.load_pretrained_weights, branch without "lmbn".
    checkpoint = torch.load(weight_path, map_location="cpu", weights_only=False, encoding="latin1")
    state_dict = checkpoint.get("state_dict", checkpoint)
    model_dict = model.state_dict()
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        key = k[7:] if k.startswith("module.") else k
        if key in model_dict and model_dict[key].size() == v.size():
            new_state_dict[key] = v
    model_dict.update(new_state_dict)
    model.load_state_dict(model_dict)


class ClipReID:
    """Load a CLIP-ReID checkpoint and compute L2-normalized embeddings."""

    def __init__(self, weights, device, half: bool = False, spec: dict | None = None):
        self.weights = Path(weights)
        self.device = torch.device(device) if isinstance(device, str) else device
        self.half = half
        self.spec = spec
        self.model = _build_model(self.weights, spec)
        if self.weights.is_file():
            _load_pretrained_weights(self.model, self.weights)
        self.model.to(self.device).eval()
        self.model.half() if half else self.model.float()

        mean, std = (spec["mean"], spec["std"]) if spec is not None else ((0.5,) * 3, (0.5,) * 3)
        self.mean_array = torch.tensor(mean, device=self.device).view(1, 3, 1, 1)
        self.std_array = torch.tensor(std, device=self.device).view(1, 3, 1, 1)
        if spec is not None:
            self.input_shape = tuple(spec["size"])
        elif "vehicleid" in self.weights.name or "veri" in self.weights.name:
            self.input_shape = (256, 256)
        else:
            self.input_shape = (256, 128)

    def get_crops(self, xyxys, img):
        # v18 BaseModelBackend.get_crops, axis-aligned boxes only.
        h, w = img.shape[:2]
        xyxys = np.asarray(xyxys, dtype=np.float32)
        if xyxys.size == 0:
            xyxys = xyxys.reshape(0, 4)
        elif xyxys.ndim == 1:
            xyxys = xyxys.reshape(1, -1)
        if xyxys.shape[1] < 4:
            raise ValueError("Expected detections with at least 4 coordinates")
        if xyxys.shape[1] in (5, 7, 9):
            raise ValueError("Oriented boxes are not supported: pass [x1, y1, x2, y2]")

        crops = torch.empty(
            (len(xyxys), 3, *self.input_shape),
            dtype=torch.half if self.half else torch.float,
            device=self.device,
        )
        for i, box in enumerate(xyxys):
            x1, y1, x2, y2 = box[:4].astype(np.float32, copy=False).round().astype("int")
            cx1, cy1 = max(0, x1), max(0, y1)
            cx2, cy2 = min(w, x2), min(h, y2)
            if cx2 > cx1 and cy2 > cy1:
                crop = img[cy1:cy2, cx1:cx2]
            else:
                crop = np.zeros((self.input_shape[0], self.input_shape[1], 3), dtype=np.uint8)
            crop = cv2.resize(crop, (self.input_shape[1], self.input_shape[0]),
                              interpolation=cv2.INTER_LINEAR)
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            crop = torch.from_numpy(crop).to(self.device, dtype=torch.half if self.half else torch.float)
            crops[i] = torch.permute(crop, (2, 0, 1))
        crops = crops / 255.0
        return (crops - self.mean_array) / self.std_array

    @torch.no_grad()
    def get_features(self, xyxys, img):
        xyxys = np.asarray(xyxys)
        if xyxys.size != 0:
            crops = self.get_crops(xyxys, img)
            if self.half and crops.dtype != torch.float16:
                crops = crops.half()
            features = self.model(crops)
            if isinstance(features, (list, tuple)):
                features = features[0] if len(features) == 1 else list(features)
            features = features.cpu().numpy() if isinstance(features, torch.Tensor) else features
        else:
            features = np.array([])
        return features / np.linalg.norm(features, axis=-1, keepdims=True)
