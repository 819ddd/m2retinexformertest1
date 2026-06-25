"""
PiDiNet Edge Feature Extractor for Multimodal RetinexFormer.

Extracts multi-scale edge features from PiDiNet (Pixel Difference Network),
a lightweight edge detection model (<1M params, 100+ FPS).

Unlike the depth modality (smooth, low-frequency semantic features),
PiDiNet features are high-frequency — they capture edges, boundaries, and
texture — making them ideal for the FAMCAB high-frequency (Yh) branch.
"""

import os
import sys
from types import SimpleNamespace
from typing import Dict, Optional, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import ModalityFeatureExtractor
from .registry import register_modality


def _get_repo_root():
    """Get the absolute path to the repository root."""
    return os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
    )


@register_modality("pidinet")
class PiDiNetFeatureExtractor(ModalityFeatureExtractor):
    """
    Extract multi-scale edge features using a pre-trained PiDiNet model.

    PiDiNet uses Pixel Difference Convolutions (PDC) for efficient edge
    detection.  We extract intermediate features from its 4-stage backbone
    and project them to match RetinexFormer's feature dimensions.

    Config options:
        checkpoint: str — Path to pretrained weights.  Default: None
        freeze: bool     — Freeze encoder.  Default: True
    """

    # Input channel dim from PiDiNet stage-1 features (x1).
    # x1 has high channel diversity (70% effective rank at 40ch projection).
    # Deeper stages x2/x3 are NOT used — they showed severe channel
    # redundancy (25-27% eff rank) when projected to 80/160 channels.
    # Instead, x1 is downsampled (avg_pool ×2 / ×4) for level2/bottleneck.
    X1_CHANNELS = 60

    def __init__(
        self,
        target_dim: int = 40,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(target_dim, config)

        self.checkpoint_path = self.config.get("checkpoint", None)
        self.freeze_encoder = self.config.get("freeze", True)

        # ── Build PiDiNet model ──
        repo_root = _get_repo_root()
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)

        from pidinet.pidinet import pidinet

        args = SimpleNamespace(config="carv4", sa=True, dil=True)
        self.edge_model = pidinet(args)

        # ── Load pretrained weights ──
        if self.checkpoint_path is not None:
            if not os.path.isabs(self.checkpoint_path):
                ckpt_path = os.path.join(repo_root, self.checkpoint_path)
            else:
                ckpt_path = self.checkpoint_path

            if os.path.exists(ckpt_path):
                state_dict = torch.load(ckpt_path, map_location="cpu")
                if "state_dict" in state_dict:
                    state_dict = {
                        k.replace("module.", ""): v
                        for k, v in state_dict["state_dict"].items()
                    }
                self.edge_model.load_state_dict(state_dict, strict=True)
                print(f"[PiDiNet] Loaded checkpoint from {ckpt_path}")
            else:
                print(f"[PiDiNet] WARNING: checkpoint not found at {ckpt_path}")
                print("[PiDiNet] Using randomly initialized weights (not recommended)")
        else:
            print("[PiDiNet] WARNING: no checkpoint specified, using random weights")

        # ── Projection layers to RetinexFormer dimensions ──
        # All three scales use x1 (60ch) as input, with downsampling for
        # deeper levels via avg_pool before the 1×1 projection.
        #   level1:     x1                           → 1×1 Conv(60 → target_dim)
        #   level2:     avg_pool(x1, ×2)             → 1×1 Conv(60 → target_dim*2)
        #   bottleneck: avg_pool(x1, ×4)             → 1×1 Conv(60 → target_dim*4)

        self.edge_proj_level1 = nn.Sequential(
            nn.Conv2d(self.X1_CHANNELS, target_dim, 1, bias=False),
            nn.BatchNorm2d(target_dim),
            nn.GELU(),
        )
        self.edge_proj_level2 = nn.Sequential(
            nn.Conv2d(self.X1_CHANNELS, target_dim * 2, 1, bias=False),
            nn.BatchNorm2d(target_dim * 2),
            nn.GELU(),
        )
        self.edge_proj_bottleneck = nn.Sequential(
            nn.Conv2d(self.X1_CHANNELS, target_dim * 4, 1, bias=False),
            nn.BatchNorm2d(target_dim * 4),
            nn.GELU(),
        )

        # ── Freeze if requested ──
        if self.freeze_encoder:
            self._freeze_model()

    @property
    def name(self) -> str:
        return "pidinet"

    @property
    def output_scales(self) -> Dict[str, int]:
        return {"level1": 1, "level2": 2, "bottleneck": 4}

    def _freeze_model(self):
        """Freeze PiDiNet encoder weights."""
        for param in self.edge_model.parameters():
            param.requires_grad = False
        self.edge_model.eval()
        print("[PiDiNet] Encoder weights frozen")

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Extract multi-scale edge features from PiDiNet stage-1 features only.

        x1 (60ch, H×W) has the highest channel diversity (70% eff rank).
        Deeper stages x2/x3 showed severe redundancy (25-27% eff rank).
        Multi-scale coverage is achieved by downsampling x1 via avg_pool.

        Args:
            x: Input RGB image [B, 3, H, W]

        Returns:
            Dict of edge features at each scale:
                - 'level1':     [B, target_dim,     H,   W  ]
                - 'level2':     [B, target_dim * 2, H/2, W/2]
                - 'bottleneck': [B, target_dim * 4, H/4, W/4]
        """
        with torch.no_grad() if self.freeze_encoder else torch.enable_grad():
            if self.freeze_encoder:
                self.edge_model.eval()

            # Run only Stage 1 of PiDiNet — the shallowest, most diverse features
            feat = self.edge_model.init_block(x)
            s1 = self.edge_model.block1_1(feat)
            s1 = self.edge_model.block1_2(s1)
            x1 = self.edge_model.block1_3(s1)   # [B, 60, H, W]

        # Project x1 at full resolution → level1
        edge_level1 = self.edge_proj_level1(x1)                     # [B, target_dim, H, W]

        # Downsample x1 (×2) and project → level2
        x1_ds2 = F.avg_pool2d(x1, kernel_size=2, stride=2)         # [B, 60, H/2, W/2]
        edge_level2 = self.edge_proj_level2(x1_ds2)                 # [B, target_dim*2, H/2, W/2]

        # Downsample x1 (×4) and project → bottleneck
        x1_ds4 = F.avg_pool2d(x1, kernel_size=4, stride=4)         # [B, 60, H/4, W/4]
        edge_bottleneck = self.edge_proj_bottleneck(x1_ds4)         # [B, target_dim*4, H/4, W/4]

        return {
            "level1": edge_level1,
            "level2": edge_level2,
            "bottleneck": edge_bottleneck,
        }

    def get_visualization(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        """
        Get edge detection visualization.

        Returns the final fused edge map (sigmoid, range [0, 1]).
        """
        with torch.no_grad():
            self.edge_model.eval()
            outputs = self.edge_model(x)
            # outputs[4] is the combined edge map (already sigmoid)
            return outputs[4]
