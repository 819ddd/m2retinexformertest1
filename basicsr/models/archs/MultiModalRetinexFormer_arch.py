"""
MultiModal RetinexFormer Architecture.

This module provides a modular, pluggable architecture for adding multiple
modalities (depth, segmentation, saliency, etc.) to RetinexFormer.

The design follows these principles:
1. Each modality is independent and can be enabled/disabled via config
2. New modalities can be added without modifying the core architecture
3. Multiple modalities can be fused together
4. Backward compatible with original RetinexFormer

Usage in config (yml):
    network_g:
      type: MultiModalRetinexFormer
      in_channels: 3
      out_channels: 3
      n_feat: 40
      stage: 3
      num_blocks: [1, 2, 2]

      # Modalities are defined here - add/remove as needed
      modalities:
        depth:
          enabled: true
          encoder: vits
          checkpoint: path/to/checkpoint.pth
          freeze: true
        segmentation:
          enabled: true
          model: deeplabv3
          checkpoint: path/to/seg_checkpoint.pth
        # Add more modalities here...

      # Global fusion settings
      fusion_type: gate  # or 'add', 'concat', 'attention'
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import math
import warnings
from typing import Dict, List, Optional, Any

from .modalities import get_modality, get_available_modalities, ModalityFeatureExtractor


# =============================================================================
# Utility Functions
# =============================================================================


def _no_grad_trunc_normal_(tensor, mean, std, a, b):
    def norm_cdf(x):
        return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

    if (mean < a - 2 * std) or (mean > b + 2 * std):
        warnings.warn(
            "mean is more than 2 std from [a, b] in nn.init.trunc_normal_. "
            "The distribution of values may be incorrect.",
            stacklevel=2,
        )
    with torch.no_grad():
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)
        tensor.uniform_(2 * l - 1, 2 * u - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.0))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor


def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)


class GELU(nn.Module):
    def forward(self, x):
        return F.gelu(x)


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.fn = fn
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, *args, **kwargs):
        x = self.norm(x)
        return self.fn(x, *args, **kwargs)


# =============================================================================
# Multimodal Feature Manager
# =============================================================================


class ModalityManager(nn.Module):
    """
    Manages loading and feature extraction for multiple modalities.

    This class handles:
    1. Dynamic loading of modality extractors based on config
    2. Coordinating feature extraction across all modalities
    3. Providing features at each scale level
    """

    def __init__(
        self,
        modalities_config: Optional[Dict[str, Dict[str, Any]]],
        target_dim: int = 40,
    ):
        super().__init__()
        self.target_dim = target_dim
        self.modality_names: List[str] = []
        self.extractors = nn.ModuleDict()

        if modalities_config is None:
            return

        # Load each enabled modality
        for mod_name, mod_config in modalities_config.items():
            if not mod_config.get("enabled", True):
                continue

            try:
                extractor = get_modality(
                    name=mod_name,
                    target_dim=target_dim,
                    config=mod_config,
                )
                self.extractors[mod_name] = extractor
                self.modality_names.append(mod_name)
                print(f"[ModalityManager] Loaded modality: {mod_name}")
            except ValueError as e:
                print(
                    f"[ModalityManager] Warning: Could not load modality '{mod_name}': {e}"
                )

    @property
    def num_modalities(self) -> int:
        return len(self.modality_names)

    @property
    def has_modalities(self) -> bool:
        return self.num_modalities > 0

    def forward(self, x: torch.Tensor) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        Extract features from all modalities.

        Args:
            x: Input image [B, 3, H, W]

        Returns:
            Dict[modality_name, Dict[scale_name, tensor]]
        """
        all_features = {}

        for mod_name in self.modality_names:
            extractor = self.extractors[mod_name]
            all_features[mod_name] = extractor(x)

        return all_features

    def get_features_at_scale(
        self,
        all_features: Dict[str, Dict[str, torch.Tensor]],
        scale: str,
    ) -> Dict[str, torch.Tensor]:
        """
        Get features from all modalities at a specific scale.

        Args:
            all_features: Features from forward()
            scale: Scale name ('level1', 'level2', 'bottleneck')

        Returns:
            Dict[modality_name, tensor]
        """
        scale_features = {}
        for mod_name, features in all_features.items():
            if scale in features:
                scale_features[mod_name] = features[scale]
        return scale_features


# =============================================================================
# Cross-Attention for Multimodal Fusion
# =============================================================================


class MultiModalCrossAttention(nn.Module):
    """
    Cross-attention module that fuses RGB features with multiple modality features.

    RGB features serve as queries, while modality features provide keys and values.
    Multiple modalities are fused using the specified fusion strategy.
    """

    def __init__(
        self,
        dim: int,
        dim_head: int = 64,
        heads: int = 8,
        num_modalities: int = 1,
        fusion_type: str = "gate",
    ):
        super().__init__()
        self.num_heads = heads
        self.dim_head = dim_head
        self.num_modalities = num_modalities
        self.fusion_type = fusion_type
        self.scale = dim_head**-0.5

        # Query projection (from RGB features)
        self.to_q = nn.Linear(dim, dim_head * heads, bias=False)

        # Key and Value projections for each modality
        self.to_k = nn.ModuleList(
            [
                nn.Linear(dim, dim_head * heads, bias=False)
                for _ in range(max(1, num_modalities))
            ]
        )
        self.to_v = nn.ModuleList(
            [
                nn.Linear(dim, dim_head * heads, bias=False)
                for _ in range(max(1, num_modalities))
            ]
        )

        # Learnable temperature
        self.rescale = nn.Parameter(torch.ones(heads, 1, 1))

        # Output projection
        self.proj = nn.Linear(dim_head * heads, dim, bias=True)

        # Fusion mechanism
        if fusion_type == "gate" and num_modalities > 0:
            self.fusion_gate = nn.Sequential(
                nn.Linear(dim * 2, dim),
                nn.Sigmoid(),
            )

    def forward(
        self,
        x: torch.Tensor,
        modality_feats: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Args:
            x: RGB features [B, H, W, C]
            modality_feats: Dict of modality features, each [B, H, W, C]

        Returns:
            Fused features [B, H, W, C]
        """
        if not modality_feats:
            return x

        b, h, w, c = x.shape
        x_flat = x.reshape(b, h * w, c)

        # Query from RGB
        q = self.to_q(x_flat)
        q = rearrange(q, "b n (h d) -> b h n d", h=self.num_heads)
        q = q.transpose(-2, -1)
        q = F.normalize(q, dim=-1, p=2)

        # Process each modality
        out_accumulated = None
        mod_list = list(modality_feats.values())

        for i, mod_feat in enumerate(mod_list):
            if i >= len(self.to_k):
                break

            mod_flat = mod_feat.reshape(b, h * w, c)

            k = self.to_k[i](mod_flat)
            v = self.to_v[i](mod_flat)

            k = rearrange(k, "b n (h d) -> b h n d", h=self.num_heads)
            v = rearrange(v, "b n (h d) -> b h n d", h=self.num_heads)

            k = k.transpose(-2, -1)
            v = v.transpose(-2, -1)
            k = F.normalize(k, dim=-1, p=2)

            # Attention
            attn = (k @ q.transpose(-2, -1)) * self.rescale
            attn = attn.softmax(dim=-1)
            out = attn @ v

            out = out.permute(0, 3, 1, 2).reshape(
                b, h * w, self.num_heads * self.dim_head
            )
            out = self.proj(out).view(b, h, w, c)

            # Accumulate based on fusion type
            if out_accumulated is None:
                out_accumulated = out
            elif self.fusion_type == "add":
                out_accumulated = out_accumulated + out
            elif self.fusion_type == "gate":
                gate_input = torch.cat([out_accumulated, out], dim=-1)
                gate = self.fusion_gate(gate_input)
                out_accumulated = gate * out_accumulated + (1 - gate) * out
            else:
                out_accumulated = out_accumulated + out

        return out_accumulated if out_accumulated is not None else x


# =============================================================================
# Multimodal Illumination-Guided Multi-head Self-Attention
# =============================================================================


class MultiModal_IG_MSA(nn.Module):
    """
    Illumination-Guided MSA with optional multimodal cross-attention.

    Extends IG_MSA by adding a parallel cross-attention branch for
    any number of auxiliary modalities.
    """

    def __init__(
        self,
        dim: int,
        dim_head: int = 64,
        heads: int = 8,
        num_modalities: int = 0,
        fusion_type: str = "gate",
    ):
        super().__init__()
        self.num_heads = heads
        self.dim_head = dim_head
        self.num_modalities = num_modalities
        self.fusion_type = fusion_type

        # Self-attention projections
        self.to_q = nn.Linear(dim, dim_head * heads, bias=False)
        self.to_k = nn.Linear(dim, dim_head * heads, bias=False)
        self.to_v = nn.Linear(dim, dim_head * heads, bias=False)
        self.rescale = nn.Parameter(torch.ones(heads, 1, 1))

        # Cross-attention for modalities
        if num_modalities > 0:
            self.cross_attn = MultiModalCrossAttention(
                dim=dim,
                dim_head=dim_head,
                heads=heads,
                num_modalities=num_modalities,
                fusion_type=fusion_type,
            )

            # Final fusion gate
            if fusion_type == "gate":
                self.final_gate = nn.Sequential(
                    nn.Linear(dim * 2, dim),
                    nn.Sigmoid(),
                )

        # Output projection
        self.proj = nn.Linear(dim_head * heads, dim, bias=True)

        # Positional embedding
        self.pos_emb = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, bias=False, groups=dim),
            GELU(),
            nn.Conv2d(dim, dim, 3, 1, 1, bias=False, groups=dim),
        )
        self.dim = dim

    def forward(
        self,
        x_in: torch.Tensor,
        illu_fea_trans: torch.Tensor,
        modality_feats: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        Args:
            x_in: Input features [B, H, W, C]
            illu_fea_trans: Illumination features [B, H, W, C]
            modality_feats: Dict of modality features [B, H, W, C] (optional)
        """
        b, h, w, c = x_in.shape
        x = x_in.reshape(b, h * w, c)

        # Self-attention with illumination guidance
        q_inp = self.to_q(x)
        k_inp = self.to_k(x)
        v_inp = self.to_v(x)

        illu_attn = illu_fea_trans
        q, k, v, illu_attn = map(
            lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.num_heads),
            (q_inp, k_inp, v_inp, illu_attn.flatten(1, 2)),
        )

        v = v * illu_attn

        q = q.transpose(-2, -1)
        k = k.transpose(-2, -1)
        v = v.transpose(-2, -1)
        q = F.normalize(q, dim=-1, p=2)
        k = F.normalize(k, dim=-1, p=2)

        attn = (k @ q.transpose(-2, -1)) * self.rescale
        attn = attn.softmax(dim=-1)
        x_self = attn @ v

        x_self = x_self.permute(0, 3, 1, 2).reshape(
            b, h * w, self.num_heads * self.dim_head
        )
        out_self = self.proj(x_self).view(b, h, w, c)

        # Add positional embedding
        out_p = self.pos_emb(v_inp.reshape(b, h, w, c).permute(0, 3, 1, 2)).permute(
            0, 2, 3, 1
        )
        out_self = out_self + out_p

        # Cross-attention with modalities
        if self.num_modalities > 0 and modality_feats:
            out_cross = self.cross_attn(x_in, modality_feats)

            if self.fusion_type == "gate":
                gate_input = torch.cat([out_self, out_cross], dim=-1)
                gate = self.final_gate(gate_input)
                out = gate * out_self + (1 - gate) * out_cross
            elif self.fusion_type == "add":
                out = out_self + out_cross
            else:
                out = out_self + out_cross
        else:
            out = out_self

        return out


# =============================================================================
# Feed Forward Network
# =============================================================================


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(dim, dim * mult, 1, 1, bias=False),
            GELU(),
            nn.Conv2d(dim * mult, dim * mult, 3, 1, 1, bias=False, groups=dim * mult),
            GELU(),
            nn.Conv2d(dim * mult, dim, 1, 1, bias=False),
        )

    def forward(self, x):
        out = self.net(x.permute(0, 3, 1, 2).contiguous())
        return out.permute(0, 2, 3, 1)


# =============================================================================
# Multimodal Illumination-Guided Attention Block
# =============================================================================


class MultiModal_IGAB(nn.Module):
    """
    Multimodal Illumination-Guided Attention Block.

    Extends IGAB with optional multimodal cross-attention.
    """

    def __init__(
        self,
        dim: int,
        dim_head: int = 64,
        heads: int = 8,
        num_blocks: int = 2,
        num_modalities: int = 0,
        fusion_type: str = "gate",
    ):
        super().__init__()
        self.blocks = nn.ModuleList([])
        self.num_modalities = num_modalities

        for _ in range(num_blocks):
            self.blocks.append(
                nn.ModuleList(
                    [
                        MultiModal_IG_MSA(
                            dim=dim,
                            dim_head=dim_head,
                            heads=heads,
                            num_modalities=num_modalities,
                            fusion_type=fusion_type,
                        ),
                        PreNorm(dim, FeedForward(dim=dim)),
                    ]
                )
            )

    def forward(
        self,
        x: torch.Tensor,
        illu_fea: torch.Tensor,
        modality_feats: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: Input features [B, C, H, W]
            illu_fea: Illumination features [B, C, H, W]
            modality_feats: Dict of modality features [B, C, H, W] (optional)
        """
        x = x.permute(0, 2, 3, 1)
        illu_fea_trans = illu_fea.permute(0, 2, 3, 1)

        # Transpose modality features
        mod_feats_trans = None
        if modality_feats:
            mod_feats_trans = {
                k: v.permute(0, 2, 3, 1) for k, v in modality_feats.items()
            }

        for attn, ff in self.blocks:
            x = attn(x, illu_fea_trans, mod_feats_trans) + x
            x = ff(x) + x

        return x.permute(0, 3, 1, 2)


# =============================================================================
# Frequency-Aware Cross-Modality Attention (FCMA)
# =============================================================================


class FCMA(nn.Module):
    """
    Frequency-aware Cross-Modality Attention.

    Fuses a single frequency band with one auxiliary modality via parallel
    self-attention (illumination-guided) and cross-attention branches,
    gated adaptively. Designed to be instantiated twice inside FAMCAB —
    once for low-frequency (LL → depth) and once for high-frequency (Yh → edge)
    with independent parameters.

    Follows the same L2-normalize + learnable-rescale convention as
    MultiModal_IG_MSA and MultiModalCrossAttention.

    Args:
        dim:           feature dimension of freq_band (and output)
        dim_head:      dimension per attention head
        heads:         number of attention heads
        modality_dim:  feature dimension of modality_fea.
                       If None (default), assumed equal to dim.
                       If different, learned Linear projections align it to dim.
    """

    def __init__(
        self,
        dim: int,
        dim_head: int = 64,
        heads: int = 8,
        modality_dim: Optional[int] = None,
    ):
        super().__init__()
        self.num_heads = heads
        self.dim_head = dim_head
        self.dim = dim
        inner_dim = dim_head * heads

        # ── Modality channel alignment ──
        # Projects modality_fea from (possibly different) C_mod to dim,
        # so to_k_cross / to_v_cross always receive dim-sized input.
        md = modality_dim if modality_dim is not None else dim
        if md != dim:
            self.modality_proj_k = nn.Linear(md, dim, bias=False)
            self.modality_proj_v = nn.Linear(md, dim, bias=False)
        else:
            self.modality_proj_k = nn.Identity()
            self.modality_proj_v = nn.Identity()

        # ── Self-Attention branch (Q/K/V all from freq_band, V modulated by illu) ──
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)
        self.rescale = nn.Parameter(torch.ones(heads, 1, 1))
        self.proj_self = nn.Linear(inner_dim, dim, bias=True)

        # ── Cross-Attention branch ──
        # Q from freq_band (dim),  K/V from modality (dim after proj alignment)
        self.to_q_cross = nn.Linear(dim, inner_dim, bias=False)
        self.to_k_cross = nn.Linear(dim, inner_dim, bias=False)
        self.to_v_cross = nn.Linear(dim, inner_dim, bias=False)
        self.rescale_cross = nn.Parameter(torch.ones(heads, 1, 1))
        self.proj_cross = nn.Linear(inner_dim, dim, bias=True)

        # ── Gate fusion between self and cross ──
        self.norm_self = nn.LayerNorm(dim)
        self.norm_cross = nn.LayerNorm(dim)
        self.fusion_gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid(),
        )

        # Gate-value tracking (for monitoring; not used in forward computation)
        self._gate_mean = 0.0
        self._gate_count = 0

    def get_and_reset_gate(self) -> float:
        """Return average gate value since last call, then reset."""
        if self._gate_count == 0:
            return 0.0
        v = self._gate_mean / self._gate_count
        self._gate_mean = 0.0
        self._gate_count = 0
        return v

    def forward(
        self,
        freq_band: torch.Tensor,
        modality_fea: torch.Tensor,
        illu_fea: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            freq_band:   [B, N, C_freq]  flattened frequency-band tokens
            modality_fea: [B, N, C_mod]  single modality (depth for LL, edge for HF)
            illu_fea:    [B, N, C_freq]  illumination features (must match freq_band)

        Returns:
            output: [B, N, C_freq]
        """
        b, n, c = freq_band.shape

        # ================================================================
        # 1. Self-Attention (Illumination-Guided) — mirrors IG-MSA
        # ================================================================
        q = self.to_q(freq_band)          # [B, N, heads*dim_head]
        k = self.to_k(freq_band)
        v = self.to_v(freq_band)
        illu_attn = illu_fea              # [B, N, C]

        q, k, v, illu_attn = map(
            lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.num_heads),
            (q, k, v, illu_attn),
        )                                 # each → [B, heads, N, dim_head]

        v = v * illu_attn                 # ★ Illumination modulation: V' = V ⊙ I

        # transpose to [B, heads, dim_head, N]
        q = q.transpose(-2, -1)
        k = k.transpose(-2, -1)
        v = v.transpose(-2, -1)

        q = F.normalize(q, dim=-1, p=2)   # L2 along N
        k = F.normalize(k, dim=-1, p=2)
        # V is NOT normalized (same as original IG-MSA)

        attn = (k @ q.transpose(-2, -1)) * self.rescale   # K^T @ Q
        attn = attn.softmax(dim=-1)
        x_self = attn @ v                                 # [B, heads, dim_head, N]

        x_self = x_self.permute(0, 3, 1, 2).reshape(b, n, self.num_heads * self.dim_head)
        out_self = self.proj_self(x_self)   # [B, N, C]

        # ================================================================
        # 2. Cross-Attention (single modality, with channel alignment)
        # ================================================================
        # Project modality features to dim if their channel count differs
        mod_k = self.modality_proj_k(modality_fea)   # [B, N, C_mod] → [B, N, dim]
        mod_v = self.modality_proj_v(modality_fea)

        q_cross = self.to_q_cross(freq_band)         # Q from freq_band
        k_cross = self.to_k_cross(mod_k)             # K from modality (aligned to dim)
        v_cross = self.to_v_cross(mod_v)             # V from modality (NOT modulated)

        q_cross, k_cross, v_cross = map(
            lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.num_heads),
            (q_cross, k_cross, v_cross),
        )

        q_cross = q_cross.transpose(-2, -1)
        k_cross = k_cross.transpose(-2, -1)
        v_cross = v_cross.transpose(-2, -1)

        q_cross = F.normalize(q_cross, dim=-1, p=2)
        k_cross = F.normalize(k_cross, dim=-1, p=2)

        attn_cross = (k_cross @ q_cross.transpose(-2, -1)) * self.rescale_cross
        attn_cross = attn_cross.softmax(dim=-1)
        x_cross = attn_cross @ v_cross

        x_cross = x_cross.permute(0, 3, 1, 2).reshape(b, n, self.num_heads * self.dim_head)
        out_cross = self.proj_cross(x_cross)   # [B, N, C]

        # ================================================================
        # 3. Gate Fusion (with LayerNorm stabilization)
        # ================================================================
        out_self_norm = self.norm_self(out_self)
        out_cross_norm = self.norm_cross(out_cross)
        gate_input = torch.cat([out_self_norm, out_cross_norm], dim=-1)   # [B, N, 2C]
        gate = self.fusion_gate(gate_input)                                # [B, N, C] ∈ (0,1)
        # Track gate statistics for monitoring
        self._gate_mean += gate.detach().mean().item()
        self._gate_count += 1
        # Use ORIGINAL (un-normalized) features for the weighted sum
        output = gate * out_self + (1 - gate) * out_cross                  # [B, N, C]

        return output


# =============================================================================
# Frequency-Aware Multi-modal Cross-Attention Block (FAMCAB)
# =============================================================================


class FAMCAB(nn.Module):
    """
    Frequency-Aware Multi-modal Cross-Attention Block.

    Replaces the standard MultiModal_IGAB.  For each of num_blocks iterations:

      1. DWTForward(J=1, wave='haar')  →  LL (low-freq) + Yh (LH/HL/HH)
      2. LL branch:  fcma_low (LL,  depth_fea, illu_fea)  →  LL_out
      3. HF branch:  fcma_high(Yh_cat, edge_fea, illu_fea) → HF_out
      4. DWTInverse(wave='haar') → reconstructed [B, C, H, W]
         ⚠ Pure mathematical inverse — no learnable parameters
      5. Residual + PreNorm + FeedForward

    Matches original IGAB depth: num_blocks × (attention + FFN), where
    "attention" = DWT → FCMA×2 → IDWT.  FCMA parameters are REUSED across
    iterations (same fcma_low / fcma_high called num_blocks times).
    DWTForward / DWTInverse are created once at __init__ and re-used.
    """

    def __init__(
        self,
        dim: int,
        dim_head: int = 64,
        heads: int = 8,
        num_blocks: int = 2,
        modality_dim_low: Optional[int] = None,
        modality_dim_high: Optional[int] = None,
    ):
        super().__init__()
        self.dim = dim
        self.num_blocks = num_blocks

        # Two independent FCMA instances — parameters NOT shared.
        # Channel-alignment projections are created inside FCMA only if
        # modality_dim ≠ dim (Identity otherwise).
        self.fcma_low = FCMA(
            dim=dim, dim_head=dim_head, heads=heads,
            modality_dim=modality_dim_low,
        )
        self.fcma_high = FCMA(
            dim=dim, dim_head=dim_head, heads=heads,
            modality_dim=modality_dim_high,
        )

        # num_blocks FFN blocks — one per loop iteration (matching IGAB)
        self.ffn_blocks = nn.ModuleList(
            [PreNorm(dim, FeedForward(dim=dim)) for _ in range(num_blocks)]
        )

        # DWT instances created ONCE, reused across forward calls & loop iterations
        from pytorch_wavelets import DWTForward, DWTInverse
        self.xfm = DWTForward(J=1, wave='haar', mode='zero')
        self.ifm = DWTInverse(wave='haar', mode='zero')
        self._dwt_device = None

    def forward(
        self,
        x: torch.Tensor,
        illu_fea: torch.Tensor,
        depth_fea: torch.Tensor,
        edge_fea: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x:          [B, C, H, W]  input features
            illu_fea:   [B, C, H, W]  illumination features
            depth_fea:  [B, C_d, H_d, W_d]  depth modality (LL branch)
            edge_fea:   [B, C_e, H_e, W_e]  edge  modality (HF branch)

        Returns:
            out: [B, C, H, W]
        """
        b, c, h, w = x.shape
        h2, w2 = h // 2, w // 2
        device = x.device

        # Lazy device placement of DWT filters (once per distinct device)
        if self._dwt_device != device:
            self.xfm = self.xfm.to(device)
            self.ifm = self.ifm.to(device)
            self._dwt_device = device

        # ── Align & flatten modality features once (constant across loop) ──
        def align(f):
            if f is None:
                return None
            if f.shape[-2:] != (h2, w2):
                return F.interpolate(f, size=(h2, w2), mode='bilinear',
                                     align_corners=False)
            return f

        dA = align(depth_fea) if depth_fea is not None else None
        eA = align(edge_fea) if edge_fea is not None else None
        iA = align(illu_fea)

        nll = h2 * w2

        # Pre-flatten modality features (do NOT change across iterations)
        if dA is not None:
            depth_flat = dA.permute(0, 2, 3, 1).reshape(b, nll, dA.shape[1])
        else:
            depth_flat = None

        if eA is not None:
            ef_base = eA.permute(0, 2, 3, 1).reshape(b, nll, eA.shape[1])
            edge_flat = torch.cat([ef_base] * 3, dim=1)      # ×3 for LH/HL/HH
        else:
            edge_flat = None

        ci = iA.shape[1]
        illu_flat_1 = iA.permute(0, 2, 3, 1).reshape(b, nll, ci)
        illu_flat_3 = torch.cat([illu_flat_1] * 3, dim=1)   # ×3 for HF branch

        # Initial state in attention-space [B, H, W, C]
        out = x.permute(0, 2, 3, 1)

        def flat_band(t):
            """Flatten one sub-band of x's DWT output."""
            return t.permute(0, 2, 3, 1).reshape(b, nll, c)

        # ── Loop: DWT→FCMA×2→IDWT→residual→FFN  (num_blocks times) ──
        for block_idx in range(self.num_blocks):
            # --- DWT on current features ---
            cur_x = out.permute(0, 3, 1, 2)     # [B,H,W,C] → [B,C,H,W]
            Yl, Yh = self.xfm(cur_x)
            yt = Yh[0]                           # [B, C, 3, H2, W2]
            LH, HL, HH = yt[:, :, 0, :, :], yt[:, :, 1, :, :], yt[:, :, 2, :, :]

            # --- LL branch ---
            if dA is not None:
                ll_flat = Yl.permute(0, 2, 3, 1).reshape(b, nll, c)
                lo = self.fcma_low(ll_flat, depth_flat, illu_flat_1)
                Yl_out = lo.reshape(b, h2, w2, c).permute(0, 3, 1, 2)
            else:
                Yl_out = Yl

            # --- HF branch ---
            if eA is not None:
                yhf = torch.cat([flat_band(LH), flat_band(HL), flat_band(HH)], dim=1)
                yo = self.fcma_high(yhf, edge_flat, illu_flat_3)
                lo2, ho2, hoo2 = torch.split(yo, nll, dim=1)
                LH_out = lo2.reshape(b, h2, w2, c).permute(0, 3, 1, 2)
                HL_out = ho2.reshape(b, h2, w2, c).permute(0, 3, 1, 2)
                HH_out = hoo2.reshape(b, h2, w2, c).permute(0, 3, 1, 2)
            else:
                LH_out, HL_out, HH_out = LH, HL, HH

            # --- IDWT (PURE MATH — no gate, no sigmoid, no learnable params) ---
            yh_out_t = torch.stack([LH_out, HL_out, HH_out], dim=2)   # [B,C,3,H2,W2]
            x_recon = self.ifm((Yl_out, [yh_out_t]))                  # [B,C,H,W]
            xr_hwc = x_recon.permute(0, 2, 3, 1)                      # [B,H,W,C]

            # --- Residual ---
            out = out + xr_hwc

            # --- FFN (one per iteration, matching IGAB) ---
            out = self.ffn_blocks[block_idx](out) + out

        return out.permute(0, 3, 1, 2)                                 # [B,C,H,W]


# =============================================================================
# Illumination Estimator
# =============================================================================


class Illumination_Estimator(nn.Module):
    def __init__(self, n_fea_middle, n_fea_in=4, n_fea_out=3):
        super().__init__()
        self.conv1 = nn.Conv2d(n_fea_in, n_fea_middle, kernel_size=1, bias=True)
        self.depth_conv = nn.Conv2d(
            n_fea_middle,
            n_fea_middle,
            kernel_size=5,
            padding=2,
            bias=True,
            groups=n_fea_in,
        )
        self.conv2 = nn.Conv2d(n_fea_middle, n_fea_out, kernel_size=1, bias=True)

    def forward(self, img):
        mean_c = img.mean(dim=1).unsqueeze(1)
        input = torch.cat([img, mean_c], dim=1)
        x_1 = self.conv1(input)
        illu_fea = self.depth_conv(x_1)
        illu_map = self.conv2(illu_fea)
        return illu_fea, illu_map


# =============================================================================
# Multimodal Denoiser
# =============================================================================


class MultiModal_Denoiser(nn.Module):
    """
    Multimodal Denoiser with U-Net structure.

    Extends the original Denoiser with multimodal cross-attention at each level.
    """

    def __init__(
        self,
        in_dim: int = 3,
        out_dim: int = 3,
        dim: int = 31,
        level: int = 2,
        num_blocks: List[int] = [2, 4, 4],
        num_modalities: int = 0,
        fusion_type: str = "gate",
    ):
        super().__init__()
        self.dim = dim
        self.level = level
        self.num_modalities = num_modalities

        # Input projection
        self.embedding = nn.Conv2d(in_dim, self.dim, 3, 1, 1, bias=False)

        # Encoder
        self.encoder_layers = nn.ModuleList([])
        dim_level = dim
        for i in range(level):
            self.encoder_layers.append(
                nn.ModuleList(
                    [
                        MultiModal_IGAB(
                            dim=dim_level,
                            num_blocks=num_blocks[i],
                            dim_head=dim,
                            heads=dim_level // dim,
                            num_modalities=num_modalities,
                            fusion_type=fusion_type,
                        ),
                        nn.Conv2d(dim_level, dim_level * 2, 4, 2, 1, bias=False),
                        nn.Conv2d(dim_level, dim_level * 2, 4, 2, 1, bias=False),
                    ]
                )
            )
            dim_level *= 2

        # Bottleneck
        self.bottleneck = MultiModal_IGAB(
            dim=dim_level,
            dim_head=dim,
            heads=dim_level // dim,
            num_blocks=num_blocks[-1],
            num_modalities=num_modalities,
            fusion_type=fusion_type,
        )

        # Decoder
        self.decoder_layers = nn.ModuleList([])
        for i in range(level):
            self.decoder_layers.append(
                nn.ModuleList(
                    [
                        nn.ConvTranspose2d(
                            dim_level,
                            dim_level // 2,
                            stride=2,
                            kernel_size=2,
                            padding=0,
                            output_padding=0,
                        ),
                        nn.Conv2d(dim_level, dim_level // 2, 1, 1, bias=False),
                        MultiModal_IGAB(
                            dim=dim_level // 2,
                            num_blocks=num_blocks[level - 1 - i],
                            dim_head=dim,
                            heads=(dim_level // 2) // dim,
                            num_modalities=num_modalities,
                            fusion_type=fusion_type,
                        ),
                    ]
                )
            )
            dim_level //= 2

        # Output projection
        self.mapping = nn.Conv2d(self.dim, out_dim, 3, 1, 1, bias=False)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(
        self,
        x: torch.Tensor,
        illu_fea: torch.Tensor,
        all_modality_features: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: Input features [B, C, H, W]
            illu_fea: Illumination features [B, C, H, W]
            all_modality_features: Dict[modality_name, Dict[scale_name, tensor]]
        """

        # Helper to get features at scale
        def get_features_at_scale(scale: str) -> Optional[Dict[str, torch.Tensor]]:
            if not all_modality_features:
                return None
            return {
                mod_name: features[scale]
                for mod_name, features in all_modality_features.items()
                if scale in features
            }

        # Embedding
        fea = self.embedding(x)

        # Encoder
        fea_encoder = []
        illu_fea_list = []
        scale_names = ["level1", "level2"]

        for i, (IGAB_block, FeaDownSample, IlluFeaDownsample) in enumerate(
            self.encoder_layers
        ):
            scale = scale_names[i] if i < len(scale_names) else "level2"
            mod_feats = get_features_at_scale(scale)

            fea = IGAB_block(fea, illu_fea, mod_feats)
            illu_fea_list.append(illu_fea)
            fea_encoder.append(fea)
            fea = FeaDownSample(fea)
            illu_fea = IlluFeaDownsample(illu_fea)

        # Bottleneck
        mod_feats = get_features_at_scale("bottleneck")
        fea = self.bottleneck(fea, illu_fea, mod_feats)

        # Decoder
        for i, (FeaUpSample, Fusion, IGAB_block) in enumerate(self.decoder_layers):
            fea = FeaUpSample(fea)
            fea = Fusion(torch.cat([fea, fea_encoder[self.level - 1 - i]], dim=1))
            illu_fea = illu_fea_list[self.level - 1 - i]

            scale = (
                scale_names[self.level - 1 - i]
                if (self.level - 1 - i) < len(scale_names)
                else "level1"
            )
            mod_feats = get_features_at_scale(scale)

            fea = IGAB_block(fea, illu_fea, mod_feats)

        # Output
        out = self.mapping(fea) + x
        return out


# =============================================================================
# FAMCAB-based Denoiser (Frequency-Aware U-Net)
# =============================================================================


class FAMCAB_Denoiser(nn.Module):
    """
    Frequency-Aware Multimodal Denoiser with U-Net structure.

    Replaces every MultiModal_IGAB in the original U-Net with FAMCAB
    (Frequency-Aware Multi-modal Cross-Attention Block).

    At each encoder/bottleneck/decoder level, FAMCAB decomposes features
    via Haar DWT, routes low-frequency tokens to a depth-guided FCMA and
    high-frequency tokens to an edge-guided FCMA, then reconstructs via IDWT.
    """

    def __init__(
        self,
        in_dim: int = 3,
        out_dim: int = 3,
        dim: int = 31,
        level: int = 2,
        num_blocks: List[int] = [2, 4, 4],
    ):
        super().__init__()
        self.dim = dim
        self.level = level

        # Input projection
        self.embedding = nn.Conv2d(in_dim, self.dim, 3, 1, 1, bias=False)

        # ── Encoder ──
        self.encoder_layers = nn.ModuleList([])
        dim_level = dim
        for i in range(level):
            self.encoder_layers.append(
                nn.ModuleList(
                    [
                        FAMCAB(
                            dim=dim_level,
                            num_blocks=num_blocks[i],
                            dim_head=dim,
                            heads=max(1, dim_level // dim),
                        ),
                        nn.Conv2d(dim_level, dim_level * 2, 4, 2, 1, bias=False),
                        nn.Conv2d(dim_level, dim_level * 2, 4, 2, 1, bias=False),
                    ]
                )
            )
            dim_level *= 2

        # ── Bottleneck ──
        self.bottleneck = FAMCAB(
            dim=dim_level,
            dim_head=dim,
            heads=max(1, dim_level // dim),
            num_blocks=num_blocks[-1],
        )

        # ── Decoder ──
        self.decoder_layers = nn.ModuleList([])
        for i in range(level):
            self.decoder_layers.append(
                nn.ModuleList(
                    [
                        nn.ConvTranspose2d(
                            dim_level,
                            dim_level // 2,
                            stride=2,
                            kernel_size=2,
                            padding=0,
                            output_padding=0,
                        ),
                        nn.Conv2d(dim_level, dim_level // 2, 1, 1, bias=False),
                        FAMCAB(
                            dim=dim_level // 2,
                            num_blocks=num_blocks[level - 1 - i],
                            dim_head=dim,
                            heads=max(1, (dim_level // 2) // dim),
                        ),
                    ]
                )
            )
            dim_level //= 2

        # Output projection
        self.mapping = nn.Conv2d(self.dim, out_dim, 3, 1, 1, bias=False)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def _get_modality(
        self,
        all_features: Optional[Dict[str, Dict[str, torch.Tensor]]],
        scale: str,
        key: str,
    ) -> Optional[torch.Tensor]:
        """
        Extract a specific modality at a given scale.

        Key mapping:
          "depth" → uses "depth" modality
          "edge"  → tries "dinov3", "luminance", then falls back to "depth"
        """
        if not all_features:
            return None
        primary = {
            "depth": ["depth"],
            "edge": ["pidinet", "dinov3", "luminance", "depth"],
        }
        for mod_name in primary.get(key, [key]):
            if mod_name in all_features and scale in all_features[mod_name]:
                return all_features[mod_name][scale]
        return None

    def forward(
        self,
        x: torch.Tensor,
        illu_fea: torch.Tensor,
        all_modality_features: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: Input features [B, in_dim, H, W]
            illu_fea: Illumination features [B, dim, H, W]
            all_modality_features: Dict[modality_name, Dict[scale, tensor]]
        """
        # Embedding
        fea = self.embedding(x)

        # ── Encoder ──
        fea_encoder = []
        illu_fea_list = []
        scale_names = ["level1", "level2"]

        for i, (fam_block, FeaDown, IlluDown) in enumerate(self.encoder_layers):
            scale = scale_names[i] if i < len(scale_names) else "level2"

            depth_fea = self._get_modality(all_modality_features, scale, "depth")
            edge_fea = self._get_modality(all_modality_features, scale, "edge")
            if edge_fea is None:
                edge_fea = depth_fea  # fallback

            fea = fam_block(fea, illu_fea, depth_fea, edge_fea)
            illu_fea_list.append(illu_fea)
            fea_encoder.append(fea)
            fea = FeaDown(fea)
            illu_fea = IlluDown(illu_fea)

        # ── Bottleneck ──
        depth_fea = self._get_modality(all_modality_features, "bottleneck", "depth")
        edge_fea = self._get_modality(all_modality_features, "bottleneck", "edge")
        if edge_fea is None:
            edge_fea = depth_fea
        fea = self.bottleneck(fea, illu_fea, depth_fea, edge_fea)

        # ── Decoder ──
        for i, (FeaUp, Fusion, fam_block) in enumerate(self.decoder_layers):
            fea = FeaUp(fea)
            fea = Fusion(torch.cat([fea, fea_encoder[self.level - 1 - i]], dim=1))
            illu_fea = illu_fea_list[self.level - 1 - i]

            scale = (
                scale_names[self.level - 1 - i]
                if (self.level - 1 - i) < len(scale_names)
                else "level1"
            )
            depth_fea = self._get_modality(all_modality_features, scale, "depth")
            edge_fea = self._get_modality(all_modality_features, scale, "edge")
            if edge_fea is None:
                edge_fea = depth_fea

            fea = fam_block(fea, illu_fea, depth_fea, edge_fea)

        # Output
        out = self.mapping(fea) + x
        return out


# =============================================================================
# Single Stage
# =============================================================================


class MultiModalRetinexFormer_SingleStage(nn.Module):
    """Single stage of MultiModal RetinexFormer."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        n_feat: int = 31,
        level: int = 2,
        num_blocks: List[int] = [1, 1, 1],
        num_modalities: int = 0,
        fusion_type: str = "gate",
    ):
        super().__init__()
        self.num_modalities = num_modalities

        self.estimator = Illumination_Estimator(n_feat)
        self.denoiser = MultiModal_Denoiser(
            in_dim=in_channels,
            out_dim=out_channels,
            dim=n_feat,
            level=level,
            num_blocks=num_blocks,
            num_modalities=num_modalities,
            fusion_type=fusion_type,
        )

    def forward(
        self,
        img: torch.Tensor,
        all_modality_features: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
    ) -> torch.Tensor:
        illu_fea, illu_map = self.estimator(img)
        input_img = img * illu_map + img
        output_img = self.denoiser(input_img, illu_fea, all_modality_features)
        return output_img


# =============================================================================
# Main Model: MultiModal RetinexFormer
# =============================================================================


class MultiModalRetinexFormer(nn.Module):
    """
    MultiModal RetinexFormer for Low-Light Image Enhancement.

    This model extends RetinexFormer with a modular, pluggable system for
    adding multiple modalities (depth, segmentation, saliency, etc.).

    Args:
        in_channels: Input image channels (default: 3)
        out_channels: Output image channels (default: 3)
        n_feat: Base feature dimension (default: 40)
        stage: Number of refinement stages (default: 3)
        num_blocks: Number of attention blocks per level (default: [1, 2, 2])
        modalities: Dict of modality configurations (optional)
        fusion_type: Global fusion type (default: 'gate')

    Example config in yml:
        network_g:
          type: MultiModalRetinexFormer
          modalities:
            depth:
              enabled: true
              encoder: vits
              checkpoint: path/to/checkpoint.pth
            # Add more modalities here
          fusion_type: gate
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        n_feat: int = 40,
        stage: int = 3,
        num_blocks: List[int] = [1, 2, 2],
        modalities: Optional[Dict[str, Dict[str, Any]]] = None,
        fusion_type: str = "gate",
    ):
        super().__init__()
        self.stage = stage
        self.n_feat = n_feat
        self.fusion_type = fusion_type

        # Initialize modality manager
        self.modality_manager = ModalityManager(
            modalities_config=modalities,
            target_dim=n_feat,
        )

        num_modalities = self.modality_manager.num_modalities
        print(f"[MultiModalRetinexFormer] Initialized with {num_modalities} modalities")

        # Build multi-stage pipeline
        self.stages = nn.ModuleList(
            [
                MultiModalRetinexFormer_SingleStage(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    n_feat=n_feat,
                    level=2,
                    num_blocks=num_blocks,
                    num_modalities=num_modalities,
                    fusion_type=fusion_type,
                )
                for _ in range(stage)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input low-light image [B, 3, H, W]

        Returns:
            Enhanced image [B, 3, H, W]
        """
        # Extract modality features once (shared across stages)
        all_modality_features = None
        if self.modality_manager.has_modalities:
            all_modality_features = self.modality_manager(x)

        # Progressive refinement
        out = x
        for stage in self.stages:
            out = stage(out, all_modality_features)

        return out

    def get_modality_visualizations(
        self,
        x: torch.Tensor,
    ) -> Dict[str, Optional[torch.Tensor]]:
        """Get visualizations from all modalities."""
        visualizations = {}
        for mod_name in self.modality_manager.modality_names:
            extractor = self.modality_manager.extractors[mod_name]
            visualizations[mod_name] = extractor.get_visualization(x)
        return visualizations


# =============================================================================
# Frequency-Aware Multi-modal RetinexFormer (FAMCAB-based)
# =============================================================================


class FAMCABRetinexFormer_SingleStage(nn.Module):
    """Single stage of FAMCAB RetinexFormer — uses FAMCAB_Denoiser."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        n_feat: int = 40,
        level: int = 2,
        num_blocks: List[int] = [1, 1, 1],
    ):
        super().__init__()
        self.estimator = Illumination_Estimator(n_feat)
        self.denoiser = FAMCAB_Denoiser(
            in_dim=in_channels,
            out_dim=out_channels,
            dim=n_feat,
            level=level,
            num_blocks=num_blocks,
        )

    def forward(
        self,
        img: torch.Tensor,
        all_modality_features: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
    ) -> torch.Tensor:
        illu_fea, illu_map = self.estimator(img)
        input_img = img * illu_map + img
        output_img = self.denoiser(input_img, illu_fea, all_modality_features)
        return output_img


class FAMCABRetinexFormer(nn.Module):
    """
    Frequency-Aware Multi-modal RetinexFormer.

    Replaces MultiModal_IGAB with FAMCAB (wavelet-based frequency-aware
    cross-attention blocks) at every U-Net level.  Otherwise identical to
    MultiModalRetinexFormer: same multi-stage design, same ModalityManager,
    same config format.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        n_feat: int = 40,
        stage: int = 3,
        num_blocks: List[int] = [1, 2, 2],
        modalities: Optional[Dict[str, Dict[str, Any]]] = None,
        fusion_type: str = "gate",  # kept for config compat, unused by FAMCAB
    ):
        super().__init__()
        self.stage = stage
        self.n_feat = n_feat

        # Initialize modality manager (same as MultiModalRetinexFormer)
        self.modality_manager = ModalityManager(
            modalities_config=modalities,
            target_dim=n_feat,
        )

        print(
            f"[FAMCABRetinexFormer] Initialized with "
            f"{self.modality_manager.num_modalities} modalities"
        )

        # Build multi-stage pipeline
        self.stages = nn.ModuleList(
            [
                FAMCABRetinexFormer_SingleStage(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    n_feat=n_feat,
                    level=2,
                    num_blocks=num_blocks,
                )
                for _ in range(stage)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        all_modality_features = None
        if self.modality_manager.has_modalities:
            all_modality_features = self.modality_manager(x)

        out = x
        for stage in self.stages:
            out = stage(out, all_modality_features)

        # ── Gate monitoring (non-blocking, every N training steps) ──
        if self.training:
            if not hasattr(self, '_gate_step'):
                self._gate_step = 0
            self._gate_step += 1
            if self._gate_step % 100 == 0:
                # Collect gate means from the last stage's denoiser
                denoiser = self.stages[-1].denoiser
                gates = {}
                for i, (fam, _, _) in enumerate(denoiser.encoder_layers):
                    gates[f'enc{i}_low'] = fam.fcma_low.get_and_reset_gate()
                    gates[f'enc{i}_high'] = fam.fcma_high.get_and_reset_gate()
                gates['bn_low'] = denoiser.bottleneck.fcma_low.get_and_reset_gate()
                gates['bn_high'] = denoiser.bottleneck.fcma_high.get_and_reset_gate()
                for i, (_, _, fam) in enumerate(denoiser.decoder_layers):
                    gates[f'dec{i}_low'] = fam.fcma_low.get_and_reset_gate()
                    gates[f'dec{i}_high'] = fam.fcma_high.get_and_reset_gate()
                gl = [v for k,v in gates.items() if '_low' in k]
                gh = [v for k,v in gates.items() if '_high' in k]
                print(f"[Gate step {self._gate_step}] "
                      f"low={sum(gl)/len(gl):.4f} high={sum(gh)/len(gh):.4f} "
                      f"| {' '.join(f'{k}={v:.3f}' for k,v in gates.items())}")

        return out

    def get_modality_visualizations(
        self, x: torch.Tensor
    ) -> Dict[str, Optional[torch.Tensor]]:
        visualizations = {}
        for mod_name in self.modality_manager.modality_names:
            extractor = self.modality_manager.extractors[mod_name]
            visualizations[mod_name] = extractor.get_visualization(x)
        return visualizations


# =============================================================================
# Backward Compatible Alias
# =============================================================================


# For backward compatibility with existing configs
DepthGuidedRetinexFormer = MultiModalRetinexFormer


# =============================================================================
# Testing
# =============================================================================


if __name__ == "__main__":
    # =========================================================================
    # Unit test: FCMA + FAMCAB
    # Uses encoder-level-0 dimensions: dim=40, H=W=64
    # =========================================================================
    print("=" * 65)
    print("FCMA / FAMCAB — Unit Test")
    print("=" * 65)

    torch.manual_seed(42)
    b, c, h, w = 2, 40, 64, 64             # encoder level 0 dimensions
    dim_head, heads = c, max(1, c // 64)     # 40, 1 (matching original convention)

    # ---- Create random inputs ----
    x = torch.randn(b, c, h, w)
    illu_fea = torch.randn(b, c, h, w)
    depth_fea = torch.randn(b, c, h, w)
    edge_fea = torch.randn(b, c, h, w)

    print(f"\nInputs:")
    print(f"  x:          {list(x.shape)}")
    print(f"  illu_fea:   {list(illu_fea.shape)}")
    print(f"  depth_fea:  {list(depth_fea.shape)}")
    print(f"  edge_fea:   {list(edge_fea.shape)}")

    # =====================================================================
    # Test 1: DWT decomposition shapes
    # =====================================================================
    print(f"\n{'—' * 50}")
    print("Test 1 — DWT decomposition shapes (pytorch_wavelets)")
    print(f"{'—' * 50}")

    from pytorch_wavelets import DWTForward, DWTInverse

    xf = DWTForward(J=1, wave='haar', mode='zero')
    Yl, Yh = xf(x)

    print(f"  Yl (LL):     {list(Yl.shape)}")
    print(f"  Yh[0]  raw:  {list(Yh[0].shape)}    ← [B, C, 3, H/2, W/2]")

    yh_t = Yh[0]
    LH, HL, HH = yh_t[:, :, 0, :, :], yh_t[:, :, 1, :, :], yh_t[:, :, 2, :, :]
    print(f"  LH sliced:   {list(LH.shape)}")
    print(f"  HL sliced:   {list(HL.shape)}")
    print(f"  HH sliced:   {list(HH.shape)}")

    h2, w2 = h // 2, w // 2
    n_ll = h2 * w2
    ll_flat = Yl.permute(0, 2, 3, 1).reshape(b, n_ll, c)
    lh_f = LH.permute(0, 2, 3, 1).reshape(b, n_ll, c)
    hl_f = HL.permute(0, 2, 3, 1).reshape(b, n_ll, c)
    hh_f = HH.permute(0, 2, 3, 1).reshape(b, n_ll, c)
    yh_flat = torch.cat([lh_f, hl_f, hh_f], dim=1)

    print(f"\n  LL  flattened:           {list(ll_flat.shape)}")
    print(f"  Yh  flattened (3×N_ll):  {list(yh_flat.shape)}")

    # =====================================================================
    # Test 2: FCMA standalone (LL-size input)
    # =====================================================================
    print(f"\n{'—' * 50}")
    print("Test 2 — FCMA standalone (LL branch pattern)")
    print(f"{'—' * 50}")

    fcma_test = FCMA(dim=c, dim_head=dim_head, heads=heads)
    print(f"  FCMA params: {sum(p.nelement() for p in fcma_test.parameters()):,}")

    # depth and illu aligned to LL spatial resolution
    depth_align = F.interpolate(depth_fea, size=(h2, w2), mode='bilinear',
                                align_corners=False)
    illu_align = F.interpolate(illu_fea, size=(h2, w2), mode='bilinear',
                               align_corners=False)
    depth_flat_ll = depth_align.permute(0, 2, 3, 1).reshape(b, n_ll, c)
    illu_flat_ll = illu_align.permute(0, 2, 3, 1).reshape(b, n_ll, c)

    print(f"  freq_band   (LL):  {list(ll_flat.shape)}")
    print(f"  modality    (depth): {list(depth_flat_ll.shape)}")
    print(f"  illu_fea:          {list(illu_flat_ll.shape)}")

    out_fcma = fcma_test(ll_flat, depth_flat_ll, illu_flat_ll)
    print(f"  output:            {list(out_fcma.shape)}")
    assert out_fcma.shape == ll_flat.shape, "FCMA output shape mismatch!"
    assert not torch.isnan(out_fcma).any(), "FCMA output contains NaN!"
    assert not torch.isinf(out_fcma).any(), "FCMA output contains Inf!"
    print(f"  ✓ Shape OK, no NaN, no Inf")

    # =====================================================================
    # Test 3: FAMCAB full forward
    # =====================================================================
    print(f"\n{'—' * 50}")
    print("Test 3 — FAMCAB full forward (trace all intermediate shapes)")
    print(f"{'—' * 50}")

    famcab = FAMCAB(dim=c, dim_head=dim_head, heads=heads, num_blocks=2)
    total_params = sum(p.nelement() for p in famcab.parameters())
    low_params = sum(p.nelement() for p in famcab.fcma_low.parameters())
    high_params = sum(p.nelement() for p in famcab.fcma_high.parameters())
    ffn_params = sum(p.nelement() for p in famcab.ffn_blocks.parameters())
    print(f"  Total params: {total_params:,}")
    print(f"    fcma_low:   {low_params:,}")
    print(f"    fcma_high:  {high_params:,}")
    print(f"    ffn_blocks: {ffn_params:,}")

    # Run forward (FAMCAB handles DWT internally)
    print(f"\n  [FAMCAB forward]")
    out_famcab = famcab(x, illu_fea, depth_fea, edge_fea)

    print(f"\n  Input  x:      {list(x.shape)}")
    print(f"  Output:        {list(out_famcab.shape)}")
    assert out_famcab.shape == x.shape, (
        f"FAMCAB output shape {list(out_famcab.shape)} != input {list(x.shape)}"
    )
    assert not torch.isnan(out_famcab).any(), "FAMCAB output contains NaN!"
    assert not torch.isinf(out_famcab).any(), "FAMCAB output contains Inf!"
    print(f"  ✓ Shape matches input, no NaN, no Inf")

    # =====================================================================
    # Test 4: FCMA parameter independence
    # =====================================================================
    print(f"\n{'—' * 50}")
    print("Test 4 — FCMA parameter independence (fcma_low ≠ fcma_high)")
    print(f"{'—' * 50}")

    gate_low_w = famcab.fcma_low.fusion_gate[0].weight
    gate_high_w = famcab.fcma_high.fusion_gate[0].weight

    print(f"  id(fcma_low.fusion_gate.weight):   {id(gate_low_w)}")
    print(f"  id(fcma_high.fusion_gate.weight):  {id(gate_high_w)}")
    print(f"  Same Python object:  {gate_low_w is gate_high_w}")

    # Verify NO parameter object is shared
    low_ids = set(id(p) for p in famcab.fcma_low.parameters())
    high_ids = set(id(p) for p in famcab.fcma_high.parameters())
    overlap = low_ids & high_ids
    print(f"  fcma_low  params:  {len(low_ids)}")
    print(f"  fcma_high params:  {len(high_ids)}")
    print(f"  Overlapping IDs:   {len(overlap)}  (0 = fully independent)")
    assert len(overlap) == 0, "FCMA instances share parameters!"

    # Also verify different values (gradient would not sync them)
    assert not torch.equal(gate_low_w, gate_high_w), (
        "FCMA gate weights are identical (should differ after init)"
    )
    print(f"  ✓ fcma_low and fcma_high are fully independent")

    # =====================================================================
    # Test 5: DWT roundtrip (verify pure-mathematical invertibility)
    # =====================================================================
    print(f"\n{'—' * 50}")
    print("Test 5 — DWT roundtrip (pytorch_wavelets)")
    print(f"{'—' * 50}")

    x_rt = torch.randn(2, 40, 64, 64)
    Yl_rt, Yh_rt = xf(x_rt)
    ifm = DWTInverse(wave='haar', mode='zero')
    x_back = ifm((Yl_rt, Yh_rt))
    mse_val = F.mse_loss(x_back, x_rt).item()
    print(f"  Input → DWT → IDWT → Output")
    print(f"  MSE: {mse_val:.2e}")
    print(f"  Perfect reconstruction: {torch.allclose(x_back, x_rt, atol=1e-5)}")
    assert mse_val < 1e-8, f"DWT roundtrip MSE too high: {mse_val}"

    # =====================================================================
    # Test 6: FAMCAB grad flow (sanity check)
    # =====================================================================
    print(f"\n{'—' * 50}")
    print("Test 6 — Gradient flow through FAMCAB")
    print(f"{'—' * 50}")

    x_grad = torch.randn(b, c, h, w, requires_grad=True)
    illu_g = torch.randn(b, c, h, w)
    depth_g = torch.randn(b, c, h, w)
    edge_g = torch.randn(b, c, h, w)

    out_g = famcab(x_grad, illu_g, depth_g, edge_g)
    loss = out_g.sum()
    loss.backward()

    assert x_grad.grad is not None, "No gradient flowing back to x!"
    assert not torch.isnan(x_grad.grad).any(), "Gradient contains NaN!"
    print(f"  grad mean:  {x_grad.grad.abs().mean().item():.6f}")
    print(f"  grad max:   {x_grad.grad.abs().max().item():.6f}")
    print(f"  ✓ Gradients flow correctly")

    print(f"\n{'=' * 65}")
    print("All 6 tests passed ✓")
    print(f"{'=' * 65}")
