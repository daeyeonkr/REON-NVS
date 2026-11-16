import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from easydict import EasyDict as edict
from einops import rearrange
from einops.layers.torch import Rearrange

from model.bimamba2 import Mamba2  # bidirectional (row / column scan) Mamba2
from model.mamba_util import MLP, RMSNorm, init_weights


# --------------------------------------------------------------------------------------
# Blocks
# --------------------------------------------------------------------------------------
class AttentionBlock(nn.Module):
    def __init__(self, d_model, d_heads, dropout=0.0, use_qk_norm=True):
        super().__init__()
        assert d_model % d_heads == 0, "d_model must be divisible by d_heads"
        self.d_model = d_model
        self.d_head = d_heads
        self.n_heads = d_model // d_heads

        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = dropout
        self.use_qk_norm = use_qk_norm
        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.d_head)
            self.k_norm = RMSNorm(self.d_head)

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        q = q.view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0.0, is_causal=False
        )
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        return self.out_proj(out)


class TransformerBlock(nn.Module):
    """T: pre-LN self-attention (QK-norm) + pre-LN MLP."""

    def __init__(self, d_model, d_heads, dropout=0.0, use_qk_norm=True):
        super().__init__()
        self.attn = AttentionBlock(d_model, d_heads, dropout=dropout, use_qk_norm=use_qk_norm)
        self.norm1 = nn.LayerNorm(d_model, bias=False)
        self.mlp = MLP(dim=d_model, mlp_ratio=4, bias=False, dropout=0.0)
        self.norm2 = nn.LayerNorm(d_model, bias=False)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class MambaBlock(nn.Module):
    """M: pre-LN bidirectional Mamba2 (Bi-SSM block)."""

    SCAN_TYPES = (
        "bidirection_row_scan",
        "bidirection_column_scan",
        "bidirection_row_scan_pose",
        "bidirection_column_scan_pose",
    )

    def __init__(self, d_model, scan_type, image_token_num, d_state=64, d_conv=4, expand=2, output_concat=False):
        super().__init__()
        assert scan_type in self.SCAN_TYPES, f"Unknown scan type: {scan_type}"
        self.pre_norm = nn.LayerNorm(d_model)
        self.mamba = Mamba2(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            output_concat=output_concat,
            image_token_num=image_token_num,
            **{scan_type: True},
        )

    def forward(self, x):
        return x + self.mamba(self.pre_norm(x))


# --------------------------------------------------------------------------------------
# REON
# --------------------------------------------------------------------------------------
class REON(nn.Module):
    """
    REON-NVS model.

        Pose Estimator : pose_block_order             (default [M, M, T] x 4)
        Pose Mapper    : MLP                          (physical target pose -> latent target pose)
        History Fusion : history_fusion_block_order   (default [M] x 16)
        View Refinement: refinement_block_order       (default [M, M, T] x 4)

    Input frames along the view axis are ordered as
        [ context_1 (V) | target (V) | context_2 (V) ].
    """

    # 6D rotation of the identity matrix + zero translation
    IDENTITY_POSE_9D = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0)
    POSE_SCALE_FACTOR = 1.35

    def __init__(self, config):
        super().__init__()
        self.config = config
        cfg = config.model
        self.d_model = cfg.d
        self.patch_size = cfg.patch_size
        self.token_per_image = (cfg.image_size // cfg.patch_size) ** 2

        # ---------------- Pose estimation ----------------
        self.image_tokenizer = self._create_tokenizer(3)          # RGB
        self.posed_image_tokenizer = self._create_tokenizer(9)    # RGB + Plucker (reference frame / history fusion inputs)
        self.pose_blocks = self._create_blocks(cfg.pose_block_order, pose=True)
        self.pose_input_layernorm = nn.LayerNorm(self.d_model, bias=False)
        self.pose_head = nn.Sequential(
            nn.Linear(self.d_model, 4 * self.d_model),
            nn.GELU(),
            nn.Linear(4 * self.d_model, 9),  # 6D rotation + 3D translation
        )
        self.pose_head.apply(init_weights)

        # input: latent context_1 (9) + latent context_2 (9) + physical context_2 (9) + physical target (9)
        mapper_in, mapper_hidden = 9 * 4, 9 * 4 * 8
        mapper_layers = [nn.Linear(mapper_in, mapper_hidden), nn.GELU()]
        for _ in range(cfg.pose_mapper_n_layer - 2):
            mapper_layers += [nn.Linear(mapper_hidden, mapper_hidden), nn.GELU()]
        mapper_layers += [nn.Linear(mapper_hidden, 9)]
        self.pose_mapper = nn.Sequential(*mapper_layers)
        self.pose_mapper.apply(init_weights)

        # ---------------- History fusion ----------------
        self.target_ray_tokenizer = self._create_tokenizer(6)     # Plucker
        self.history_fusion_blocks = self._create_blocks(cfg.history_fusion_block_order)
        self.history_fusion_input_layernorm = nn.LayerNorm(self.d_model, bias=False)
        self.history_fusion_decoder = self._create_decoder()

        # ---------------- View refinement ----------------
        self.refine_context_tokenizer = self._create_tokenizer(9)  # RGB + Plucker
        self.refine_target_tokenizer = self._create_tokenizer(9)   # history-fusion output RGB + Plucker
        self.refinement_blocks = self._create_blocks(cfg.refinement_block_order)
        self.refinement_input_layernorm = nn.LayerNorm(self.d_model, bias=False)
        self.refinement_decoder = self._create_decoder()

    # ----------------------------------------------------------------------------------
    # Builders
    # ----------------------------------------------------------------------------------
    def _create_tokenizer(self, in_channels):
        tokenizer = nn.Sequential(
            Rearrange("b v c h w -> (b v) c h w"),
            nn.Conv2d(in_channels, self.d_model, kernel_size=self.patch_size, stride=self.patch_size, bias=False),
            Rearrange("bv c hp wp -> bv (hp wp) c"),
        )
        tokenizer[1].apply(init_weights)
        return tokenizer

    def _create_decoder(self):
        decoder = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, (self.patch_size ** 2) * 3, bias=False),
            nn.Sigmoid(),
        )
        decoder.apply(init_weights)
        return decoder

    def _create_blocks(self, block_order, pose=False):
        """
        "M": bidirectional Mamba2 block, scan direction alternates (row / column) with the layer index.
        "T": Transformer block.
        """
        mcfg, tcfg = self.config.model.mamba, self.config.model.transformer
        suffix = "_pose" if pose else ""
        blocks = []
        for i, block_type in enumerate(block_order):
            if block_type == "M":
                scan = "bidirection_row_scan" if i % 2 == 0 else "bidirection_column_scan"
                block = MambaBlock(
                    self.d_model,
                    scan + suffix,
                    image_token_num=self.token_per_image,
                    d_state=mcfg.d_state,
                    d_conv=mcfg.d_conv,
                    expand=mcfg.expand,
                    output_concat=mcfg.output_concat,
                )
            elif block_type == "T":
                block = TransformerBlock(self.d_model, tcfg.d_head, dropout=tcfg.get("dropout", 0.0), use_qk_norm=True)
            else:
                raise ValueError(f"Unknown block type: {block_type}")
            std = 0.02 / (2 * (i + 1)) ** 0.5
            block.apply(lambda m: init_weights(m, std))
            blocks.append(block)
        return nn.ModuleList(blocks)

    # ----------------------------------------------------------------------------------
    # Helpers
    # ----------------------------------------------------------------------------------
    def _run_blocks(self, blocks, x):
        use_ckpt = self.training and torch.is_grad_enabled()
        for block in blocks:
            if use_ckpt:
                x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return x

    @staticmethod
    def get_posed_input(images=None, ray_o=None, ray_d=None):
        """Plucker ray embedding (o x d, d), optionally concatenated with images in [-1, 1]."""
        pose_cond = torch.cat([torch.cross(ray_o, ray_d, dim=2), ray_d], dim=2)
        if images is None:
            return pose_cond
        return torch.cat([images * 2.0 - 1.0, pose_cond], dim=2)

    @staticmethod
    def get_1d_sin_pe(seq_len, dim, device):
        pe = torch.zeros(seq_len, dim, device=device)
        position = torch.arange(seq_len, dtype=torch.float32, device=device).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2, device=device).float() * (-np.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe

    @staticmethod
    def compute_rays(c2w, fxfycxcy, h=None, w=None):
        """
        Args:
            c2w: [b, v, 4, 4], fxfycxcy: [b, v, 4]
        Returns:
            ray_o, ray_d: [b, v, 3, h, w]
        """
        device = c2w.device
        b, v = c2w.size()[:2]
        c2w = c2w.reshape(b * v, 4, 4)

        fx, fy, cx, cy = fxfycxcy[:, :, 0], fxfycxcy[:, :, 1], fxfycxcy[:, :, 2], fxfycxcy[:, :, 3]
        h_orig = int(2 * cy.max().item())  # original height estimated from the principal point
        w_orig = int(2 * cx.max().item())
        if h is None or w is None:
            h, w = h_orig, w_orig
        fxfycxcy = fxfycxcy.reshape(b * v, 4)

        y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        y, x = y.to(device), x.to(device)
        x = x[None, :, :].expand(b * v, -1, -1).reshape(b * v, -1)
        y = y[None, :, :].expand(b * v, -1, -1).reshape(b * v, -1)
        x = (x + 0.5 - fxfycxcy[:, 2:3]) / fxfycxcy[:, 0:1]
        y = (y + 0.5 - fxfycxcy[:, 3:4]) / fxfycxcy[:, 1:2]
        z = torch.ones_like(x)
        ray_d = torch.stack([x, y, z], dim=2)
        ray_d = torch.bmm(ray_d, c2w[:, :3, :3].transpose(1, 2))
        ray_d = ray_d / torch.norm(ray_d, dim=2, keepdim=True)
        ray_o = c2w[:, :3, 3][:, None, :].expand_as(ray_d)

        ray_o = rearrange(ray_o, "(b v) (h w) c -> b v c h w", b=b, v=v, h=h, w=w, c=3)
        ray_d = rearrange(ray_d, "(b v) (h w) c -> b v c h w", b=b, v=v, h=h, w=w, c=3)
        return ray_o, ray_d

    @staticmethod
    def pose_9d_to_c2w(pose_9d):
        """[..., 9] (6D rotation + 3D translation) -> [..., 4, 4]"""
        shape = pose_9d.shape[:-1]
        pose_9d = pose_9d.reshape(-1, 9)
        rot_6d, trans = pose_9d[:, :6], pose_9d[:, 6:]
        a1 = F.normalize(rot_6d[:, 0:3], dim=-1)
        a2 = F.normalize(rot_6d[:, 3:6] - (a1 * rot_6d[:, 3:6]).sum(dim=-1, keepdim=True) * a1, dim=-1)
        a3 = torch.cross(a1, a2, dim=-1)
        R = torch.stack([a1, a2, a3], dim=-1)
        RT = torch.cat([R, trans.unsqueeze(-1)], dim=-1)
        bottom = torch.tensor([0, 0, 0, 1], device=RT.device, dtype=RT.dtype).view(1, 1, 4).expand(RT.shape[0], 1, 4)
        return torch.cat([RT, bottom], dim=1).reshape(*shape, 4, 4)

    def physical_pose_9d(self, ref_c2w, ctx2_c2w, target_c2w):
        """Physical poses of context_2 / target relative to context_1 (scale-normalized), as 9D vectors."""
        V = ref_c2w.shape[1]
        rel_ctx2 = ref_c2w.inverse() @ ctx2_c2w
        rel_target = ref_c2w.inverse() @ target_c2w

        all_trans = torch.cat([rel_ctx2[:, :, :3, 3], rel_target[:, :, :3, 3]], dim=1)  # [B, 2V, 3]
        scale = torch.linalg.norm(all_trans, dim=-1).max(dim=1, keepdim=True).values.clamp_min(1e-6) * self.POSE_SCALE_FACTOR
        all_trans = all_trans / scale.unsqueeze(-1)

        def to_9d(rel, trans):
            return torch.cat([rel[:, :, :3, 0], rel[:, :, :3, 1], trans], dim=-1)

        return to_9d(rel_ctx2, all_trans[:, :V]), to_9d(rel_target, all_trans[:, V:])

    # ----------------------------------------------------------------------------------
    # Modules
    # ----------------------------------------------------------------------------------
    def estimate_latent_poses(self, ctx1_images, ctx2_images, fxfycxcy):
        """Pose estimator: latent 9D poses of context_1 / context_2 frames relative to the reference frame."""
        B, V, _, H, W = ctx1_images.shape

        # reference frame = first frame of context_1 with identity pose
        identity_c2w = torch.eye(4, device=ctx1_images.device).repeat(B, 1, 1, 1)
        ref_ray_o, ref_ray_d = self.compute_rays(identity_c2w, fxfycxcy[:, 0:1], h=H, w=W)
        ref_token = self.posed_image_tokenizer(self.get_posed_input(ctx1_images[:, 0:1], ref_ray_o, ref_ray_d))
        ref_token = rearrange(ref_token, "(b v) t d -> b v t d", b=B)  # [B, 1, n, D]

        ctx1_token = rearrange(self.image_tokenizer(ctx1_images[:, 1:]), "(b v) t d -> b v t d", b=B)
        ctx2_token = rearrange(self.image_tokenizer(ctx2_images), "(b v) t d -> b v t d", b=B)

        pose_tokens = torch.cat([
            rearrange(torch.cat([ref_token.expand(-1, V - 1, -1, -1), ctx1_token], dim=2), "b v t d -> (b v) t d"),
            rearrange(torch.cat([ref_token.expand(-1, V, -1, -1), ctx2_token], dim=2), "b v t d -> (b v) t d"),
        ], dim=0)  # [B(V-1) + BV, 2n, D]

        pe = self.get_1d_sin_pe(self.token_per_image, self.d_model, pose_tokens.device)
        pose_tokens += torch.cat([pe, pe], dim=0).unsqueeze(0).expand(pose_tokens.shape[0], -1, -1)

        pose_tokens = self.pose_input_layernorm(pose_tokens)
        pose_tokens = self._run_blocks(self.pose_blocks, pose_tokens)
        pose_9d = self.pose_head(pose_tokens[:, self.token_per_image:].mean(dim=1, keepdim=True))  # [N, 1, 9]

        identity = torch.tensor(self.IDENTITY_POSE_9D, device=pose_9d.device).view(1, 1, 9).expand(B, -1, -1)
        ctx1_pose = torch.cat([identity, pose_9d[:B * (V - 1)].reshape(B, -1, 9)], dim=1)       # [B, V, 9]
        ctx2_pose = rearrange(pose_9d[B * (V - 1):], "(b v) n d -> b v n d", b=B).squeeze(2)     # [B, V, 9]
        return ctx1_pose, ctx2_pose

    def history_fusion(self, ctx1_images, ctx2_images, ctx1_rays, ctx2_rays, target_rays):
        """History fusion module: [M] x N over the whole frame sequence -> intermediate target view."""
        B, V, _, H, W = ctx1_images.shape
        ctx1_token = self.posed_image_tokenizer(self.get_posed_input(ctx1_images, *ctx1_rays))
        ctx2_token = self.posed_image_tokenizer(self.get_posed_input(ctx2_images, *ctx2_rays))
        target_token = self.target_ray_tokenizer(self.get_posed_input(None, *target_rays))

        tokens = torch.cat([ctx1_token, ctx2_token, target_token], dim=1)          # [BV, 3n, D]
        tokens = rearrange(tokens, "(b v) t d -> b (v t) d", b=B)                  # [B, V*3n, D]
        tokens = self._run_blocks(self.history_fusion_blocks, self.history_fusion_input_layernorm(tokens))
        tokens = rearrange(tokens, "b (v t) d -> (b v) t d", v=V)[:, 2 * self.token_per_image:]
        return self._decode(self.history_fusion_decoder, tokens, B, H, W)

    def view_refinement(self, ctx1_images, ctx2_images, inter_images, ctx1_rays, ctx2_rays, target_rays):
        """View refinement module: per time step, hybrid [M, M, T] stack -> final target view."""
        B, V, _, H, W = ctx1_images.shape
        ctx1_token = self.refine_context_tokenizer(self.get_posed_input(ctx1_images, *ctx1_rays))
        ctx2_token = self.refine_context_tokenizer(self.get_posed_input(ctx2_images, *ctx2_rays))
        target_token = self.refine_target_tokenizer(self.get_posed_input(inter_images, *target_rays))

        tokens = torch.cat([ctx1_token, ctx2_token, target_token], dim=1)          # [BV, 3n, D]
        tokens = self._run_blocks(self.refinement_blocks, self.refinement_input_layernorm(tokens))
        return self._decode(self.refinement_decoder, tokens[:, 2 * self.token_per_image:], B, H, W)

    def _decode(self, decoder, tokens, B, H, W):
        p = self.patch_size
        images = decoder(tokens)
        return rearrange(images, "(b v) (h w) (p1 p2 c) -> b v c (h p1) (w p2)", b=B, h=H // p, w=W // p, p1=p, p2=p, c=3)

    # ----------------------------------------------------------------------------------
    # Forward
    # ----------------------------------------------------------------------------------
    def forward(self, data_batch):
        """
        Args:
            data_batch (dict), frames ordered as [context_1 (V) | target (V) | context_2 (V)]:
                - 'image':    [B, 3V, 3, H, W] in [0, 1]  (target-frame images are not used)
                - 'c2w':      [B, 3V, 4, 4] physical camera poses (only relative poses are used)
                - 'fxfycxcy': [B, 3V, 4] intrinsics (the first context_1 frame is used)
        Returns:
            edict with
                - final_render: [B, V, 3, H, W]  output of the view refinement module
                - inter_render: [B, V, 3, H, W]  output of the history fusion module
                - latent_c2w:   dict of latent camera poses (context_1 / context_2 / target), [B, V, 4, 4]
        """
        images, c2w, fxfycxcy = data_batch["image"], data_batch["c2w"], data_batch["fxfycxcy"]
        V = images.shape[1] // 3
        assert images.shape[1] == 3 * V, "number of frames must be 3 * V ([context_1 | target | context_2])"
        ctx1_images, ctx2_images = images[:, :V], images[:, 2 * V:]
        ctx1_c2w, target_c2w, ctx2_c2w = c2w[:, :V], c2w[:, V:2 * V], c2w[:, 2 * V:]

        # 1) pose estimator: latent poses of the input frames
        ctx1_pose, ctx2_pose = self.estimate_latent_poses(ctx1_images, ctx2_images, fxfycxcy)

        # 2) pose mapper: physical target pose -> latent target pose
        ctx2_phys, target_phys = self.physical_pose_9d(ctx1_c2w, ctx2_c2w, target_c2w)
        target_pose = self.pose_mapper(torch.cat([ctx1_pose, ctx2_pose, ctx2_phys, target_phys], dim=-1))

        # latent poses -> Plucker rays
        B = images.shape[0]
        latent_c2w = self.pose_9d_to_c2w(torch.cat([target_pose, ctx1_pose, ctx2_pose], dim=0))
        target_c2w_l, ctx1_c2w_l, ctx2_c2w_l = latent_c2w[:B], latent_c2w[B:2 * B], latent_c2w[2 * B:]
        K = fxfycxcy[:, 0:1].expand(-1, V, -1)
        target_rays = self.compute_rays(target_c2w_l, K)
        ctx1_rays = self.compute_rays(ctx1_c2w_l, K)
        ctx2_rays = self.compute_rays(ctx2_c2w_l, K)

        # 3) history fusion -> intermediate target view
        inter_render = self.history_fusion(ctx1_images, ctx2_images, ctx1_rays, ctx2_rays, target_rays)

        # 4) view refinement -> final target view
        final_render = self.view_refinement(ctx1_images, ctx2_images, inter_render, ctx1_rays, ctx2_rays, target_rays)

        return edict(
            final_render=final_render,
            inter_render=inter_render,
            latent_c2w=edict(context_1=ctx1_c2w_l, context_2=ctx2_c2w_l, target=target_c2w_l),
        )

    # ----------------------------------------------------------------------------------
    # Checkpoint
    # ----------------------------------------------------------------------------------
    # parameter names used during development -> names in this file
    LEGACY_KEY_MAP = [
        ("external_model.image_tokenizer.", "image_tokenizer."),
        ("external_model.posed_image_tokenizer.", "posed_image_tokenizer."),
        ("external_model.target_pose_tokenizer.", "target_ray_tokenizer."),
        ("external_model.image_token_decoder.", "history_fusion_decoder."),
        ("external_model.block_stack.", "history_fusion_blocks."),
        ("external_model.input_layernorm.", "history_fusion_input_layernorm."),
        ("external_model.pose_transformer_blocks.", "pose_blocks."),
        ("external_model.pose_transformer_input_layernorm.", "pose_input_layernorm."),
        ("external_model.pose_mlp.", "pose_head."),
        ("external_model.pose_estimator_mlp.", "pose_mapper."),
        ("context_image_tokenizer.", "refine_context_tokenizer."),
        ("target_image_tokenizer.", "refine_target_tokenizer."),
        ("image_token_decoder.", "refinement_decoder."),
        ("block_stack.", "refinement_blocks."),
        ("input_layernorm.", "refinement_input_layernorm."),
    ]

    @classmethod
    def convert_legacy_state_dict(cls, state_dict):
        if not any(k.startswith("external_model.") for k in state_dict):
            return state_dict
        converted = {}
        for k, v in state_dict.items():
            if "loss_computer." in k:
                continue
            for old, new in cls.LEGACY_KEY_MAP:
                if k.startswith(old):
                    k = new + k[len(old):]
                    break
            converted[k] = v
        return converted

    @torch.no_grad()
    def load_ckpt(self, load_path, strict=True):
        if os.path.isdir(load_path):
            ckpt_names = sorted(f for f in os.listdir(load_path) if f.endswith(".pt"))
            load_path = os.path.join(load_path, ckpt_names[-1])
        checkpoint = torch.load(load_path, map_location="cpu", weights_only=True)
        state_dict = self.convert_legacy_state_dict(checkpoint.get("model", checkpoint))
        return self.load_state_dict(state_dict, strict=strict)
