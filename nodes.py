"""ComfyUI nodes for MiniMax H3 M3-Phase temporal token merging."""
from __future__ import annotations

from .m3_phase import M3PhaseConfig, apply_m3_phase, config_from_preset

PRESET_CHOICES = [
    "seed_lock_curv",
    "max_speed_curv",
    "phase20",
    "phase20_taylor4",
    "phase8",
    "turbo4",
    "turbo4_hq",
    "off",
]
TAYLOR_OVERRIDE_CHOICES = ["auto", "off", "conservative_3", "balanced_4", "curv_v2_safe", "curv_v2_fast"]


class H3M3PhasePatch:
    """Drop-in M3-Phase accelerator node for MiniMax H3 models."""

    CATEGORY = "model/patch/minimax"
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "patch"
    DESCRIPTION = (
        "Applies Phase-Adaptive Motion-Gated Temporal Token Merging (M3-Phase) to MiniMax H3 DiT models. "
        "Protects head/tail transformer blocks and uses exact residual restore to preserve motion edges. "
        "Stacks cleanly with BlockSparseAttention (sol-attn; set min_tokens=8192 for 768p 56f). "
        "On 16GB Windows GPUs with NVFP4-HQ, launch ComfyUI with --reserve-vram 3.5."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "MiniMax H3 model to patch."}),
                "preset": (
                    PRESET_CHOICES,
                    {
                        "default": "seed_lock_curv",
                        "tooltip": (
                            "seed_lock_curv: [Recommended 20-step] Zero-coupling CurvTaylorV2 (no token merge; locks seed, compatible with vsa, text-safe kappa<=12); "
                            "max_speed_curv: [20-step Max Speed] M3-Phase20 + CurvTaylorV2 fast (124f ~108s / 2.51x); "
                            "phase20: 20-step M3-Phase only (70% -> 45% -> 0% final polish); "
                            "phase20_taylor4: 20-step M3-Phase + fixed TaylorSeer-4; "
                            "phase8: 8-step turbo LoRA (70% -> 45% -> 0% polish); "
                            "turbo4: 4-step turbo LoRA (75% -> 45%); "
                            "turbo4_hq: 4-step turbo with full-token final step (70% -> 45% -> 0%); "
                            "off: bypass / remove upstream M3-Phase patch."
                        ),
                    },
                ),
            },
            "optional": {
                "start_block": (
                    "INT",
                    {
                        "default": 6,
                        "min": 0,
                        "max": 49,
                        "step": 1,
                        "tooltip": "First transformer block where tokens are merged (blocks 0..start_block-1 stay dense).",
                    },
                ),
                "end_block": (
                    "INT",
                    {
                        "default": 40,
                        "min": 0,
                        "max": 49,
                        "step": 1,
                        "tooltip": "Last transformer block where tokens stay merged (unmerged right after; tail blocks stay dense).",
                    },
                ),
                "taylor_mode": (
                    TAYLOR_OVERRIDE_CHOICES,
                    {
                        "default": "auto",
                        "tooltip": (
                            "Optional 12+ step velocity extrapolation. "
                            "auto = follow preset; curv_v2_safe = curvature-gated adaptive (text-safe kappa<=12 + tail double-skip); "
                            "curv_v2_fast = curvature-gated max speed (kappa<=19.5 + tail double-skip); "
                            "conservative_3 / balanced_4 = fixed mid-step skips. Auto-disabled when total_steps < 12."
                        ),
                    },
                ),
                "min_cosine_sim": (
                    "FLOAT",
                    {
                        "default": -1.0,
                        "min": -1.0,
                        "max": 0.95,
                        "step": 0.05,
                        "tooltip": (
                            "Motion safety valve: never merge pairs with cosine similarity below this floor. "
                            "-1.0 = disabled (pure top-k). Note: at noisy block 6, static pairs typically sit in 0.17..0.45, "
                            "so use 0.15..0.25 if protecting extreme fast-camera motion."
                        ),
                    },
                ),
                "verbose": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Log per-step merged token counts to the ComfyUI console.",
                    },
                ),
            },
        }

    def patch(
        self,
        model,
        preset="phase20",
        start_block=6,
        end_block=40,
        taylor_mode="auto",
        min_cosine_sim=-1.0,
        verbose=False,
    ):
        overrides = dict(
            start_block=start_block,
            end_block=end_block,
            min_cosine_sim=min_cosine_sim,
            verbose=verbose,
        )
        if taylor_mode != "auto":
            overrides["taylor_mode"] = taylor_mode
        cfg = config_from_preset(preset, **overrides)
        return (apply_m3_phase(model, cfg),)


class H3M3PhaseAdvanced:
    """Fine-grained M3-Phase node exposing all merge ratios, phase cutoffs, and block bounds."""

    CATEGORY = "model/patch/minimax"
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "patch"
    DESCRIPTION = (
        "Advanced M3-Phase controls for MiniMax H3: customize early/mid/late merge ratios, "
        "normalized step phase cutoffs, protected head/tail blocks, min_video_tokens, and residual restore."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "MiniMax H3 model to patch."}),
                "enabled": ("BOOLEAN", {"default": True, "tooltip": "Toggle M3-Phase on or off."}),
                "early_ratio": (
                    "FLOAT",
                    {
                        "default": 0.70,
                        "min": 0.0,
                        "max": 0.95,
                        "step": 0.05,
                        "tooltip": "Fraction of adjacent-frame patch pairs merged during the early denoising phase.",
                    },
                ),
                "mid_ratio": (
                    "FLOAT",
                    {
                        "default": 0.45,
                        "min": 0.0,
                        "max": 0.95,
                        "step": 0.05,
                        "tooltip": "Fraction of adjacent-frame patch pairs merged during the mid denoising phase.",
                    },
                ),
                "late_ratio": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 0.95,
                        "step": 0.05,
                        "tooltip": "Fraction merged during the final polish phase (0.0 = 100% full tokens).",
                    },
                ),
                "early_end_percent": (
                    "FLOAT",
                    {
                        "default": 0.50,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Normalized step cutoff switching early_ratio -> mid_ratio (0.50 = first 50% of steps).",
                    },
                ),
                "mid_end_percent": (
                    "FLOAT",
                    {
                        "default": 0.75,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Normalized step cutoff switching mid_ratio -> late_ratio (0.75 = next 25% of steps).",
                    },
                ),
                "start_block": (
                    "INT",
                    {
                        "default": 6,
                        "min": 0,
                        "max": 49,
                        "step": 1,
                        "tooltip": "First transformer block where tokens are merged.",
                    },
                ),
                "end_block": (
                    "INT",
                    {
                        "default": 40,
                        "min": 0,
                        "max": 49,
                        "step": 1,
                        "tooltip": "Last transformer block where tokens remain merged.",
                    },
                ),
            },
            "optional": {
                "min_video_tokens": (
                    "INT",
                    {
                        "default": 2048,
                        "min": 0,
                        "max": 131072,
                        "step": 256,
                        "tooltip": "Skip token merging when the video segment has fewer tokens than this threshold.",
                    },
                ),
                "min_cosine_sim": (
                    "FLOAT",
                    {
                        "default": -1.0,
                        "min": -1.0,
                        "max": 0.95,
                        "step": 0.05,
                        "tooltip": (
                            "Motion safety valve: never merge adjacent-frame pairs below this cosine similarity floor "
                            "(-1.0 = disabled; recommended 0.15..0.25 for aggressive camera motion)."
                        ),
                    },
                ),
                "preserve_residual": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Restore exact half-difference residual 0.5*(x_b - x_a) upon unmerging (strongly recommended).",
                    },
                ),
                "taylor_mode": (
                    ["off", "conservative_3", "balanced_4", "curv_v2_safe", "curv_v2_fast"],
                    {
                        "default": "off",
                        "tooltip": "Optional 12+ step velocity extrapolation (curv_v2_safe/fast = curvature-gated adaptive; auto-off when steps < 12).",
                    },
                ),
                "taylor_damp": (
                    "FLOAT",
                    {
                        "default": 0.5,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Derivative damping factor for fixed TaylorSeer modes (0.5 recommended).",
                    },
                ),
                "curv_thresh": (
                    "FLOAT",
                    {
                        "default": -1.0,
                        "min": -1.0,
                        "max": 40.0,
                        "step": 0.5,
                        "tooltip": "CurvTaylorV2 max video velocity curvature kappa for skipping (-1.0 = mode default: 12.0 safe / 19.5 fast).",
                    },
                ),
                "curv_double_tail_thresh": (
                    "FLOAT",
                    {
                        "default": 3.5,
                        "min": 0.0,
                        "max": 15.0,
                        "step": 0.5,
                        "tooltip": "CurvTaylorV2 ultra-flat curvature threshold allowing 2 consecutive tail skips (3.5 recommended; 0 = single-skip only).",
                    },
                ),
                "verbose": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Log per-step merged token counts to the ComfyUI console.",
                    },
                ),
            },
        }

    def patch(
        self,
        model,
        enabled=True,
        early_ratio=0.70,
        mid_ratio=0.45,
        late_ratio=0.0,
        early_end_percent=0.50,
        mid_end_percent=0.75,
        start_block=6,
        end_block=40,
        min_video_tokens=2048,
        min_cosine_sim=-1.0,
        preserve_residual=True,
        taylor_mode="off",
        taylor_damp=0.5,
        curv_thresh=-1.0,
        curv_double_tail_thresh=3.5,
        verbose=False,
    ):
        cfg = M3PhaseConfig(
            preset="custom",
            start_block=start_block,
            end_block=end_block,
            early_ratio=early_ratio,
            mid_ratio=mid_ratio,
            late_ratio=late_ratio,
            early_end=early_end_percent,
            mid_end=mid_end_percent,
            min_video_tokens=min_video_tokens,
            min_cosine_sim=min_cosine_sim,
            preserve_residual=preserve_residual,
            taylor_mode=taylor_mode,
            taylor_damp=taylor_damp,
            curv_thresh=curv_thresh,
            curv_double_tail_thresh=curv_double_tail_thresh,
            enabled=enabled,
            verbose=verbose,
        )
        return (apply_m3_phase(model, cfg),)


NODE_CLASS_MAPPINGS = {
    "H3M3PhasePatch": H3M3PhasePatch,
    "H3M3PhaseAdvanced": H3M3PhaseAdvanced,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "H3M3PhasePatch": "MiniMax H3 M3-Phase Patch",
    "H3M3PhaseAdvanced": "MiniMax H3 M3-Phase Patch (Advanced)",
}
