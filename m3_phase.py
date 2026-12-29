"""M3-Phase: Phase-Adaptive Motion-Gated Temporal Token Merging for MiniMax H3.

Core algorithm:
  1. Keep head blocks [0 .. start_block - 1] and tail blocks [end_block + 1 .. N - 1]
     at 100% full token resolution so early semantic layout and final detail synthesis
     remain intact.
  2. At block `start_block`, compute cosine similarity between adjacent video latent
     frame pairs (2k, 2k+1) for every spatial patch position.
  3. Select the top-k most static adjacent-frame pairs according to the phase-adaptive
     merge ratio schedule, merge each pair to their midpoint 0.5 * (x_a + x_b), and
     cache the exact half-difference residual 0.5 * (x_b - x_a).
  4. Propagate the compressed sequence, sliced RoPE frequencies, updated adaLN segment
     ranges, and a `LayoutProxy` through blocks [start_block .. end_block] so downstream
     patches such as ComfyUI's `BlockSparseAttention` (`sol-attn`) retain exact sink
     conditioning boundaries.
  5. At block `end_block`, restore the full sequence via exact residual unmerging
     (`m_out - diff_half`, `m_out + diff_half`) and restore the original layout before
     entering the protected tail blocks.

This module is pure PyTorch at import time (no hard ComfyUI dependency) so it can be
imported and unit-tested independently of ComfyUI's runtime.
"""
from __future__ import annotations

import contextlib
import logging
import types
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

LOGGER = logging.getLogger("ComfyUI-H3-M3Phase")

M3_PHASE_KEY = "h3_m3_phase"


@dataclass(frozen=True)
class M3PhaseConfig:
    """Configuration for M3-Phase temporal token merging on MiniMax H3."""

    preset: str = "phase20"
    start_block: int = 6
    end_block: int = 40
    early_ratio: float = 0.70
    mid_ratio: float = 0.45
    late_ratio: float = 0.0
    early_end: float = 0.50
    mid_end: float = 0.75
    min_video_tokens: int = 2048
    preserve_residual: bool = True
    enabled: bool = True
    verbose: bool = False
    fallback_total_steps: int = 20

    def validated(self, num_blocks: Optional[int] = None) -> "M3PhaseConfig":
        """Return a sanitized copy clamped to valid ranges."""
        early_ratio = min(max(float(self.early_ratio), 0.0), 1.0)
        mid_ratio = min(max(float(self.mid_ratio), 0.0), 1.0)
        late_ratio = min(max(float(self.late_ratio), 0.0), 1.0)

        early_end = min(max(float(self.early_end), 0.0), 1.0)
        mid_end = min(max(float(self.mid_end), early_end), 1.0)

        start_block = max(0, int(self.start_block))
        end_block = max(0, int(self.end_block))
        enabled = bool(self.enabled)

        if num_blocks is not None and num_blocks > 0:
            max_idx = num_blocks - 1
            start_block = min(start_block, max_idx)
            end_block = min(end_block, max_idx)

        if start_block > end_block:
            LOGGER.warning(
                "H3 M3-Phase: start_block (%d) > end_block (%d); disabling token merging.",
                start_block,
                end_block,
            )
            enabled = False

        return replace(
            self,
            start_block=start_block,
            end_block=end_block,
            early_ratio=early_ratio,
            mid_ratio=mid_ratio,
            late_ratio=late_ratio,
            early_end=early_end,
            mid_end=mid_end,
            min_video_tokens=max(0, int(self.min_video_tokens)),
            fallback_total_steps=max(1, int(self.fallback_total_steps)),
            enabled=enabled,
        )

    def ratio_for_progress(self, progress: float) -> float:
        """Return the merge ratio in [0, 1] for normalized step progress in [0, 1)."""
        if not self.enabled:
            return 0.0
        p = float(progress)
        if p < self.early_end:
            return self.early_ratio
        if p < self.mid_end:
            return self.mid_ratio
        return self.late_ratio


PRESETS: Dict[str, M3PhaseConfig] = {
    # Validated 20-step no-LoRA sweet spot (RTX 5070 Ti 768p 56f: 2.35x with NVFP4-HQ+Sparse):
    #   steps 0..9   (0.00..0.50): 70% static pairs merged
    #   steps 10..14 (0.50..0.75): 45% static pairs merged
    #   steps 15..19 (0.75..1.00): 0% (100% full tokens for crisp detail polish)
    "phase20": M3PhaseConfig(
        preset="phase20",
        start_block=6,
        end_block=40,
        early_ratio=0.70,
        mid_ratio=0.45,
        late_ratio=0.0,
        early_end=0.50,
        mid_end=0.75,
        fallback_total_steps=20,
    ),
    # 8-step turbo LoRA schedule (e.g. fl2v_turbo_8step):
    #   steps 0..3: 70%, steps 4..5: 45%, steps 6..7: 0% full-token polish
    "phase8": M3PhaseConfig(
        preset="phase8",
        start_block=6,
        end_block=40,
        early_ratio=0.70,
        mid_ratio=0.45,
        late_ratio=0.0,
        early_end=0.50,
        mid_end=0.75,
        fallback_total_steps=8,
    ),
    # Validated 4-step turbo LoRA schedule (exp_m3_sweep M3-Phase 75->45):
    #   steps 0..1: 75%, steps 2..3: 45%
    "turbo4": M3PhaseConfig(
        preset="turbo4",
        start_block=6,
        end_block=40,
        early_ratio=0.75,
        mid_ratio=0.45,
        late_ratio=0.0,
        early_end=0.50,
        mid_end=1.00,
        fallback_total_steps=4,
    ),
    # Higher-fidelity 4-step turbo schedule with a full-token final polish step:
    #   steps 0..1: 70%, step 2: 45%, step 3: 0%
    "turbo4_hq": M3PhaseConfig(
        preset="turbo4_hq",
        start_block=6,
        end_block=40,
        early_ratio=0.70,
        mid_ratio=0.45,
        late_ratio=0.0,
        early_end=0.50,
        mid_end=0.75,
        fallback_total_steps=4,
    ),
    # Clean passthrough (also removes any upstream H3 M3-Phase patch when chained).
    "off": M3PhaseConfig(
        preset="off",
        enabled=False,
    ),
}


def config_from_preset(preset: str, **overrides: Any) -> M3PhaseConfig:
    """Construct an `M3PhaseConfig` from a named preset plus optional overrides."""
    key = (preset or "phase20").strip().lower()
    if key == "custom":
        base = M3PhaseConfig(preset="custom")
    elif key in PRESETS:
        base = PRESETS[key]
    else:
        raise ValueError(f"Unknown M3-Phase preset {preset!r}; expected one of {sorted(PRESETS) + ['custom']}")
    valid_overrides = {k: v for k, v in overrides.items() if v is not None}
    return replace(base, **valid_overrides).validated()


class LayoutProxy:
    """Lightweight proxy around MiniMax H3's `PackedLayout`.

    Presents updated `seq_len` and `segments` to downstream attention patches
    (such as ComfyUI's `BlockSparseAttention` sink boundary calculation) while
    forwarding all other attributes unchanged.
    """

    def __init__(self, orig_layout: Any, new_seq_len: int, new_segments: List[Tuple[int, int, str]]):
        self._orig = orig_layout
        self.seq_len = int(new_seq_len)
        self.segments = new_segments
        self.signature = orig_layout.signature

    def __getattr__(self, name: str) -> Any:
        return getattr(self._orig, name)


@dataclass
class MergeState:
    """Per-step merge indices and residual delta needed to unmerge tokens."""

    orig_seq_len: int
    merged_seq_len: int
    n_merged: int
    keep_idx: torch.Tensor
    idx_a: torch.Tensor
    idx_b: torch.Tensor
    merged_pos_a: torch.Tensor
    diff_half: Optional[torch.Tensor]
    orig_layout: Any


def _find_video_segment(layout: Any) -> Optional[Tuple[int, int]]:
    segments = getattr(layout, "segments", None)
    if not segments:
        return None
    for a, b, kind in segments:
        if kind == "video":
            return int(a), int(b)
    return None


def merge_video_tokens(
    x: torch.Tensor,
    mod_segments: List[Tuple[int, int, Any]],
    rope_freqs: Optional[torch.Tensor],
    layout: Any,
    ratio: float,
    *,
    min_video_tokens: int = 2048,
    preserve_residual: bool = True,
) -> Tuple[torch.Tensor, List[Tuple[int, int, Any]], Optional[torch.Tensor], Any, Optional[MergeState]]:
    """Merge the top-`ratio` most static adjacent-frame video token pairs.

    Returns `(x_out, mod_segments_out, rope_freqs_out, layout_out, state)`.
    When merging is skipped (`ratio <= 0`, too few tokens, invalid layout, etc.),
    returns the inputs unchanged and `state = None`.
    """
    ratio = min(max(float(ratio), 0.0), 1.0)
    if ratio <= 0.0 or layout is None or x.ndim != 2:
        return x, mod_segments, rope_freqs, layout, None

    vid_span = _find_video_segment(layout)
    if vid_span is None:
        return x, mod_segments, rope_freqs, layout, None
    va, vb = vid_span
    n_vid = vb - va
    if n_vid <= 0 or n_vid < min_video_tokens or vb > x.shape[0]:
        return x, mod_segments, rope_freqs, layout, None

    signature = getattr(layout, "signature", None)
    if signature is None or len(signature) < 2:
        return x, mod_segments, rope_freqs, layout, None
    t_lat = int(signature[1])
    if t_lat < 2 or (n_vid % t_lat) != 0:
        return x, mod_segments, rope_freqs, layout, None

    f_tok = n_vid // t_lat
    n_pairs = t_lat // 2
    if n_pairs < 1 or f_tok < 1:
        return x, mod_segments, rope_freqs, layout, None

    d_model = x.shape[1]
    vid = x[va:vb].view(t_lat, f_tok, d_model)
    v_a = vid[0 : 2 * n_pairs : 2]
    v_b = vid[1 : 2 * n_pairs : 2]

    # Compute cosine similarity in fp32 for stability on bf16/fp16 activations.
    sim = F.cosine_similarity(v_a.float(), v_b.float(), dim=-1)
    flat_sim = sim.reshape(-1)
    n_merge = min(max(int(round(flat_sim.numel() * ratio)), 0), flat_sim.numel())
    if n_merge <= 0:
        return x, mod_segments, rope_freqs, layout, None

    _, top_pair_ids = torch.topk(flat_sim, k=n_merge, largest=True, sorted=False)
    pair_k = top_pair_ids // f_tok
    patch_p = top_pair_ids % f_tok

    idx_a = va + (2 * pair_k) * f_tok + patch_p
    idx_b = va + (2 * pair_k + 1) * f_tok + patch_p

    seq_len = x.shape[0]
    keep_mask = torch.ones(seq_len, dtype=torch.bool, device=x.device)
    keep_mask[idx_b] = False

    xa = x[idx_a]
    xb = x[idx_b]
    diff_half = (0.5 * (xb - xa)) if preserve_residual else None

    x_new = x.clone()
    x_new[idx_a] = 0.5 * (xa + xb)

    keep_idx = torch.nonzero(keep_mask, as_tuple=False).squeeze(1)
    x_merged = x_new[keep_idx]

    old_to_new = torch.empty(seq_len, dtype=torch.long, device=x.device)
    old_to_new[keep_idx] = torch.arange(keep_idx.numel(), device=x.device)
    merged_pos_a = old_to_new[idx_a]

    rope_merged = rope_freqs[:, keep_idx] if rope_freqs is not None else None

    new_vb = vb - n_merge
    vid_keep_mask = keep_mask[va:vb]
    new_mod_segments: List[Tuple[int, int, Any]] = []
    for a, b, row in mod_segments:
        if a == va and b == vb:
            if torch.is_tensor(row):
                new_mod_segments.append((va, new_vb, row[vid_keep_mask]))
            else:
                new_mod_segments.append((va, new_vb, row))
        elif a >= vb:
            new_mod_segments.append((a - n_merge, b - n_merge, row))
        else:
            new_mod_segments.append((a, b, row))

    new_layout_segments: List[Tuple[int, int, str]] = []
    for a, b, kind in layout.segments:
        if kind == "video" and a == va and b == vb:
            new_layout_segments.append((va, new_vb, kind))
        elif a >= vb:
            new_layout_segments.append((a - n_merge, b - n_merge, kind))
        else:
            new_layout_segments.append((a, b, kind))

    layout_proxy = LayoutProxy(layout, x_merged.shape[0], new_layout_segments)
    state = MergeState(
        orig_seq_len=seq_len,
        merged_seq_len=x_merged.shape[0],
        n_merged=n_merge,
        keep_idx=keep_idx,
        idx_a=idx_a,
        idx_b=idx_b,
        merged_pos_a=merged_pos_a,
        diff_half=diff_half,
        orig_layout=layout,
    )
    return x_merged, new_mod_segments, rope_merged, layout_proxy, state


def unmerge_video_tokens(x_merged: torch.Tensor, state: MergeState) -> torch.Tensor:
    """Restore full packed sequence from merged activations + cached residual delta."""
    d_model = x_merged.shape[1]
    x_full = torch.empty((state.orig_seq_len, d_model), dtype=x_merged.dtype, device=x_merged.device)
    x_full[state.keep_idx] = x_merged
    m_out = x_merged[state.merged_pos_a]
    if state.diff_half is not None:
        dh = state.diff_half.to(dtype=x_merged.dtype, device=x_merged.device)
        x_full[state.idx_a] = m_out - dh
        x_full[state.idx_b] = m_out + dh
    else:
        x_full[state.idx_a] = m_out
        x_full[state.idx_b] = m_out
    return x_full


def resolve_step_progress(
    transformer_options: Optional[Dict[str, Any]],
    timestep: Optional[torch.Tensor] = None,
    fallback_step: int = 0,
    fallback_total_steps: int = 20,
) -> Tuple[float, int, int]:
    """Resolve `(progress, step_idx, total_steps)` deterministically from ComfyUI sigmas.

    Using `sample_sigmas` + `sigmas` guarantees exact phase alignment for any step
    count (4, 8, 20, custom) and remains invariant under CFG or multi-stage samplers
    that invoke the model more than once at the same sigma.
    """
    to = transformer_options or {}
    sample_sigmas = to.get("sample_sigmas")
    sigmas = to.get("sigmas")

    if torch.is_tensor(sample_sigmas) and sample_sigmas.numel() >= 2:
        flat_sched = sample_sigmas.detach().float().reshape(-1)
        # ComfyUI schedules have N+1 entries ending with sigma_end (usually 0.0).
        active = flat_sched[:-1]
        total_steps = int(active.numel())
        sigma_val: Optional[float] = None
        if torch.is_tensor(sigmas) and sigmas.numel() > 0:
            sigma_val = float(sigmas.detach().float().reshape(-1)[0].item())
        elif torch.is_tensor(timestep) and timestep.numel() > 0:
            t_raw = float(timestep.detach().float().reshape(-1)[0].item())
            # MiniMax H3 passes timestep = sigma * 1000 while sample_sigmas is in [0, 1].
            sigma_val = t_raw / 1000.0 if float(active.max().item()) <= 10.0 and t_raw > 10.0 else t_raw
        if sigma_val is not None and total_steps > 0:
            step_idx = int((active - sigma_val).abs().argmin().item())
            return step_idx / float(total_steps), step_idx, total_steps

    total = max(1, int(fallback_total_steps))
    idx = max(0, int(fallback_step))
    return min(idx / float(total), 1.0), idx, total


def _pause_malloc_graph():
    """Return ComfyUI's `pause_malloc_graph()` context manager if available."""
    try:
        import comfy.model_prefetch as mp
        return mp.pause_malloc_graph()
    except Exception:
        return contextlib.nullcontext()


class H3M3PhaseRuntime:
    """Stateful ComfyUI `DIFFUSION_MODEL` wrapper runtime for one patched model.

    All per-step token-merge tensors live strictly inside a stack-local `step_box`
    cleared in a `finally:` block, preventing GPU memory or hook leaks across steps,
    interruptions, or workflows.
    """

    def __init__(self, config: M3PhaseConfig, num_blocks: int):
        self.config = config.validated(num_blocks=num_blocks)
        self.num_blocks = int(num_blocks)
        self._fallback_step = 0
        self._logged: set = set()
        self.last_step_stats: List[Dict[str, Any]] = []

    def reset(self) -> None:
        self._fallback_step = 0
        self._logged.clear()
        self.last_step_stats.clear()

    def _log_once(self, key: Any, msg: str) -> None:
        if self.config.verbose and key not in self._logged:
            self._logged.add(key)
            LOGGER.info("H3 M3-Phase: %s", msg)

    def _make_block_patch(
        self,
        block_index: int,
        previous: Optional[Callable],
        ratio: float,
        step_box: Dict[str, Any],
        step_idx: int,
        total_steps: int,
    ) -> Callable:
        cfg = self.config

        def block_patch(args: Dict[str, Any], extra_args: Dict[str, Any]) -> Dict[str, Any]:
            if block_index == cfg.start_block:
                layout = args.get("layout") or args.get("transformer_options", {}).get("minimax_h3_layout")
                if layout is not None:
                    with _pause_malloc_graph():
                        x_m, mod_m, rope_m, layout_proxy, st = merge_video_tokens(
                            args["img"],
                            args["mod_segments"],
                            args["rope_freqs"],
                            layout,
                            ratio,
                            min_video_tokens=cfg.min_video_tokens,
                            preserve_residual=cfg.preserve_residual,
                        )
                    if st is not None:
                        step_box["state"] = st
                        step_box["mod_segments"] = mod_m
                        step_box["rope_freqs"] = rope_m
                        step_box["layout_proxy"] = layout_proxy
                        args = {
                            **args,
                            "img": x_m,
                            "mod_segments": mod_m,
                            "rope_freqs": rope_m,
                            "layout": layout_proxy,
                        }
                        args["transformer_options"]["minimax_h3_layout"] = layout_proxy
                        self.last_step_stats.append(
                            {
                                "step": step_idx,
                                "total_steps": total_steps,
                                "ratio": ratio,
                                "orig_seq_len": st.orig_seq_len,
                                "merged_seq_len": st.merged_seq_len,
                                "n_merged": st.n_merged,
                            }
                        )
                        self._log_once(
                            ("merge", step_idx, st.orig_seq_len, st.merged_seq_len),
                            f"step {step_idx + 1}/{total_steps} ratio={ratio:.2f} "
                            f"tokens {st.orig_seq_len} -> {st.merged_seq_len} "
                            f"(blocks {cfg.start_block}..{cfg.end_block})",
                        )
            elif cfg.start_block < block_index <= cfg.end_block and step_box.get("state") is not None:
                args = {
                    **args,
                    "mod_segments": step_box["mod_segments"],
                    "rope_freqs": step_box["rope_freqs"],
                    "layout": step_box["layout_proxy"],
                }
                args["transformer_options"]["minimax_h3_layout"] = step_box["layout_proxy"]

            if previous is not None:
                out = previous(args, extra_args)
            else:
                out = extra_args["original_block"](args)

            if block_index == cfg.end_block and step_box.get("state") is not None:
                st = step_box["state"]
                with _pause_malloc_graph():
                    x_full = unmerge_video_tokens(out["img"], st)
                    args["transformer_options"]["minimax_h3_layout"] = st.orig_layout
                    step_box.clear()
                out = {**out, "img": x_full}

            return out

        return block_patch

    def diffusion_model_wrapper(
        self,
        executor: Callable,
        x: Any,
        timestep: Any,
        context: Any,
        transformer_options: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Any:
        to_in = transformer_options if transformer_options is not None else {}
        progress, step_idx, total_steps = resolve_step_progress(
            to_in,
            timestep=timestep,
            fallback_step=self._fallback_step,
            fallback_total_steps=self.config.fallback_total_steps,
        )
        ratio = self.config.ratio_for_progress(progress)

        if ratio <= 0.0:
            self._log_once(
                ("full", step_idx),
                f"step {step_idx + 1}/{total_steps} ratio=0.00 (full tokens)",
            )
            try:
                return executor(x, timestep, context, to_in, **kwargs)
            finally:
                self._fallback_step += 1

        # Shallow-copy patches_replace["dit"] so per-step wrapping never mutates shared options
        # and automatically wraps BlockSparseAttention regardless of node connection order.
        to = dict(to_in)
        pr = dict(to.get("patches_replace", {}))
        dit = dict(pr.get("dit", {}))
        pr["dit"] = dit
        to["patches_replace"] = pr

        step_box: Dict[str, Any] = {}
        for b_idx in range(self.config.start_block, self.config.end_block + 1):
            prev = dit.get(("double_block", b_idx))
            dit[("double_block", b_idx)] = self._make_block_patch(
                b_idx, prev, ratio, step_box, step_idx, total_steps
            )

        try:
            return executor(x, timestep, context, to, **kwargs)
        finally:
            step_box.clear()
            self._fallback_step += 1


def _is_minimax_h3_model(diffusion_model: Any) -> bool:
    if diffusion_model is None or not hasattr(diffusion_model, "blocks"):
        return False
    if getattr(diffusion_model, "_h3_m3_compatible", False):
        return True
    try:
        from comfy.ldm.minimax.model import MiniMaxH3Model
        if isinstance(diffusion_model, MiniMaxH3Model):
            return True
    except Exception:
        pass
    return type(diffusion_model).__name__ == "MiniMaxH3Model"


def apply_m3_phase(model: Any, config: M3PhaseConfig) -> Any:
    """Apply M3-Phase to a ComfyUI `ModelPatcher`, returning a freshly cloned patcher.

    - Never mutates the input `model` or its underlying `diffusion_model.blocks`.
    - Idempotent: re-applying replaces any existing M3-Phase patch cleanly.
    - Passing `config.enabled = False` cleanly removes any upstream M3-Phase patch.
    - Works in either order with `BlockSparseAttention` (`sol-attn` / `sla`).
    """
    m = model.clone()

    # Resolve ComfyUI lifecycle enum values (with string fallback for unit tests).
    try:
        import comfy.patcher_extension as pe
        wrapper_type = pe.WrappersMP.DIFFUSION_MODEL
        cleanup_type = pe.CallbacksMP.ON_CLEANUP
    except Exception:
        wrapper_type = "diffusion_model"
        cleanup_type = "on_cleanup"

    # Remove any prior H3 M3-Phase hook so chaining/overriding never double-merges.
    if hasattr(m, "remove_wrappers_with_key"):
        m.remove_wrappers_with_key(wrapper_type, M3_PHASE_KEY)
    if hasattr(m, "remove_callbacks_with_key"):
        m.remove_callbacks_with_key(cleanup_type, M3_PHASE_KEY)

    if not config.enabled:
        return m

    diffusion_model = m.get_model_object("diffusion_model")
    if not _is_minimax_h3_model(diffusion_model):
        LOGGER.warning(
            "H3 M3-Phase: target model (%s) is not a MiniMaxH3Model; passing through unchanged.",
            type(diffusion_model).__name__,
        )
        return m

    num_blocks = len(diffusion_model.blocks)
    sanitized = config.validated(num_blocks=num_blocks)
    if not sanitized.enabled:
        return m

    runtime = H3M3PhaseRuntime(sanitized, num_blocks=num_blocks)
    m.add_wrapper_with_key(wrapper_type, M3_PHASE_KEY, runtime.diffusion_model_wrapper)
    m.add_callback_with_key(cleanup_type, M3_PHASE_KEY, lambda _mp: runtime.reset())
    return m


class DirectModelPatchHandle:
    """Reversible handle for standalone (non-ModelPatcher) PyTorch patching.

    Safe to call `unpatch()` multiple times or use as a `with` context manager.
    """

    def __init__(self, diff_model: Any, config: M3PhaseConfig):
        self._diff_model = diff_model
        self.config = config.validated(num_blocks=len(diff_model.blocks))
        self._orig_forwards: Dict[int, Callable] = {}
        self._patched = False
        self.step_idx = 0
        self._state_bundle: Optional[Tuple[MergeState, Any, Any, Any]] = None

    def reset_run(self) -> None:
        self.step_idx = 0
        self._state_bundle = None

    def attach(self) -> "DirectModelPatchHandle":
        if self._patched or not self.config.enabled:
            return self
        handle = self
        n_blocks = len(self._diff_model.blocks)
        for i, blk in enumerate(self._diff_model.blocks):
            orig_fwd = blk.forward
            self._orig_forwards[i] = orig_fwd

            def make_wrapped(b_idx: int, orig_fn: Callable):
                def wrapped_forward(
                    self_blk,
                    x,
                    t_emb,
                    mod_segments,
                    rope_freqs,
                    transformer_options={},
                    attention=None,
                ):
                    if b_idx == 0:
                        handle._state_bundle = None

                    if b_idx == handle.config.start_block:
                        progress, _, _ = resolve_step_progress(
                            transformer_options,
                            fallback_step=handle.step_idx,
                            fallback_total_steps=handle.config.fallback_total_steps,
                        )
                        ratio = handle.config.ratio_for_progress(progress)
                        layout = transformer_options.get("minimax_h3_layout")
                        if ratio > 0.0 and layout is not None:
                            x, mod_segments, rope_freqs, layout_proxy, st = merge_video_tokens(
                                x,
                                mod_segments,
                                rope_freqs,
                                layout,
                                ratio,
                                min_video_tokens=handle.config.min_video_tokens,
                                preserve_residual=handle.config.preserve_residual,
                            )
                            if st is not None:
                                handle._state_bundle = (st, mod_segments, rope_freqs, layout_proxy)

                    if (
                        handle._state_bundle is not None
                        and handle.config.start_block <= b_idx <= handle.config.end_block
                    ):
                        _, mod_segments, rope_freqs, layout_proxy = handle._state_bundle
                        transformer_options["minimax_h3_layout"] = layout_proxy

                    try:
                        out = orig_fn(
                            x,
                            t_emb,
                            mod_segments,
                            rope_freqs,
                            transformer_options=transformer_options,
                            attention=attention,
                        )
                    except Exception:
                        handle._state_bundle = None
                        raise

                    if handle._state_bundle is not None and b_idx == handle.config.end_block:
                        st, _, _, _ = handle._state_bundle
                        out = unmerge_video_tokens(out, st)
                        transformer_options["minimax_h3_layout"] = st.orig_layout
                        handle._state_bundle = None

                    if b_idx == n_blocks - 1:
                        handle.step_idx += 1

                    return out

                return wrapped_forward

            blk.forward = types.MethodType(make_wrapped(i, orig_fwd), blk)

        self._patched = True
        return self

    def unpatch(self) -> None:
        if not self._patched:
            return
        for i, orig_fwd in self._orig_forwards.items():
            self._diff_model.blocks[i].forward = orig_fwd
        self._orig_forwards.clear()
        self._state_bundle = None
        self._patched = False

    def __enter__(self) -> "DirectModelPatchHandle":
        return self.attach()

    def __exit__(self, *exc_info: Any) -> None:
        self.unpatch()


def patch_diffusion_model(diff_model: Any, config: M3PhaseConfig) -> DirectModelPatchHandle:
    """Attach M3-Phase directly to a `MiniMaxH3Model` instance and return a reversible handle."""
    return DirectModelPatchHandle(diff_model, config).attach()
