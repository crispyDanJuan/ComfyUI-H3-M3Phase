"""Unit tests for ComfyUI-H3-M3Phase (CPU-only, no external weights required)."""
from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import torch

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT_DIR = os.path.dirname(PKG_DIR)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

# Load as a proper package even though folder name contains hyphens.
spec = importlib.util.spec_from_file_location(
    "comfyui_h3_m3phase",
    os.path.join(PKG_DIR, "__init__.py"),
    submodule_search_locations=[PKG_DIR],
)
pkg = importlib.util.module_from_spec(spec)
sys.modules["comfyui_h3_m3phase"] = pkg
spec.loader.exec_module(pkg)

from comfyui_h3_m3phase.m3_phase import (  # noqa: E402
    M3_PHASE_KEY,
    LayoutProxy,
    M3PhaseConfig,
    apply_m3_phase,
    config_from_preset,
    merge_video_tokens,
    patch_diffusion_model,
    resolve_step_progress,
    unmerge_video_tokens,
)
from comfyui_h3_m3phase.nodes import (  # noqa: E402
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    H3M3PhaseAdvanced,
    H3M3PhasePatch,
)


@dataclass
class DummyLayout:
    seq_len: int
    segments: List[Tuple[int, int, str]]
    signature: Tuple[int, int, int, int, int]
    extra_attr: str = "preserved"


def make_packed_inputs(
    text_len: int = 16,
    audio_len: int = 20,
    t_lat: int = 17,
    f_tok: int = 32,
    dim: int = 64,
    per_token_mod: bool = False,
    seed: int = 0,
):
    g = torch.Generator().manual_seed(seed)
    n_vid = t_lat * f_tok
    seq_len = text_len + audio_len + n_vid
    x = torch.randn(seq_len, dim, generator=g)
    rope = torch.randn(1, seq_len, 1, 24, 2, 2, generator=g)
    segments = [
        (0, text_len, "text"),
        (text_len, text_len + audio_len, "audio"),
        (text_len + audio_len, seq_len, "video"),
    ]
    layout = DummyLayout(
        seq_len=seq_len,
        segments=segments,
        signature=(text_len, t_lat, 8, 8, audio_len // 2),
    )
    vid_mod = (
        torch.randint(0, 6, (n_vid,), generator=g)
        if per_token_mod
        else 0
    )
    mod_segments = [
        (0, text_len, 1),
        (text_len, text_len + audio_len, 2),
        (text_len + audio_len, seq_len, vid_mod),
    ]
    return x, mod_segments, rope, layout


class DummyBlock:
    def __init__(self, idx: int, scale: float = 1.0):
        self.idx = idx
        self.scale = scale
        self.seen_seq_lens: List[int] = []
        self.seen_layout_lens: List[int] = []

    def forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
        self.seen_seq_lens.append(int(x.shape[0]))
        layout = transformer_options.get("minimax_h3_layout")
        if layout is not None:
            self.seen_layout_lens.append(int(layout.seq_len))
        # Validate consistency of all auxiliary inputs passed into block.
        assert rope_freqs.shape[1] == x.shape[0]
        assert mod_segments[-1][1] == x.shape[0]
        if torch.is_tensor(mod_segments[-1][2]):
            a, b, row = mod_segments[-1]
            assert row.shape[0] == (b - a)
        return x * self.scale


class DummyMiniMaxH3Model:
    _h3_m3_compatible = True

    def __init__(self, num_blocks: int = 50, scale: float = 1.0):
        self.blocks = [DummyBlock(i, scale=scale) for i in range(num_blocks)]

    def forward(self, x, timestep, context, transformer_options={}, layout=None, mod_segments=None, rope_freqs=None, **kwargs):
        wrappers = []
        for wlist in transformer_options.get("wrappers", {}).get("diffusion_model", {}).values():
            wrappers.extend(wlist)

        def run_chain(idx, cur_x, cur_t, cur_ctx, cur_to, **kw):
            if idx >= len(wrappers):
                return self._forward(cur_x, cur_t, cur_ctx, cur_to, **kw)
            return wrappers[idx](
                lambda nx, nt, nc, nto, **nkw: run_chain(idx + 1, nx, nt, nc, nto, **nkw),
                cur_x,
                cur_t,
                cur_ctx,
                cur_to,
                **kw,
            )

        return run_chain(0, x, timestep, context, transformer_options, layout=layout, mod_segments=mod_segments, rope_freqs=rope_freqs, **kwargs)

    def _forward(self, x, timestep, context, transformer_options={}, layout=None, mod_segments=None, rope_freqs=None, **kwargs):
        transformer_options["minimax_h3_layout"] = layout
        blocks_replace = transformer_options.get("patches_replace", {}).get("dit", {})
        h = x
        for i, block in enumerate(self.blocks):
            transformer_options["block_index"] = i
            if ("double_block", i) in blocks_replace:
                def block_wrap(args, _b=block):
                    return {
                        "img": _b.forward(
                            args["img"],
                            args["t_emb"],
                            args["mod_segments"],
                            args["rope_freqs"],
                            transformer_options=args["transformer_options"],
                            attention=args.get("attention"),
                        )
                    }

                h = blocks_replace[("double_block", i)](
                    {
                        "img": h,
                        "t_emb": timestep,
                        "mod_segments": mod_segments,
                        "rope_freqs": rope_freqs,
                        "layout": layout,
                        "transformer_options": transformer_options,
                    },
                    {"original_block": block_wrap},
                )["img"]
            else:
                h = block.forward(h, timestep, mod_segments, rope_freqs, transformer_options=transformer_options)
        return h


class DummyModelPatcher:
    """Minimal faithful stand-in for ComfyUI `ModelPatcher`."""

    def __init__(self, diffusion_model: Any):
        self._dm = diffusion_model
        self.wrappers: Dict[str, Dict[Any, List[Any]]] = {}
        self.callbacks: Dict[str, Dict[Any, List[Any]]] = {}
        self.model_options: Dict[str, Any] = {"transformer_options": {}}

    def clone(self) -> "DummyModelPatcher":
        c = DummyModelPatcher(self._dm)
        c.wrappers = {
            wt: {k: list(v) for k, v in d.items()} for wt, d in self.wrappers.items()
        }
        c.callbacks = {
            ct: {k: list(v) for k, v in d.items()} for ct, d in self.callbacks.items()
        }
        to = dict(self.model_options.get("transformer_options", {}))
        if "patches_replace" in to:
            pr = dict(to["patches_replace"])
            if "dit" in pr:
                pr["dit"] = dict(pr["dit"])
            to["patches_replace"] = pr
        c.model_options = {"transformer_options": to}
        return c

    def get_model_object(self, name: str) -> Any:
        if name == "diffusion_model":
            return self._dm
        raise KeyError(name)

    def add_wrapper_with_key(self, wrapper_type: str, key: str, wrapper: Any) -> None:
        self.wrappers.setdefault(wrapper_type, {}).setdefault(key, []).append(wrapper)

    def remove_wrappers_with_key(self, wrapper_type: str, key: str) -> None:
        self.wrappers.get(wrapper_type, {}).pop(key, None)

    def add_callback_with_key(self, call_type: str, key: str, callback: Any) -> None:
        self.callbacks.setdefault(call_type, {}).setdefault(key, []).append(callback)

    def remove_callbacks_with_key(self, call_type: str, key: str) -> None:
        self.callbacks.get(call_type, {}).pop(key, None)

    def set_model_patch_replace(self, patch: Any, name: str, block_type: str, number: int) -> None:
        to = self.model_options.setdefault("transformer_options", {})
        pr = to.setdefault("patches_replace", {})
        pr.setdefault(name, {})[(block_type, number)] = patch

    def trigger_cleanup(self) -> None:
        for d in self.callbacks.values():
            for clist in d.values():
                for cb in clist:
                    cb(self)

    def run_step(self, x, timestep, sample_sigmas, sigma, layout, mod_segments, rope_freqs):
        to = dict(self.model_options.get("transformer_options", {}))
        if "patches_replace" in to:
            pr = dict(to["patches_replace"])
            if "dit" in pr:
                pr["dit"] = dict(pr["dit"])
            to["patches_replace"] = pr
        to["wrappers"] = self.wrappers
        to["sample_sigmas"] = sample_sigmas
        to["sigmas"] = torch.tensor([sigma], dtype=torch.float32)
        return self._dm.forward(
            x,
            timestep,
            None,
            transformer_options=to,
            layout=layout,
            mod_segments=mod_segments,
            rope_freqs=rope_freqs,
        )


class TestM3PhaseCore(unittest.TestCase):
    def test_merge_unmerge_exact_identity_recovery(self):
        for t_lat in (2, 16, 17):
            x, mod_seg, rope, layout = make_packed_inputs(t_lat=t_lat, f_tok=24, dim=32, seed=t_lat)
            x_m, mod_m, rope_m, lp, state = merge_video_tokens(
                x, mod_seg, rope, layout, ratio=0.70, min_video_tokens=0, preserve_residual=True
            )
            self.assertIsNotNone(state)
            expected_merge = int(round((t_lat // 2) * 24 * 0.70))
            self.assertEqual(state.n_merged, expected_merge)
            self.assertEqual(x_m.shape, (x.shape[0] - expected_merge, x.shape[1]))
            self.assertEqual(rope_m.shape[1], x_m.shape[0])
            self.assertIsInstance(lp, LayoutProxy)
            self.assertEqual(lp.seq_len, x_m.shape[0])
            self.assertEqual(lp.extra_attr, "preserved")

            x_rec = unmerge_video_tokens(x_m, state)
            self.assertEqual(x_rec.shape, x.shape)
            max_err = (x_rec - x).abs().max().item()
            self.assertLess(max_err, 1e-5, f"Identity recovery failed for t_lat={t_lat}: {max_err}")

    def test_merge_selects_most_static_pairs(self):
        # 2 frames x 8 spatial patches: patches 0..3 identical (cos=1), patches 4..7 opposite (cos=-1)
        va = 6
        t_lat, f_tok, dim = 2, 8, 16
        x = torch.zeros(va + t_lat * f_tok, dim)
        base = torch.randn(f_tok, dim)
        x[va : va + f_tok] = base
        frame1 = base.clone()
        frame1[4:] = -base[4:]  # high motion / opposite vectors
        x[va + f_tok :] = frame1

        layout = DummyLayout(
            seq_len=x.shape[0],
            segments=[(0, va, "text"), (va, x.shape[0], "video")],
            signature=(va, t_lat, 4, 8, 0),
        )
        mod_seg = [(0, va, 1), (va, x.shape[0], 0)]
        rope = torch.zeros(1, x.shape[0], 1, 8, 2, 2)

        x_m, _, _, _, state = merge_video_tokens(
            x, mod_seg, rope, layout, ratio=0.50, min_video_tokens=0
        )
        self.assertIsNotNone(state)
        self.assertEqual(state.n_merged, 4)
        merged_patches = sorted((state.idx_a - va).tolist())
        self.assertEqual(merged_patches, [0, 1, 2, 3])
        # Prefix untouched
        self.assertTrue(torch.equal(x_m[:va], x[:va]))

    def test_per_token_mod_segments_and_prefix_integrity(self):
        x, mod_seg, rope, layout = make_packed_inputs(t_lat=6, f_tok=16, per_token_mod=True, seed=7)
        x_m, mod_m, rope_m, lp, state = merge_video_tokens(
            x, mod_seg, rope, layout, ratio=0.50, min_video_tokens=0
        )
        self.assertIsNotNone(state)
        # Prefix segments unchanged
        self.assertEqual(mod_m[0], mod_seg[0])
        self.assertEqual(mod_m[1], mod_seg[1])
        # Video segment shrinks and tensor mod indices shrink identically
        va, new_vb, row = mod_m[2]
        self.assertEqual(new_vb - va, lp.segments[-1][1] - lp.segments[-1][0])
        self.assertEqual(row.shape[0], new_vb - va)
        self.assertEqual(rope_m.shape[1], x_m.shape[0])

    def test_edge_cases_noop_and_no_residual(self):
        x, mod_seg, rope, layout = make_packed_inputs(t_lat=4, f_tok=16)

        # ratio = 0 -> noop
        xo, _, _, lo, st = merge_video_tokens(x, mod_seg, rope, layout, ratio=0.0, min_video_tokens=0)
        self.assertIsNone(st)
        self.assertIs(xo, x)
        self.assertIs(lo, layout)

        # below min_video_tokens -> noop
        _, _, _, _, st = merge_video_tokens(x, mod_seg, rope, layout, ratio=0.70, min_video_tokens=99999)
        self.assertIsNone(st)

        # t_lat = 1 -> noop
        x1, m1, r1, l1 = make_packed_inputs(t_lat=1, f_tok=16)
        _, _, _, _, st = merge_video_tokens(x1, m1, r1, l1, ratio=0.70, min_video_tokens=0)
        self.assertIsNone(st)

        # rope=None & preserve_residual=False -> works without error
        xm, _, rm, _, st = merge_video_tokens(
            x, mod_seg, None, layout, ratio=0.50, min_video_tokens=0, preserve_residual=False
        )
        self.assertIsNone(rm)
        self.assertIsNotNone(st)
        self.assertIsNone(st.diff_half)
        xr = unmerge_video_tokens(xm, st)
        self.assertEqual(xr.shape, x.shape)
        self.assertTrue(torch.allclose(xr[st.idx_a], xr[st.idx_b]))


class TestM3PhaseSchedule(unittest.TestCase):
    def test_presets_exact_step_schedules(self):
        def schedule_for(preset: str, steps: int) -> List[float]:
            cfg = config_from_preset(preset)
            sigmas = torch.linspace(1.0, 0.0, steps + 1)
            out = []
            for s in range(steps):
                prog, idx, tot = resolve_step_progress(
                    {"sample_sigmas": sigmas, "sigmas": sigmas[s : s + 1]}
                )
                self.assertEqual(idx, s)
                self.assertEqual(tot, steps)
                out.append(cfg.ratio_for_progress(prog))
            return out

        self.assertEqual(schedule_for("phase20", 20), [0.70] * 10 + [0.45] * 5 + [0.0] * 5)
        self.assertEqual(schedule_for("phase8", 8), [0.70] * 4 + [0.45] * 2 + [0.0] * 2)
        self.assertEqual(schedule_for("turbo4", 4), [0.75] * 2 + [0.45] * 2)
        self.assertEqual(schedule_for("turbo4_hq", 4), [0.70] * 2 + [0.45] * 1 + [0.0] * 1)
        self.assertEqual(schedule_for("off", 20), [0.0] * 20)

    def test_cfg_same_sigma_invariance_and_fallback(self):
        sigmas = torch.linspace(1.0, 0.0, 21)
        # Calling twice with the same sigma (e.g. cond + uncond) yields identical step_idx
        p1, i1, _ = resolve_step_progress({"sample_sigmas": sigmas, "sigmas": sigmas[10:11]})
        p2, i2, _ = resolve_step_progress({"sample_sigmas": sigmas, "sigmas": sigmas[10:11]})
        self.assertEqual((p1, i1), (p2, i2))
        self.assertEqual(i1, 10)

        # Fallback without sample_sigmas uses fallback_step / fallback_total_steps
        pf, idx_f, tot_f = resolve_step_progress({}, fallback_step=12, fallback_total_steps=20)
        self.assertAlmostEqual(pf, 0.60)
        self.assertEqual((idx_f, tot_f), (12, 20))


class TestM3PhaseIntegration(unittest.TestCase):
    def test_model_patcher_chaining_with_sparse_both_orders(self):
        x, mod_seg, rope, layout = make_packed_inputs(t_lat=8, f_tok=32, dim=16, seed=11)
        sigmas = torch.linspace(1.0, 0.0, 21)

        for order in ("sparse_then_m3", "m3_then_sparse"):
            dm = DummyMiniMaxH3Model(num_blocks=50, scale=1.0)
            mp = DummyModelPatcher(dm)
            sparse_seen: Dict[int, List[int]] = {}

            def add_dummy_sparse(model_patcher: DummyModelPatcher) -> DummyModelPatcher:
                m = model_patcher.clone()
                for i in range(50):
                    def make_sp(b_idx: int):
                        def sp(args, extra):
                            sparse_seen.setdefault(b_idx, []).append(int(args["img"].shape[0]))
                            # Verify layout proxy matches token count inside sparse patch
                            self.assertEqual(
                                args["transformer_options"]["minimax_h3_layout"].seq_len,
                                args["img"].shape[0],
                            )
                            return extra["original_block"](args)
                        return sp
                    # Mimics BlockSparseAttention's direct set_model_patch_replace overwrite!
                    m.set_model_patch_replace(make_sp(i), "dit", "double_block", i)
                return m

            cfg = config_from_preset("phase20", min_video_tokens=0)
            if order == "sparse_then_m3":
                patched = apply_m3_phase(add_dummy_sparse(mp), cfg)
            else:
                patched = add_dummy_sparse(apply_m3_phase(mp, cfg))

            # Early step (step 0 -> 70% merge), mid step (step 12 -> 45%), polish step (step 16 -> 0%)
            for step in (0, 12, 16):
                out = patched.run_step(
                    x,
                    torch.tensor([float(sigmas[step]) * 1000.0]),
                    sigmas,
                    float(sigmas[step]),
                    layout,
                    mod_seg,
                    rope,
                )
                self.assertEqual(out.shape, x.shape)
                self.assertLess((out - x).abs().max().item(), 1e-5)

            n_pairs_tot = (8 // 2) * 32
            s_early = x.shape[0] - int(round(n_pairs_tot * 0.70))
            s_mid = x.shape[0] - int(round(n_pairs_tot * 0.45))
            s_full = x.shape[0]

            # Head block 5 & tail block 41 always stay full
            self.assertEqual(dm.blocks[5].seen_seq_lens, [s_full, s_full, s_full], order)
            self.assertEqual(dm.blocks[41].seen_seq_lens, [s_full, s_full, s_full], order)
            # Middle blocks 6 & 40 see early -> mid -> full
            self.assertEqual(dm.blocks[6].seen_seq_lens, [s_early, s_mid, s_full], order)
            self.assertEqual(dm.blocks[40].seen_seq_lens, [s_early, s_mid, s_full], order)
            # Inner sparse patch also saw the merged sequence in BOTH wiring orders!
            self.assertEqual(sparse_seen[20], [s_early, s_mid, s_full], order)

            # Original model patcher was NOT mutated
            self.assertEqual(mp.wrappers, {})
            patched.trigger_cleanup()

    def test_repatch_and_off_override_idempotency(self):
        dm = DummyMiniMaxH3Model(num_blocks=20)
        mp = DummyModelPatcher(dm)

        p1 = apply_m3_phase(mp, config_from_preset("phase20", start_block=2, end_block=15, min_video_tokens=0))
        p2 = apply_m3_phase(p1, config_from_preset("turbo4", start_block=3, end_block=14, min_video_tokens=0))
        # Only one wrapper under M3_PHASE_KEY (no double-merging!)
        wrappers = p2.wrappers["diffusion_model"][M3_PHASE_KEY]
        self.assertEqual(len(wrappers), 1)

        p_off = apply_m3_phase(p2, config_from_preset("off"))
        self.assertNotIn(M3_PHASE_KEY, p_off.wrappers.get("diffusion_model", {}))

    def test_exception_mid_block_cleans_up_without_leak(self):
        dm = DummyMiniMaxH3Model(num_blocks=20, scale=1.0)
        mp = DummyModelPatcher(dm)
        cfg = config_from_preset("phase20", start_block=2, end_block=14, min_video_tokens=0)
        patched = apply_m3_phase(mp, cfg)

        x, mod_seg, rope, layout = make_packed_inputs(t_lat=4, f_tok=16, dim=16, seed=9)
        sigmas = torch.linspace(1.0, 0.0, 21)

        # Inject a one-shot failure inside block 10
        orig_b10 = dm.blocks[10].forward
        boom_fired = {"done": False}

        def failing_b10(*args, **kwargs):
            if not boom_fired["done"]:
                boom_fired["done"] = True
                raise RuntimeError("simulated interrupt mid-block")
            return orig_b10(*args, **kwargs)

        dm.blocks[10].forward = failing_b10
        with self.assertRaises(RuntimeError):
            patched.run_step(x, torch.tensor([1000.0]), sigmas, float(sigmas[0]), layout, mod_seg, rope)

        # Subsequent step must still run cleanly and recover exact shape & values
        out = patched.run_step(x, torch.tensor([950.0]), sigmas, float(sigmas[1]), layout, mod_seg, rope)
        self.assertEqual(out.shape, x.shape)
        self.assertLess((out - x).abs().max().item(), 1e-5)

    def test_non_h3_model_passthrough_safe(self):
        class ForeignUNet:
            blocks = [object(), object()]

        mp = DummyModelPatcher(ForeignUNet())
        patched = apply_m3_phase(mp, config_from_preset("phase20"))
        self.assertEqual(patched.wrappers, {})

    def test_direct_model_patch_attach_and_idempotent_unpatch(self):
        dm = DummyMiniMaxH3Model(num_blocks=12, scale=1.0)
        orig_fwds = [b.forward for b in dm.blocks]
        x, mod_seg, rope, layout = make_packed_inputs(t_lat=4, f_tok=16, dim=16, seed=3)

        cfg = config_from_preset("phase20", start_block=2, end_block=8, min_video_tokens=0)
        with patch_diffusion_model(dm, cfg) as handle:
            to = {"minimax_h3_layout": layout}
            h = x
            for blk in dm.blocks:
                h = blk.forward(h, None, mod_seg, rope, transformer_options=to)
            self.assertEqual(h.shape, x.shape)
            self.assertLess((h - x).abs().max().item(), 1e-5)
            self.assertLess(dm.blocks[5].seen_seq_lens[0], x.shape[0])
            self.assertEqual(dm.blocks[1].seen_seq_lens[0], x.shape[0])
            self.assertEqual(dm.blocks[9].seen_seq_lens[0], x.shape[0])

        # Context manager exited -> unpatched cleanly, double unpatch is safe
        handle.unpatch()
        for blk, orig in zip(dm.blocks, orig_fwds):
            self.assertEqual(blk.forward, orig)

    def test_comfyui_node_schemas_and_execution(self):
        self.assertIn("H3M3PhasePatch", NODE_CLASS_MAPPINGS)
        self.assertIn("H3M3PhaseAdvanced", NODE_CLASS_MAPPINGS)
        self.assertIn("H3M3PhasePatch", NODE_DISPLAY_NAME_MAPPINGS)
        self.assertIn("H3M3PhaseAdvanced", NODE_DISPLAY_NAME_MAPPINGS)

        for cls in (H3M3PhasePatch, H3M3PhaseAdvanced):
            it = cls.INPUT_TYPES()
            self.assertIn("required", it)
            self.assertIn("model", it["required"])
            self.assertEqual(cls.RETURN_TYPES, ("MODEL",))
            self.assertTrue(hasattr(cls, cls.FUNCTION))

        dm = DummyMiniMaxH3Model(num_blocks=50)
        mp = DummyModelPatcher(dm)
        (out_basic,) = H3M3PhasePatch().patch(mp, preset="phase20", start_block=6, end_block=40, verbose=False)
        self.assertIn(M3_PHASE_KEY, out_basic.wrappers["diffusion_model"])

        (out_adv,) = H3M3PhaseAdvanced().patch(
            mp,
            enabled=True,
            early_ratio=0.70,
            mid_ratio=0.45,
            late_ratio=0.0,
            early_end_percent=0.50,
            mid_end_percent=0.75,
            start_block=6,
            end_block=40,
            min_video_tokens=2048,
            min_cosine_sim=0.15,
            preserve_residual=True,
            taylor_mode="balanced_4",
            taylor_damp=0.5,
            verbose=False,
        )
        self.assertIn(M3_PHASE_KEY, out_adv.wrappers["diffusion_model"])

        (out_t4,) = H3M3PhasePatch().patch(mp, preset="phase20_taylor4", min_cosine_sim=0.20)
        self.assertIn(M3_PHASE_KEY, out_t4.wrappers["diffusion_model"])


class TestMinCosineSimAndTaylorSeer(unittest.TestCase):
    def test_min_cosine_sim_safety_valve_clamps_merges(self):
        # 2 frames x 8 patches: 2 identical (cos=1.0), 6 opposite (cos=-1.0)
        va = 4
        t_lat, f_tok, dim = 2, 8, 16
        x = torch.zeros(va + t_lat * f_tok, dim)
        base = torch.randn(f_tok, dim)
        x[va : va + f_tok] = base
        frame1 = -base.clone()
        frame1[:2] = base[:2]
        x[va + f_tok :] = frame1

        layout = DummyLayout(
            seq_len=x.shape[0],
            segments=[(0, va, "text"), (va, x.shape[0], "video")],
            signature=(va, t_lat, 4, 8, 0),
        )
        mod_seg = [(0, va, 1), (va, x.shape[0], 0)]
        rope = torch.zeros(1, x.shape[0], 1, 8, 2, 2)

        # Without safety valve (min_cosine_sim=-1.0): 75% forces 6 merges
        _, _, _, _, st_free = merge_video_tokens(
            x, mod_seg, rope, layout, ratio=0.75, min_video_tokens=0, min_cosine_sim=-1.0
        )
        self.assertIsNotNone(st_free)
        self.assertEqual(st_free.n_merged, 6)

        # With safety valve (min_cosine_sim=0.20): clamps down to only the 2 truly static pairs!
        _, _, _, _, st_safe = merge_video_tokens(
            x, mod_seg, rope, layout, ratio=0.75, min_video_tokens=0, min_cosine_sim=0.20
        )
        self.assertIsNotNone(st_safe)
        self.assertEqual(st_safe.n_merged, 2)
        self.assertEqual(sorted((st_safe.idx_a - va).tolist()), [0, 1])

        # If threshold exceeds all pairs (e.g., all opposite, min_cosine_sim=0.5): noop
        x_opp = x.clone()
        x_opp[va + f_tok :] = -base
        xo, _, _, _, st_none = merge_video_tokens(
            x_opp, mod_seg, rope, layout, ratio=0.75, min_video_tokens=0, min_cosine_sim=0.50
        )
        self.assertIsNone(st_none)
        self.assertIs(xo, x_opp)

    def test_taylor_skip_steps_and_short_schedule_guard(self):
        c4 = config_from_preset("phase20_taylor4")
        self.assertEqual(c4.taylor_skip_steps(20), {7, 9, 12, 14})
        self.assertEqual(c4.taylor_skip_steps(8), set())  # auto-disabled < 12 steps!
        self.assertEqual(c4.taylor_skip_steps(4), set())

        c3 = config_from_preset("phase20", taylor_mode="conservative_3")
        self.assertEqual(c3.taylor_skip_steps(20), {8, 11, 14})

        c_off = config_from_preset("phase20")
        self.assertEqual(c_off.taylor_skip_steps(20), set())

    def test_taylor_extrapolation_list_output_and_cfg_isolation(self):
        class DualStreamModel(DummyMiniMaxH3Model):
            def __init__(self):
                super().__init__(num_blocks=10)
                self.calls = 0

            def _forward(self, x, timestep, context, transformer_options={}, **kwargs):
                self.calls += 1
                s = float(timestep.flatten()[0].item()) / 1000.0
                branch = transformer_options.get("cond_or_uncond", [0])[0]
                # Linear velocity v(s) = (1 + branch) * (2.0 + 4.0 * s)
                v_vid = torch.full((2, 4), (1.0 + branch) * (2.0 + 4.0 * s))
                v_aud = torch.full((2, 2), (1.0 + branch) * (1.0 - 2.0 * s))
                return [v_vid, v_aud]

        dm = DualStreamModel()
        mp = DummyModelPatcher(dm)
        cfg = config_from_preset(
            "phase20_taylor4",
            start_block=2,
            end_block=6,
            taylor_damp=1.0,  # damp=1.0 recovers linear velocity EXACTLY!
            min_video_tokens=99999,
        )
        patched = apply_m3_phase(mp, cfg)
        sigmas = torch.linspace(1.0, 0.0, 21)

        # Simulate 20-step loop with 2 CFG branches (cond=0, uncond=1)
        for step in range(20):
            s = float(sigmas[step])
            for branch in (0, 1):
                to = {
                    "wrappers": patched.wrappers,
                    "sample_sigmas": sigmas,
                    "sigmas": torch.tensor([s], dtype=torch.float32),
                    "cond_or_uncond": [branch],
                }
                out = dm.forward(
                    [torch.zeros(2, 4), torch.zeros(2, 2)],
                    torch.tensor([s * 1000.0]),
                    None,
                    transformer_options=to,
                )
                exp_v = (1.0 + branch) * (2.0 + 4.0 * s)
                exp_a = (1.0 + branch) * (1.0 - 2.0 * s)
                self.assertAlmostEqual(out[0][0, 0].item(), exp_v, places=4)
                self.assertAlmostEqual(out[1][0, 0].item(), exp_a, places=4)

        # 20 steps x 2 branches = 40 total; 4 steps x 2 branches = 8 skipped -> 32 real calls!
        self.assertEqual(dm.calls, 32)
        patched.trigger_cleanup()


class TestCurvTaylorV2(unittest.TestCase):
    def test_seed_lock_curv_zero_coupling_on_generic_model(self):
        # Pure outer-wrapper preset must attach cleanly even to a model without .blocks / PackedLayout!
        class GenericDualStreamModel:
            def __init__(self):
                self.calls = 0

            def forward(self, x, timestep, context, transformer_options={}, **kwargs):
                wrappers = []
                for wlist in transformer_options.get("wrappers", {}).get("diffusion_model", {}).values():
                    wrappers.extend(wlist)

                def run(idx, cx, ct, cc, cto, **kw):
                    if idx >= len(wrappers):
                        self.calls += 1
                        s = float(ct.flatten()[0].item()) / 1000.0
                        # Nearly flat velocity -> low curvature kappa -> triggers skips & tail double-skips!
                        return [
                            torch.full((2, 4), 10.0 + 0.5 * s),
                            torch.full((2, 2), 5.0 - 0.2 * s),
                        ]
                    return wrappers[idx](
                        lambda nx, nt, nc, nto, **nkw: run(idx + 1, nx, nt, nc, nto, **nkw),
                        cx, ct, cc, cto, **kw,
                    )

                return run(0, x, timestep, context, transformer_options, **kwargs)

        dm = GenericDualStreamModel()
        mp = DummyModelPatcher(dm)
        cfg = config_from_preset("seed_lock_curv")
        self.assertFalse(cfg.uses_token_merging())
        self.assertTrue(cfg.uses_curv_taylor())
        patched = apply_m3_phase(mp, cfg)
        self.assertIn(M3_PHASE_KEY, patched.wrappers["diffusion_model"])

        sigmas = torch.linspace(1.0, 0.0, 21)
        for step in range(20):
            s = float(sigmas[step])
            to = {
                "wrappers": patched.wrappers,
                "sample_sigmas": sigmas,
                "sigmas": torch.tensor([s], dtype=torch.float32),
                "cond_or_uncond": [0],
            }
            out = dm.forward([torch.zeros(2, 4), torch.zeros(2, 2)], torch.tensor([s * 1000.0]), None, transformer_options=to)
            self.assertEqual(out[0].shape, (2, 4))
            self.assertEqual(out[1].shape, (2, 2))

        # Flat trajectory (kappa ~ 0.05 << 3.5) should skip 6-7 steps out of 20 (calls <= 14)
        self.assertLessEqual(dm.calls, 14)
        self.assertGreaterEqual(dm.calls, 13)
        patched.trigger_cleanup()

    def test_curvature_gate_blocks_high_curvature_and_deduplicates_multistage_sigma(self):
        class HighCurvModel(DummyMiniMaxH3Model):
            def __init__(self, steep: bool = True):
                super().__init__(num_blocks=6)
                self.calls = 0
                self.steep = steep

            def _forward(self, x, timestep, context, transformer_options={}, **kwargs):
                self.calls += 1
                s = float(timestep.flatten()[0].item()) / 1000.0
                if self.steep:
                    # Huge velocity change per sigma (kappa >> 12.0) -> gate must refuse ALL skips!
                    angle = s * 40.0
                    v = torch.tensor([[torch.cos(torch.tensor(angle)), torch.sin(torch.tensor(angle))]]).repeat(2, 2)
                else:
                    v = torch.full((2, 4), 10.0 + 0.1 * s)
                return [v, torch.ones(2, 2)]

        # 1. Steep trajectory -> curv_v2_safe refuses skips (all 20 real calls)
        dm_steep = HighCurvModel(steep=True)
        patched_steep = apply_m3_phase(DummyModelPatcher(dm_steep), config_from_preset("seed_lock_curv"))
        sigmas = torch.linspace(1.0, 0.0, 21)
        for step in range(20):
            s = float(sigmas[step])
            to = {
                "wrappers": patched_steep.wrappers,
                "sample_sigmas": sigmas,
                "sigmas": torch.tensor([s], dtype=torch.float32),
                "cond_or_uncond": [0],
            }
            dm_steep.forward([torch.zeros(2, 4), torch.zeros(2, 2)], torch.tensor([s * 1000.0]), None, transformer_options=to)
        self.assertEqual(dm_steep.calls, 20)

        # 2. Multi-stage duplicate sigma calls on flat trajectory must not corrupt history
        dm_flat = HighCurvModel(steep=False)
        patched_flat = apply_m3_phase(DummyModelPatcher(dm_flat), config_from_preset("seed_lock_curv"))
        for step in range(20):
            s = float(sigmas[step])
            # Repeat step 5 twice with identical sigma (simulating multi-stage sampler eval)
            repeats = 2 if step == 5 else 1
            for _ in range(repeats):
                to = {
                    "wrappers": patched_flat.wrappers,
                    "sample_sigmas": sigmas,
                    "sigmas": torch.tensor([s], dtype=torch.float32),
                    "cond_or_uncond": [0],
                }
                out = dm_flat.forward([torch.zeros(2, 4), torch.zeros(2, 2)], torch.tensor([s * 1000.0]), None, transformer_options=to)
                self.assertTrue(torch.isfinite(out[0]).all())
        self.assertLessEqual(dm_flat.calls, 15)

    def test_curv_taylor_short_schedule_auto_disabled_and_new_presets(self):
        dm = DummyMiniMaxH3Model(num_blocks=50)
        mp = DummyModelPatcher(dm)
        # Short 8-step turbo schedule must auto-disable CurvTaylorV2 (0 skips)
        patched = apply_m3_phase(mp, config_from_preset("seed_lock_curv"))
        sigmas8 = torch.linspace(1.0, 0.0, 9)
        x, mod_seg, rope, layout = make_packed_inputs(t_lat=4, f_tok=16, dim=16, seed=5)
        for step in range(8):
            out = patched.run_step(x, torch.tensor([float(sigmas8[step]) * 1000.0]), sigmas8, float(sigmas8[step]), layout, mod_seg, rope)
            self.assertEqual(out.shape, x.shape)
        # All 8 steps ran through block 0 (none skipped)
        self.assertEqual(len(dm.blocks[0].seen_seq_lens), 8)

        # Node execution for both new presets
        (out_sl,) = H3M3PhasePatch().patch(mp, preset="seed_lock_curv")
        (out_ms,) = H3M3PhasePatch().patch(mp, preset="max_speed_curv")
        self.assertIn(M3_PHASE_KEY, out_sl.wrappers["diffusion_model"])
        self.assertIn(M3_PHASE_KEY, out_ms.wrappers["diffusion_model"])


if __name__ == "__main__":
    unittest.main()
