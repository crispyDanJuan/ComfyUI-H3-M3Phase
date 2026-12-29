"""Controlled RTX 5070 Ti Audit & M3-Phase v2-Prototype Verification Suite.

Directly tests every experimental blind spot & v2 algorithm hypothesis:
  Part A (Unified Warm 4-Step Turbo, Dynamic Car, seed=42, NVFP4-HQ):
    1. Dense warm baseline (eliminates cross-session Baseline A/B/C drift)
    2. Sparse + M3-Phase v1 (turbo4: 75->45%)
    3. Sparse + M3-Phase v1 (turbo4_hq: 70->45->0%)
    4. Sparse + M3-Phase v2-proto (70->45->0% + replicate-Laplacian + Midpoint-RoPE + 128-Tile)

  Part B (20-Step Native No-LoRA, Static Talking Portrait + Crisp Sign Text, seed=108, NVFP4-HQ):
    1. Dense warm baseline
    2. Sparse + M3-Phase v1 (phase20: 70->45->0%, cosine-only)
    3. Sparse + M3-Phase v2-proto (phase20: 70->45->0% + replicate-Laplacian + Midpoint-RoPE + 128-Tile)

Measures:
  - Wall time, per-step latency, speedup (same-session warm baseline)
  - Video LatentCos, Audio LatentCos, Audio Framewise Cosine (93 frames)
  - Decoded Audio Log-Mel Spectrogram Cosine & Temporal RMS Envelope Pearson r (32kHz)
  - Decoded Video Full-Frame & Center-ROI PSNR / SSIM
  - Exports 6 sampled full-res PNG frames/run for official LPIPS (Alex & VGG) evaluation
  - Exports visual comparison grids (including 1:1 native zoom on face & background text)
"""
import asyncio
import contextlib
import gc
import json
import math
import os
import sys
import time
import types

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
import torchaudio

COMFY_ROOT = os.environ.get(
    "COMFYUI_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")),
)
M3_NODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, COMFY_ROOT)


def _import_m3_phase():
    import importlib.util
    if "h3_m3_phase_mod" in sys.modules:
        return sys.modules["h3_m3_phase_mod"]
    spec = importlib.util.spec_from_file_location("h3_m3_phase_mod", os.path.join(M3_NODE_DIR, "m3_phase.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["h3_m3_phase_mod"] = mod
    spec.loader.exec_module(mod)
    return mod

OUT_DIR = os.environ.get("M3_OUT_DIR", os.path.dirname(os.path.abspath(__file__)))
FRAMES_DIR = os.path.join(OUT_DIR, "audit_frames")
os.makedirs(FRAMES_DIR, exist_ok=True)

CAR_COND_CACHE = os.environ.get("M3_CAR_COND_CACHE", os.path.join(OUT_DIR, "h3_ab_cond_1344x768_56f.pt"))
PORTRAIT_COND_CACHE = os.path.join(OUT_DIR, "h3_portrait_cond_1344x768_56f.pt")

WIDTH, HEIGHT, FRAMES = 1344, 768, 56
SAMPLE_FRAME_IDXS = [0, 11, 22, 33, 44, 55]

PORTRAIT_PROMPT = (
    "A fixed tripod close-up studio shot of a young woman in a dark blazer speaking calmly and "
    "clearly to the camera with subtle natural facial expressions and precise lip movement, "
    "saying hello and introducing a new video engine. Behind her on a clean dark studio wall is "
    "a crisp, sharply focused white sign reading 'MINIMAX H3 STUDIO 2026'. Soft even studio "
    "lighting, clear close-mic female spoken voice in a quiet room."
)


def call_node(cls_name, **kwargs):
    import nodes
    cls = nodes.NODE_CLASS_MAPPINGS[cls_name]
    if hasattr(cls, "execute"):
        res = cls.execute(**kwargs)
        return res.args if hasattr(res, "args") else res
    inst = cls()
    return getattr(inst, cls.FUNCTION)(**kwargs)


def init_comfy():
    import comfy.cli_args as cli_args
    cli_args.args.reserve_vram = 3.5
    import comfy_aimdo.control
    from comfy.cli_args import args

    simple_vram_headroom = int(args.reserve_vram * 1024 ** 3)
    print(f"[Init] reserve_vram={args.reserve_vram}GB -> simple_vram_headroom={simple_vram_headroom}", flush=True)
    try:
        comfy_aimdo.control.init(simple_vram_headroom=simple_vram_headroom)
    except TypeError:
        comfy_aimdo.control.init()

    import nodes
    import comfy.model_management as mm
    import comfy.model_patcher
    import comfy.memory_management

    try:
        aimdo_ok = comfy_aimdo.control.init_devices(
            (d.index, int(args.vram_headroom * 1024 ** 3)) for d in mm.get_all_torch_devices()
        )
    except TypeError:
        aimdo_ok = comfy_aimdo.control.init_devices(d.index for d in mm.get_all_torch_devices())
    if aimdo_ok:
        comfy.model_patcher.CoreModelPatcher = comfy.model_patcher.ModelPatcherDynamic
        comfy.memory_management.aimdo_enabled = True
        print("[Init] DynamicVRAM enabled", flush=True)

    asyncio.run(nodes.init_extra_nodes(init_custom_nodes=True))
    assert "H3M3PhasePatch" in nodes.NODE_CLASS_MAPPINGS, "H3M3PhasePatch missing!"
    return mm


# ---------------------------------------------------------------------------
# M3-Phase v2 Prototype (ALL 6 fixes: replicate-pad Laplacian, H_p=H_lat//2,
# 128-Tile S_min clamp, Midpoint RoPE on [1,S,1,rot/2,2,2], a>=vb shift)
# ---------------------------------------------------------------------------

def _midpoint_rope(rope_a: torch.Tensor, rope_b: torch.Tensor) -> torch.Tensor:
    """Normalized midpoint rotation for ComfyUI H3 [1, S, 1, rot_dim/2, 2, 2] matrices."""
    mid = 0.5 * (rope_a.float() + rope_b.float())
    norms = mid.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return (mid / norms).to(rope_a.dtype)


def merge_video_tokens_v2(
    x: torch.Tensor,
    mod_segments,
    rope_freqs,
    layout,
    ratio: float,
    *,
    lambda_struct: float = 0.35,
    tile_align: int = 128,
    min_video_tokens: int = 2048,
):
    _m3 = _import_m3_phase()
    LayoutProxy, MergeState, _find_video_segment = _m3.LayoutProxy, _m3.MergeState, _m3._find_video_segment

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

    sig = getattr(layout, "signature", None)
    if sig is None or len(sig) < 4:
        return x, mod_segments, rope_freqs, layout, None
    t_lat, h_lat, w_lat = int(sig[1]), int(sig[2]), int(sig[3])
    # MiniMax H3 uses 2x2 spatial patchify inside _frame_grid(latent_h, latent_w)
    h_p, w_p = h_lat // 2, w_lat // 2
    f_tok = h_p * w_p
    n_pairs = t_lat // 2
    if n_pairs < 1 or f_tok < 1 or n_vid != t_lat * f_tok:
        return x, mod_segments, rope_freqs, layout, None

    S, D = x.shape
    vid = x[va:vb].view(t_lat, h_p, w_p, D)
    v_a = vid[0 : 2 * n_pairs : 2]  # [n_pairs, H_p, W_p, D]
    v_b = vid[1 : 2 * n_pairs : 2]

    # 1A: Temporal stability (motion gate)
    sim_temp = F.cosine_similarity(v_a.float(), v_b.float(), dim=-1)  # [n_pairs, H_p, W_p]

    # 1B: Spatial structural salience with REPLICATE padding (zero boundary artifact!)
    v_mid = 0.5 * (v_a.float() + v_b.float())
    v_nchw = v_mid.permute(0, 3, 1, 2)  # [n_pairs, D, H_p, W_p]
    v_padded = F.pad(v_nchw, (1, 1, 1, 1), mode="replicate")
    v_smooth = F.avg_pool2d(v_padded, kernel_size=3, stride=1, padding=0)
    lap_energy = (v_nchw - v_smooth).norm(dim=1) / (v_nchw.norm(dim=1) + 1e-5)

    # Frame-pair-wide Z-score fusion
    z_temp = (sim_temp - sim_temp.mean()) / (sim_temp.std() + 1e-5)
    z_struct = (lap_energy - lap_energy.mean()) / (lap_energy.std() + 1e-5)
    merge_score = (z_temp - lambda_struct * z_struct).reshape(-1)

    # Exact 128-Tile alignment clamped to valid [S_min, S]
    max_pairs = merge_score.numel()
    raw_merge = int(round(max_pairs * ratio))
    if tile_align > 1:
        s_min = S - max_pairs
        min_aligned_s = int(math.ceil(s_min / tile_align)) * tile_align
        desired_s = ((S - raw_merge) // tile_align) * tile_align
        target_s = min(S, max(min_aligned_s, desired_s))
        n_merge = max(0, min(S - target_s, max_pairs))
    else:
        n_merge = max(0, min(raw_merge, max_pairs))

    if n_merge <= 0:
        return x, mod_segments, rope_freqs, layout, None

    _, top_ids = torch.topk(merge_score, k=n_merge, largest=True, sorted=False)
    pair_k = top_ids // f_tok
    patch_p = top_ids % f_tok
    idx_a = va + (2 * pair_k) * f_tok + patch_p
    idx_b = va + (2 * pair_k + 1) * f_tok + patch_p

    keep_mask = torch.ones(S, dtype=torch.bool, device=x.device)
    keep_mask[idx_b] = False
    assert keep_mask[:va].all(), "Omni-modal isolation violated before video segment!"
    assert keep_mask[vb:].all(), "Omni-modal isolation violated after video segment!"

    xa = x[idx_a]
    xb = x[idx_b]
    diff_half = 0.5 * (xb - xa)

    x_new = x.clone()
    x_new[idx_a] = 0.5 * (xa + xb)
    keep_idx = torch.nonzero(keep_mask, as_tuple=False).squeeze(1)
    x_merged = x_new[keep_idx]

    old_to_new = torch.empty(S, dtype=torch.long, device=x.device)
    old_to_new[keep_idx] = torch.arange(keep_idx.numel(), device=x.device)
    merged_pos_a = old_to_new[idx_a]

    # Midpoint RoPE interpolation on verified [1, S, 1, rot_dim/2, 2, 2]
    if rope_freqs is not None:
        rope_new = rope_freqs.clone()
        rope_new[:, idx_a] = _midpoint_rope(rope_freqs[:, idx_a], rope_freqs[:, idx_b])
        rope_merged = rope_new[:, keep_idx]
    else:
        rope_merged = None

    new_vb = vb - n_merge
    vid_keep_mask = keep_mask[va:vb]
    new_mod_segments = []
    for a, b, row in mod_segments:
        if a == va and b == vb:
            new_mod_segments.append((va, new_vb, row[vid_keep_mask] if torch.is_tensor(row) else row))
        elif a >= vb:
            new_mod_segments.append((a - n_merge, b - n_merge, row))
        else:
            new_mod_segments.append((a, b, row))

    new_layout_segments = []
    for a, b, kind in layout.segments:
        if kind == "video" and a == va and b == vb:
            new_layout_segments.append((va, new_vb, kind))
        elif a >= vb:
            new_layout_segments.append((a - n_merge, b - n_merge, kind))
        else:
            new_layout_segments.append((a, b, kind))

    layout_proxy = LayoutProxy(layout, x_merged.shape[0], new_layout_segments)
    state = MergeState(
        orig_seq_len=S,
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


def apply_m3_v2_proto(model, preset="phase20", lambda_struct=0.35, tile_align=128):
    """Apply M3-Phase v2-proto using the exact ComfyUI H3M3PhaseRuntime patches_replace lifecycle."""
    from comfy.patcher_extension import CallbacksMP, WrappersMP
    m3_phase = _import_m3_phase()

    cfg = m3_phase.config_from_preset(preset)
    m = model.clone()
    n_blocks = len(m.model.diffusion_model.blocks)

    class H3M3PhaseV2Runtime(m3_phase.H3M3PhaseRuntime):
        def _make_block_patch(self, block_index, previous, ratio, step_box, step_idx, total_steps):
            c_cfg = self.config

            def block_patch(args, extra_args):
                if block_index == c_cfg.start_block:
                    layout = args.get("layout") or args.get("transformer_options", {}).get("minimax_h3_layout")
                    if layout is not None:
                        with m3_phase._pause_malloc_graph():
                            x_m, mod_m, rope_m, layout_proxy, st = merge_video_tokens_v2(
                                args["img"],
                                args["mod_segments"],
                                args["rope_freqs"],
                                layout,
                                ratio,
                                lambda_struct=lambda_struct,
                                tile_align=tile_align,
                                min_video_tokens=c_cfg.min_video_tokens,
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
                elif c_cfg.start_block < block_index <= c_cfg.end_block and step_box.get("state") is not None:
                    args = {
                        **args,
                        "mod_segments": step_box["mod_segments"],
                        "rope_freqs": step_box["rope_freqs"],
                        "layout": step_box["layout_proxy"],
                    }
                    args["transformer_options"]["minimax_h3_layout"] = step_box["layout_proxy"]

                out = previous(args, extra_args) if previous is not None else extra_args["original_block"](args)

                if block_index == c_cfg.end_block and step_box.get("state") is not None:
                    st = step_box["state"]
                    with m3_phase._pause_malloc_graph():
                        x_full = m3_phase.unmerge_video_tokens(out["img"], st)
                        args["transformer_options"]["minimax_h3_layout"] = st.orig_layout
                        step_box.clear()
                    out = {**out, "img": x_full}
                return out

            return block_patch

    runtime = H3M3PhaseV2Runtime(cfg, num_blocks=n_blocks)
    m.remove_wrappers_with_key(WrappersMP.DIFFUSION_MODEL, m3_phase.M3_PHASE_KEY)
    m.remove_callbacks_with_key(CallbacksMP.ON_CLEANUP, m3_phase.M3_PHASE_KEY)
    m.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, m3_phase.M3_PHASE_KEY, runtime.diffusion_model_wrapper)
    m.add_callback_with_key(CallbacksMP.ON_CLEANUP, m3_phase.M3_PHASE_KEY, lambda *a, **kw: runtime.reset())
    return m


# ---------------------------------------------------------------------------
# Metrics: Video (PSNR, SSIM, ROI) + Audio (LatentCos, FrameCos, LogMel, RMS r)
# ---------------------------------------------------------------------------

def unpack_av_latents(lat_dict):
    s = lat_dict["samples"]
    if getattr(s, "is_nested", False):
        parts = s.unbind()
        return parts[0].float().cpu(), parts[1].float().cpu()
    return s.float().cpu(), None


def compute_audio_latent_metrics(ref_aud, test_aud):
    # Shape: [1, 32, 2, 93] -> flatten & per-frame (dim=-1 is 93 time frames)
    cos_global = F.cosine_similarity(ref_aud.flatten(), test_aud.flatten(), dim=0).item()
    r_f = ref_aud.reshape(-1, ref_aud.shape[-1])  # [C*2, 93]
    t_f = test_aud.reshape(-1, test_aud.shape[-1])
    cos_frames = F.cosine_similarity(r_f, t_f, dim=0)  # [93]
    # Temporal energy envelope across the 93 audio latent frames
    r_env = r_f.norm(dim=0).numpy()
    t_env = t_f.norm(dim=0).numpy()
    env_r = float(np.corrcoef(r_env, t_env)[0, 1]) if (r_env.std() > 1e-8 and t_env.std() > 1e-8) else 1.0
    return {
        "aud_lat_cos": float(cos_global),
        "aud_lat_frame_cos_mean": float(cos_frames.mean().item()),
        "aud_lat_frame_cos_min": float(cos_frames.min().item()),
        "aud_lat_env_corr": env_r,
    }


def compute_decoded_audio_metrics(ref_audio_dict, test_audio_dict):
    # ComfyUI audio dict: {"waveform": [B, C, N], "sample_rate": sr}
    sr = int(ref_audio_dict["sample_rate"])
    w_ref = ref_audio_dict["waveform"][0].float().cpu()   # [C, N]
    w_tst = test_audio_dict["waveform"][0].float().cpu()  # [C, N]
    n = min(w_ref.shape[-1], w_tst.shape[-1])
    w_ref, w_tst = w_ref[:, :n], w_tst[:, :n]

    # Mono mix for spectrogram & energy envelope alignment
    m_ref = w_ref.mean(dim=0)
    m_tst = w_tst.mean(dim=0)

    mel_tf = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr, n_fft=1024, hop_length=320, n_mels=64, power=2.0
    )
    lm_ref = torch.log1p(mel_tf(m_ref))  # [64, T_mel]
    lm_tst = torch.log1p(mel_tf(m_tst))
    mel_cos = F.cosine_similarity(lm_ref.flatten(), lm_tst.flatten(), dim=0).item()
    mel_l1 = (lm_ref - lm_tst).abs().mean().item()

    # 10ms RMS energy envelope Pearson correlation (direct lip-sync / timing alignment!)
    hop = 320  # 10ms @ 32kHz
    n_win = n // hop
    e_ref = m_ref[: n_win * hop].view(n_win, hop).pow(2).mean(dim=1).sqrt().numpy()
    e_tst = m_tst[: n_win * hop].view(n_win, hop).pow(2).mean(dim=1).sqrt().numpy()
    rms_corr = float(np.corrcoef(e_ref, e_tst)[0, 1]) if (e_ref.std() > 1e-8 and e_tst.std() > 1e-8) else 1.0

    # Audio SNR-like energy ratio (check no silence/clipping collapse)
    rms_ratio = float((m_tst.pow(2).mean().sqrt() / (m_ref.pow(2).mean().sqrt() + 1e-8)).item())

    return {
        "sample_rate": sr,
        "aud_logmel_cos": float(mel_cos),
        "aud_logmel_l1": float(mel_l1),
        "aud_rms_env_corr": rms_corr,
        "aud_rms_ratio": rms_ratio,
    }


def compute_psnr_ssim(a_np, b_np):
    mse = np.mean((a_np - b_np) ** 2, axis=(1, 2, 3))
    psnr = np.mean(10.0 * np.log10(1.0 / np.maximum(mse, 1e-10)))
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    ssims = []
    for t in range(a_np.shape[0]):
        x, y = a_np[t], b_np[t]
        H, W, C = x.shape
        h8, w8 = (H // 8) * 8, (W // 8) * 8
        xb = x[:h8, :w8].reshape(h8 // 8, 8, w8 // 8, 8, C).transpose(0, 2, 4, 1, 3).reshape(-1, 64)
        yb = y[:h8, :w8].reshape(h8 // 8, 8, w8 // 8, 8, C).transpose(0, 2, 4, 1, 3).reshape(-1, 64)
        mx, my = xb.mean(axis=1), yb.mean(axis=1)
        vx, vy = xb.var(axis=1), yb.var(axis=1)
        cov = np.mean((xb - mx[:, None]) * (yb - my[:, None]), axis=1)
        s = ((2 * mx * my + C1) * (2 * cov + C2)) / ((mx ** 2 + my ** 2 + C1) * (vx + vy + C2))
        ssims.append(np.mean(s))
    return float(psnr), float(np.mean(ssims))


def center_crop_50(arr):
    # arr: [T, H, W, C] -> center 50% H and W (face + background text ROI)
    _, H, W, _ = arr.shape
    y0, y1 = H // 4, (3 * H) // 4
    x0, x1 = W // 4, (3 * W) // 4
    return arr[:, y0:y1, x0:x1, :]


def save_sampled_frames(arr_f32, run_tag):
    u8 = np.clip(arr_f32 * 255.0, 0, 255).astype(np.uint8)
    d = os.path.join(FRAMES_DIR, run_tag)
    os.makedirs(d, exist_ok=True)
    T = u8.shape[0]
    for idx in SAMPLE_FRAME_IDXS:
        i = min(idx, T - 1)
        Image.fromarray(u8[i]).save(os.path.join(d, f"f{i:02d}.png"))
    return u8


def save_comparison_grid(rows_u8_with_labels, out_path, include_zoom=False):
    # rows_u8_with_labels: list of (label, u8_array [T, H, W, 3])
    tw, th = 448, 256
    T = rows_u8_with_labels[0][1].shape[0]
    idxs = [0, T // 2, T - 1]
    n_cols = 4 if include_zoom else 3
    header_h = 26
    canvas = Image.new("RGB", (tw * n_cols, (th + header_h) * len(rows_u8_with_labels)), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)

    for r_i, (label, arr) in enumerate(rows_u8_with_labels):
        y_top = r_i * (th + header_h)
        draw.text((10, y_top + 6), label, fill=(240, 244, 248))
        for c_i, f_idx in enumerate(idxs):
            im = Image.fromarray(arr[f_idx]).resize((tw, th), Image.BICUBIC)
            canvas.paste(im, (c_i * tw, y_top + header_h))
        if include_zoom:
            # Native 1:1 crop from center of middle frame (face + background text sign)
            mid_im = arr[T // 2]
            H, W, _ = mid_im.shape
            cy, cx = int(H * 0.44), W // 2
            y0 = max(0, cy - th // 2)
            x0 = max(0, cx - tw // 2)
            crop = Image.fromarray(mid_im[y0 : y0 + th, x0 : x0 + tw])
            canvas.paste(crop, (3 * tw, y_top + header_h))
    canvas.save(out_path)
    print(f"[Visual] Saved grid -> {out_path}", flush=True)


def run_sampling_timed(model_obj, cond, latent, steps, seed, label):
    """Run KSampler with per-step wall-clock timing via ComfyUI step callback."""
    import comfy.utils
    (sampler,) = call_node("KSamplerSelect", sampler_name="res_multistep")
    (sigmas,) = call_node("BasicScheduler", model=model_obj, scheduler="simple", steps=steps, denoise=1.0)
    (noise,) = call_node("RandomNoise", noise_seed=seed)
    (guider,) = call_node("BasicGuider", model=model_obj, conditioning=cond)

    # Track per-step timings via tqdm/progress wrapper or lightweight diffusion wrapper
    step_times = []
    last_t = [None]
    orig_pbar = comfy.utils.ProgressBar

    class TimedPBar(orig_pbar):
        def update_absolute(self, value, total=None, preview=None):
            now = time.perf_counter()
            if last_t[0] is not None and value > 0:
                step_times.append(round(now - last_t[0], 3))
            last_t[0] = now
            return super().update_absolute(value, total, preview)

    comfy.utils.ProgressBar = TimedPBar
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    last_t[0] = t0
    try:
        with torch.inference_mode():
            out_lat, _ = call_node(
                "SamplerCustomAdvanced",
                noise=noise,
                guider=guider,
                sampler=sampler,
                sigmas=sigmas,
                latent_image=latent,
            )
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    finally:
        comfy.utils.ProgressBar = orig_pbar

    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"[{label}] {steps}-step: {dt:.2f}s ({dt/steps:.2f}s/it) | PeakAlloc={peak_gb:.2f} GB | steps={step_times}", flush=True)
    return out_lat, dt, peak_gb, step_times


def ensure_portrait_cond(mm):
    if os.path.exists(PORTRAIT_COND_CACHE):
        print(f"[Cond] Loading cached portrait conditioning from {PORTRAIT_COND_CACHE}", flush=True)
        cc = torch.load(PORTRAIT_COND_CACHE, map_location="cpu", weights_only=False)
        return cc["cond"], cc["latent"]

    print("[Cond] Encoding new Static Portrait + Crisp Sign Text prompt (1344x768 / 56f)...", flush=True)
    t0 = time.perf_counter()
    (clip,) = call_node(
        "CLIPLoader",
        clip_name="qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        type="minimax",
        device="default",
    )
    (vae,) = call_node("VAELoader", vae_name="minimax_h3_video_vae_fp16.safetensors")
    (avae,) = call_node("VAELoader", vae_name="minimax_h3_audio_vae_fp32.safetensors")
    cond, latent = call_node(
        "MiniMaxH3ReferenceToVideo",
        clip=clip,
        vae=vae,
        audio_vae=avae,
        prompt=PORTRAIT_PROMPT,
        width=WIDTH,
        height=HEIGHT,
        length=FRAMES,
        ref_image_size="match",
    )
    torch.save({"cond": cond, "latent": latent, "prompt": PORTRAIT_PROMPT}, PORTRAIT_COND_CACHE)
    del clip, vae, avae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Cond] Portrait conditioning cached in {time.perf_counter() - t0:.1f}s", flush=True)
    return cond, latent


def decode_and_score_suite(mm, runs_info, ref_key, grid_path, include_zoom=False):
    """Decode all video & audio latents for a suite and compute complete AV metrics."""
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()

    (v_vae,) = call_node("VAELoader", vae_name="minimax_h3_video_vae_fp16.safetensors")
    (a_vae,) = call_node("VAELoader", vae_name="minimax_h3_audio_vae_fp32.safetensors")

    ref_item = next(r for r in runs_info if r["key"] == ref_key)
    ref_vlat, ref_alat = unpack_av_latents(ref_item["out_lat"])

    decoded_vid = {}
    decoded_aud = {}
    with torch.inference_mode():
        for r in runs_info:
            (im,) = call_node("VAEDecode", samples=r["out_lat"], vae=v_vae)
            (au,) = call_node("VAEDecodeAudio", samples=r["out_lat"], vae=a_vae)
            decoded_vid[r["key"]] = im.float().cpu().numpy()
            decoded_aud[r["key"]] = au

    del v_vae, a_vae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()

    ref_vid_np = decoded_vid[ref_key]
    ref_vid_roi = center_crop_50(ref_vid_np)
    ref_aud_dec = decoded_aud[ref_key]

    results = []
    grid_rows = []
    ref_time = ref_item["time_s"]

    for r in runs_info:
        k = r["key"]
        vlat, alat = unpack_av_latents(r["out_lat"])
        vid_np = decoded_vid[k]
        u8 = save_sampled_frames(vid_np, k)
        grid_rows.append((f"{k} | {r['time_s']:.2f}s ({ref_time/r['time_s']:.2f}x)", u8))

        entry = {
            "key": k,
            "label": r["label"],
            "steps": r["steps"],
            "time_s": round(r["time_s"], 3),
            "s_per_it": round(r["time_s"] / r["steps"], 3),
            "speedup_vs_ref": round(ref_time / r["time_s"], 3),
            "peak_alloc_gb": round(r["peak_gb"], 3),
            "step_times": r["step_times"],
        }
        if k == ref_key:
            entry.update({
                "vid_lat_cos": 1.0,
                "aud_lat_cos": 1.0,
                "aud_lat_frame_cos_mean": 1.0,
                "aud_lat_frame_cos_min": 1.0,
                "aud_lat_env_corr": 1.0,
                "aud_logmel_cos": 1.0,
                "aud_logmel_l1": 0.0,
                "aud_rms_env_corr": 1.0,
                "aud_rms_ratio": 1.0,
                "psnr_full": None,
                "ssim_full": 1.0,
                "psnr_roi": None,
                "ssim_roi": 1.0,
            })
        else:
            vcos = F.cosine_similarity(ref_vlat.flatten(), vlat.flatten(), dim=0).item()
            psnr_f, ssim_f = compute_psnr_ssim(ref_vid_np, vid_np)
            psnr_r, ssim_r = compute_psnr_ssim(ref_vid_roi, center_crop_50(vid_np))
            entry["vid_lat_cos"] = round(float(vcos), 4)
            entry["psnr_full"] = round(psnr_f, 2)
            entry["ssim_full"] = round(ssim_f, 4)
            entry["psnr_roi"] = round(psnr_r, 2)
            entry["ssim_roi"] = round(ssim_r, 4)
            if ref_alat is not None and alat is not None:
                am = compute_audio_latent_metrics(ref_alat, alat)
                for ak, av in am.items():
                    entry[ak] = round(av, 4)
            dm = compute_decoded_audio_metrics(ref_aud_dec, decoded_aud[k])
            for dk, dv in dm.items():
                entry[dk] = round(dv, 4) if isinstance(dv, float) else dv
        results.append(entry)

    save_comparison_grid(grid_rows, grid_path, include_zoom=include_zoom)
    return results


def main():
    mm = init_comfy()
    all_results = {"meta": {"width": WIDTH, "height": HEIGHT, "frames": FRAMES, "reserve_vram_gb": 3.5}}

    # Step 0: Ensure Portrait conditioning is ready BEFORE loading DiT
    portrait_cond, portrait_latent = ensure_portrait_cond(mm)
    car_cc = torch.load(CAR_COND_CACHE, map_location="cpu", weights_only=False)
    car_cond, car_latent = car_cc["cond"], car_cc["latent"]

    # =========================================================================
    # PART A: Unified Warm 4-Step Turbo (Dynamic Car, seed=42, NVFP4-HQ)
    # =========================================================================
    print("\n" + "=" * 80)
    print("PART A: UNIFIED WARM 4-STEP TURBO BENCHMARK (NVFP4-HQ, Car, seed=42)")
    print("=" * 80, flush=True)

    (m_base,) = call_node("UNETLoader", unet_name="MiniMax-H3_Ref2VA-NVFP4-HQ.safetensors", weight_dtype="default")
    (m_turbo,) = call_node(
        "LoraLoaderModelOnly",
        model=m_base,
        lora_name="minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
        strength_model=1.0,
    )
    (m_turbo_sparse,) = call_node(
        "BlockSparseAttention",
        model=m_turbo,
        selection={"selection": "sol-attn", "tau": 1.3},
        start_percent=0.0,
        end_percent=1.0,
        dense_blocks="",
        min_tokens=8192,
        extra_tokens=256,
        sink_conditioning="exact_kv_and_rows",
        verbose=False,
    )
    (m_turbo_v1,) = call_node("H3M3PhasePatch", model=m_turbo_sparse, preset="turbo4", start_block=6, end_block=40)
    (m_turbo_v1hq,) = call_node("H3M3PhasePatch", model=m_turbo_sparse, preset="turbo4_hq", start_block=6, end_block=40)
    m_turbo_v2hq = apply_m3_v2_proto(m_turbo_sparse, preset="turbo4_hq", lambda_struct=0.35, tile_align=128)

    # 1-step warmup to ensure identical warm GPU thermal & memory state across all runs
    print("[Warmup] 1-step NVFP4-HQ Turbo warmup...", flush=True)
    _ = run_sampling_timed(m_turbo, car_cond, car_latent, steps=1, seed=42, label="Warmup-4step")

    part_a_runs = []
    for key, label, mdl in [
        ("car4_dense", "NVFP4-HQ Turbo4 Dense (Warm Ref)", m_turbo),
        ("car4_v1_turbo4", "NVFP4-HQ + Sparse + M3-v1 (turbo4: 75->45%)", m_turbo_v1),
        ("car4_v1_turbo4hq", "NVFP4-HQ + Sparse + M3-v1 (turbo4_hq: 70->45->0%)", m_turbo_v1hq),
        ("car4_v2_turbo4hq", "NVFP4-HQ + Sparse + M3-v2-proto (Laplacian+MidRoPE+128Tile)", m_turbo_v2hq),
    ]:
        out_lat, dt, pk, st = run_sampling_timed(mdl, car_cond, car_latent, steps=4, seed=42, label=key)
        part_a_runs.append({"key": key, "label": label, "steps": 4, "out_lat": out_lat, "time_s": dt, "peak_gb": pk, "step_times": st})

    del m_turbo, m_turbo_sparse, m_turbo_v1, m_turbo_v1hq, m_turbo_v2hq, m_base
    all_results["part_a_car4_nvfp4"] = decode_and_score_suite(
        mm, part_a_runs, ref_key="car4_dense",
        grid_path=os.path.join(OUT_DIR, "audit_car_4step_compare.png"),
        include_zoom=False,
    )
    del part_a_runs

    # =========================================================================
    # PART B: 20-Step Native No-LoRA (Static Talking Portrait + Crisp Text, seed=108)
    # =========================================================================
    print("\n" + "=" * 80)
    print("PART B: 20-STEP STATIC TALKING PORTRAIT + CRISP TEXT (NVFP4-HQ, seed=108)")
    print("=" * 80, flush=True)

    (m20_dense,) = call_node("UNETLoader", unet_name="MiniMax-H3_Ref2VA-NVFP4-HQ.safetensors", weight_dtype="default")
    (m20_sparse,) = call_node(
        "BlockSparseAttention",
        model=m20_dense,
        selection={"selection": "sol-attn", "tau": 1.3},
        start_percent=0.2,
        end_percent=1.0,
        dense_blocks="",
        min_tokens=8192,
        extra_tokens=256,
        sink_conditioning="exact_kv_and_rows",
        verbose=False,
    )
    (m20_v1,) = call_node("H3M3PhasePatch", model=m20_sparse, preset="phase20", start_block=6, end_block=40)
    m20_v2 = apply_m3_v2_proto(m20_sparse, preset="phase20", lambda_struct=0.35, tile_align=128)

    print("[Warmup] 1-step NVFP4-HQ 20-step warmup...", flush=True)
    _ = run_sampling_timed(m20_dense, portrait_cond, portrait_latent, steps=1, seed=108, label="Warmup-20step")

    part_b_runs = []
    for key, label, mdl in [
        ("portrait20_dense", "NVFP4-HQ 20-Step Dense (Warm Ref)", m20_dense),
        ("portrait20_v1", "NVFP4-HQ + Sparse + M3-v1 (phase20 cosine-only)", m20_v1),
        ("portrait20_v2", "NVFP4-HQ + Sparse + M3-v2-proto (Laplacian+MidRoPE+128Tile)", m20_v2),
    ]:
        out_lat, dt, pk, st = run_sampling_timed(mdl, portrait_cond, portrait_latent, steps=20, seed=108, label=key)
        part_b_runs.append({"key": key, "label": label, "steps": 20, "out_lat": out_lat, "time_s": dt, "peak_gb": pk, "step_times": st})

    del m20_dense, m20_sparse, m20_v1, m20_v2
    all_results["part_b_portrait20_nvfp4"] = decode_and_score_suite(
        mm, part_b_runs, ref_key="portrait20_dense",
        grid_path=os.path.join(OUT_DIR, "audit_portrait_text_20step.png"),
        include_zoom=True,
    )
    del part_b_runs

    out_json = os.path.join(OUT_DIR, "audit_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n[DONE] Saved full results -> {out_json}", flush=True)
    print(json.dumps(all_results, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
