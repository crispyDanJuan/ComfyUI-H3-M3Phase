# ComfyUI-H3-M3Phase

> *Primarily developed & authored by **Gemini Neon** ｜ 本项目与白皮书主要由 **Gemini Neon** 研发产出*

**Training-Free Acceleration Suite for MiniMax H3 in ComfyUI: Zero-Coupling Curvature-Gated Extrapolation (`CurvTaylorV2` / `Seed-Lock`) + Phase-Adaptive Motion-Gated Temporal Token Merging (`M3-Phase`).**  
面向 **MiniMax H3** 的免训练加速插件：支持 **零耦合曲率门控外推（`CurvTaylorV2` / `seed_lock_curv` 保种子模式）**、**分阶段运动门控时序 Token 合并（`M3-Phase`）** 以及两者叠加以实现极限吞吐（`max_speed_curv`），支持与原生 `BlockSparseAttention`（`sol-attn` / `sla`，其中 `seed_lock_curv` 亦兼容 `vsa`）正交叠加。

> **Honest Attribution at a Glance / 归因口径透明声明**：
> - **This plugin's pure net speedup (same weights & attention backend, 124f / 5.17s 768p 20-step)**:
>   - **`seed_lock_curv` (`CurvTaylorV2`, ZERO token merging, ZERO internal coupling)**: **`1.43×`** pure net speedup **on top of** `BlockSparseAttention` (`187.76s → 131.71s`, saving **56.1s**) while **locking onto the reference seed** (`PSNR 19.53 dB`, `SSIM 0.6412` vs `Sparse-Only 19.77 dB / 0.6612`; high-motion car `PSNR 25.80 dB`, 32 kHz audio `Log-Mel Cos 0.984`).
>   - **`M3-Phase` alone**: **`1.24×`** over `Sage2++ Dense` (`269.52s → 216.53s` on 124f; `85.60s → 70.05s` = `1.22×` on 56f), and **`1.31×`** pure net speedup **on top of** `BlockSparseAttention` (`187.76s → 143.15s` on 124f).
>   - **`max_speed_curv` (`M3-Phase + CurvTaylorV2`)**: **`1.75×`** pure net speedup **on top of** `BlockSparseAttention` on 124f (`187.76s → 107.57s`, saving **80.2s**; **`2.51×`** vs `Sage2++ Dense 269.52s`).
>   - **`phase20_taylor4` (`M3-Phase + fixed TaylorSeer-4`)**: **`1.66×`** pure net speedup on 124f (`187.76s → 112.89s`), and **`45.39s`** on 56f (`3.06×` vs `NVFP4-HQ SDPA Dense 138.89s`; `3.38×` vs `INT8 Baseline 153.63s`).

> 📄 **Technical Whitepaper / 深度技术白皮书**：[docs/H3_M3Phase_TechReport.md](docs/H3_M3Phase_TechReport.md)（包含 Gen 1–6 全程实验实录、`CurvTaylorV2` 双路线突破与三盲点全模态审计、Hadamard NVFP4/INT8 量化证伪、RTX 5070 Ti 16 GB WDDM 显存悬崖破案与完整 124 帧消融）。

---

## Visual Quality Verification / 肉眼 1:1 视觉对比验收

Pixel-level metrics like SSIM drop rapidly on diffusion models whenever camera speed or blink timing shifts by even a few pixels over 5 seconds—so judge directly from 1:1 native crops:

### 1. Short Video: 56 Frames (2.33s, 1344×768, 20 steps, Talking Portrait + Text Sign `seed=108`)
![56-frame Talking Portrait + Text 1:1 Comparison](docs/h3_sage2_20step.png)
*Rows (top → bottom): (1) `SDPA NVFP4 Dense` (`138.89s`) ｜ (2) `Sage2++ Dense` (`85.60s`) ｜ (3) `Sage2++ + M3` (`70.05s`) ｜ (4) `Sage2++ + M3 + Taylor4` (`56.74s`) ｜ (5) `Sage2++ + Sparse(0.2) + M3` (`54.80s`) ｜ (6) **`Sage2++ + Sparse(0.2) + M3 + Taylor4` (`45.39s`, `SSIM=0.7630`, `AudCos=0.9546`)**. Rightmost column = 1:1 native crop. `'MINIMAX H3 STUDIO 2026'` stays 100% crisp with zero misspellings.*

### 2. Medium-Long Video (Two Routes): 124 Frames (5.17s, 1344×768, 20 steps, Cafe Latte Art `seed=2026`)
![124-frame Two-Route Comparison: Dense Ref vs Seed-Lock E2 vs Max-Speed E3](docs/h3_two_routes_124f.png)
*Rows (top → bottom): (1) `Sage2++ Dense Ref` (`269.52s`) ｜ (2) **`Seed-Lock Route (E2: Sparse + CurvTaylorV2, zero M3)` (`131.71s`, `1.43×` net over Sparse-Only, `PSNR 19.53 dB`, `SSIM 0.6412` — virtually locked to the exact barista pose, face, pitcher, and framing!)** ｜ (3) **`Max-Speed Route (E3: Sparse + M3 + CurvTaylorV2)` (`107.57s`, `2.51×` vs Dense / `1.75×` net over Sparse-Only)**.*

### 3. High-Dynamic Stress Audit: 56 Frames Drifting Car (`seed=42`) — Video + 32 kHz Audio
![56-frame High-Dynamic Drifting Car 1:1 Audit](docs/h3_audit_car_1to1.png)
*Rows (top → bottom): (1) `Sparse-Only Ref` (`69.34s`) ｜ (2) **`CurvTaylorV2 (E2)` (`50.65s`, `1.37×` net, `PSNR 25.80 dB`, `SSIM 0.8560`, `ROI 0.8220`, `32kHz LogMel Cos 0.9840`, `RMS r 0.9672`)**. Rightmost column = 1:1 native pixel crop.*

*(Also see [docs/h3_long124f_20step.png](docs/h3_long124f_20step.png) for the `M3 + Taylor4 (112.89s)` vs `Cas4` 124f storyboard.)*

---

## Installation / 安装

Clone this repository into your `ComfyUI/custom_nodes/` directory and restart ComfyUI:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/crispyDanJuan/ComfyUI-H3-M3Phase.git
```

No extra Python dependencies beyond standard ComfyUI + PyTorch are required.

---

## Key Features / 核心特性

- **Zero-Coupling Curvature-Gated Extrapolation (`CurvTaylorV2` / `seed_lock_curv`)**：仅封装 `diffusion_model` 外层速度输出 `[v_vid, v_aud]`，**完全不耦合** MiniMax H3 内部 `PackedLayout` / `blocks` / `rope_freqs`（天然兼容 `vsa` 与 ComfyUI 上游重构）。实时监测视频速度曲率 $\kappa_{\text{vid}}$：中段曲率平缓时单跳（`curv_v2_safe` 设 $\kappa_{\text{vid}} \le 12.0$ 且 `prog ≥ 0.45` 保护 Step 8–9 文字笔画），尾段超平坦区（$\kappa_{\text{vid}} \le 3.5$）允许连跳两步；按 `(branch, sigma)` 去重，兼容 CFG 与高阶多阶段采样器；`total_steps < 12` 自动禁用。
- **Training-Free Temporal Token Merging (`M3-Phase`)**：在 DiT 中间层（默认 `blocks 6..40`）按相邻潜帧余弦相似度挑出最静态的 patch 对合并，保护前 6 层语义结构、后 9 层高频细节，以及 100% 物理豁免文本与 32 kHz 音频 Token；适用于 **4/8 步 Turbo LoRA** 或与 `CurvTaylorV2` 叠加冲刺极限速度（`max_speed_curv`）。
- **Exact Residual Restore / 精确残差恢复**：合并时缓存半差残差 `0.5 * (x_b - x_a)`，在 `end_block` 还原 `m_out ∓ diff_half`，保持静态背景与边缘锐度。
- **Motion Safety Valve (`min_cosine_sim`) / 动态安全阀**：可选最低余弦相似度底线，避免在剧烈运镜或全场高动态镜头下强行凑满合并配额。
- **Clean `ModelPatcher` Lifecycle / 无泄漏挂载**：使用 `model.clone()` + `WrappersMP.DIFFUSION_MODEL` + `CallbacksMP.ON_CLEANUP`，不原地修改权重，异常中断自动清理显存，重复挂载幂等覆盖。
- **Order-Independent Sparse Stacking / 与稀疏注意力无缝叠加**：无论 `BlockSparseAttention (sol-attn / sla)` 接在 `H3M3PhasePatch` 之前还是之后，均自动在合并后序列上运行并更新 `LayoutProxy` sink 边界。

---

## Verified Benchmarks & Clean Ablations (RTX 5070 Ti 16GB, 1344×768 / 20 steps, No LoRA)

### A. Medium-Long Video: 124 Frames (5.17s @ 24fps, $S = 37,804$, `--reserve-vram 5.5`) — Complete Clean Ablation

All rows run on the exact same **`NVFP4-HQ + SageAttention 2++`** base stack (`seed=2026`):

| Configuration | 20-Step Time | Per-Step Avg | Speedup vs Sage2++ Dense | **Net Plugin Speedup (vs same base)** | PSNR / SSIM / ROI SSIM | Notes |
|---|---:|---:|---:|---:|---:|---|
| `Sage2++ Dense` (Base Ref) | `269.52s` | `13.48s/it` | `1.00×` | `1.00×` | `∞ / 1.0000 / 1.0000` | Reference |
| `Sage2++ + M3-Phase20` *(no Sparse)* | `216.53s` | `10.83s/it` | `1.24×` | **`1.24×`** *(vs Dense)* | `14.97 / 0.5018 / 0.3816` | Pure M3 ablation |
| `Sage2++ + Sparse-Only` *(no M3)* | `187.76s` | `9.39s/it` | `1.44×` | `1.00×` *(Sparse Ref)* | `19.77 / 0.6612 / 0.5645` | Native Sparse ref |
| `Sage2++ + Sparse + M3-Phase20` | `143.15s` | `7.16s/it` | `1.88×` | **`1.31×`** *(vs Sparse-Only)* | `14.98 / 0.4723 / 0.3745` | `AudCos 0.9675` |
| **`Sage2++ + Sparse + CurvTaylorV2` (`E2`, Zero M3)** | **`131.71s`** | **`6.59s/it`** | **`2.05×`** | **`1.43×`** *(vs Sparse-Only)* | **`19.53 / 0.6412 / 0.5444`** | **🏆 Seed-Locked, zero coupling, `vsa`-safe** |
| `Sage2++ + Sparse + M3 + Taylor4` (`v1.0`) | `112.89s` | `5.64s/it` | `2.39×` | **`1.66×`** *(vs Sparse-Only)* | `15.13 / 0.4960 / 0.3797` | `AudCos 0.9654` |
| **`Sage2++ + Sparse + M3 + CurvTaylorV2` (`E3`)** | **`107.57s`** | **`5.38s/it`** | **`2.51×`** | **`1.75×`** *(vs Sparse-Only)* | *M3 drift level* | **🚀 Max-Speed record (`-80.2s`)** |

> **Pareto Insight**: For 20-step videos where you want to **preserve the exact seed composition**, `CurvTaylorV2` alone (`E2`, `131.71s`, `PSNR 19.53 dB / SSIM 0.6412`) strictly dominates `Sparse + M3` (`143.15s`, `14.98 dB / 0.4723`) on both speed and fidelity—with zero internal layout coupling! Stacking both (`E3`, `107.57s`) achieves maximum throughput. On 4/8-step Turbo LoRA, `M3-Phase` (`turbo4_hq` / `phase8`) remains the dedicated accelerator.

### B. Short Video: 56 Frames (2.33s @ 24fps, $S = 17,357$, `--reserve-vram 3.5`, Portrait+Text `seed=108`)

| Configuration | 20-Step Time | Per-Step Avg | **Net Speedup (vs same attention)** | Full-Stack vs SDPA NVFP4 / INT8 | PSNR / SSIM / ROI | 32kHz AudCos / RMS r |
|---|---:|---:|---:|---:|---:|---:|
| `SDPA + NVFP4-HQ Dense` *(Ref)* | `138.89s` | `6.95s/it` | `1.00×` | `1.00× / 1.11×` | `∞ / 1.0000 / 1.0000` | - |
| `SDPA + NVFP4-HQ + M3-Phase20` *(Car)* | `117.57s` | `5.88s/it` | **`1.27×`** *(vs 149.07s Car)* | `1.27× / 1.31×` | `18.86 / 0.7489 / -` | - |
| `SDPA + NVFP4-HQ + Sparse + M3` | `61.67s` | `3.08s/it` | - | `2.25× / 2.49×` | `16.94 / 0.7574 / 0.5827` | `0.9481 / 0.9155` |
| `Sage2++ + NVFP4-HQ Dense` *(Ref)* | `85.60s` | `4.28s/it` | `1.00×` | `1.62× / 1.79×` | `16.46 / 0.7391 / 0.6594` | `1.0000 / 1.0000` |
| `Sage2++ + M3-Phase20` *(no Sparse)* | `70.05s` | `3.50s/it` | **`1.22×`** *(vs Sage2 Dense)* | `1.98× / 2.19×` | `16.53 / 0.7554 / 0.5822` | `0.9706 / 0.9518` |
| `Sage2++ + M3 + Taylor4` *(no Sparse)* | `56.74s` | `2.84s/it` | **`1.51×`** *(vs Sage2 Dense)* | `2.45× / 2.71×` | `16.62 / 0.7609 / 0.5850` | `0.9602 / 0.8939` |
| `Sage2++ + Sparse(0.2) + M3` | `54.80s` | `2.74s/it` | `1.56×` *(vs Sage2 Dense)* | `2.53× / 2.80×` | `16.46 / 0.7622 / 0.5881` | `0.9555 / 0.9390` |
| **`Sage2++ + Sparse(0.2) + M3 + Taylor4`** | **`45.39s`** | **`2.27s/it`** | **`1.89×`** *(vs Sage2 Dense)* | **`3.06× / 3.38×`** | **`16.46 / 0.7630 / 0.5928`** | **`0.9546 / 0.9131`** |

*(4-step Turbo LoRA unified-warm results on `NVFP4-HQ`: `31.12s Dense → 14.33s` (`2.17×`, `PSNR 24.21 dB`, `LPIPS 0.2350`, `AudLogMel 0.9845`) with `turbo4_hq`; `13.92s` (`2.24×`) with `turbo4`.)*

![MiniMax H3 Speedup vs Quality Pareto & WDDM Cliff](docs/h3_speed_quality_pareto.png)

---

## Critical RTX 5070 Ti / 16GB Windows Tips / 16GB 显存必看调优

### 1. Launch ComfyUI with `--use-sage-attention --reserve-vram 3.5` (or `5.5` for 5s+ videos)
On 16GB Windows GPUs (WDDM), `MiniMax-H3_Ref2VA-NVFP4-HQ.safetensors` (`~14.44 GB` resident) + `sol-attn` scratch buffers exceeds physical VRAM without headroom, triggering **WDDM shared memory paging** (`16.8+ GB`) and degrading 20-step speed from **`65.4s`** down to **`168s–324s`**! Adding `--use-sage-attention` (`SageAttention 2++ 2.2.0`) further cuts the first 5 dense steps (`4.95s → 3.01s/it`) while keeping `sol-attn start_percent = 0.20` intact so on-screen text never misspells.

```bat
:: 56-frame (2.33s) 768p (PeakAlloc ~2.4 GB)
.\python_embeded\python.exe -s ComfyUI\main.py --windows-standalone-build --use-sage-attention --reserve-vram 3.5

:: 124-frame (5.17s) 768p (PeakAlloc ~5.1 GB)
.\python_embeded\python.exe -s ComfyUI\main.py --windows-standalone-build --use-sage-attention --reserve-vram 5.5
```

### 2. Set `BlockSparseAttention.min_tokens = 8192` When Stacking
At `1344×768 / 56 frames`, the packed sequence starts at `~17,357` tokens. During early 70% M3-Phase merging, the active sequence drops to `~11,712` tokens, which is **below** `BlockSparseAttention`'s default `min_tokens = 12288`. Lowering `min_tokens` to `8192` keeps `sol-attn` active on the merged steps.

---

## Nodes & Presets / 节点与预设

### `MiniMax H3 M3-Phase Patch` (`H3M3PhasePatch`)
Drop-in node placed between `UNETLoader` / `BlockSparseAttention` and `BasicGuider` / `BasicScheduler`.

| Preset | Token Merging | Extrapolation | Recommended Use |
|---|---|---|---|
| **`seed_lock_curv`** *(Default)* | `0%` *(Zero Coupling)* | **`curv_v2_safe`** ($\kappa \le 12.0$, tail double-skip $\le 3.5$) | **🏆 20-step Seed-Lock default (`1.43×` net over Sparse, `SSIM 0.64`, `vsa`-safe, text-safe)** |
| **`max_speed_curv`** | `70% → 45% → 0%` | **`curv_v2_fast`** ($\kappa \le 19.5$, tail double-skip $\le 3.5$) | **🚀 20-step Max Speed (`124f ~108s / 2.51×`, `1.75×` net over Sparse)** |
| `phase20_taylor4` | `70% → 45% → 0%` | `balanced_4` (fixed `{7,9,12,14}`) | 20-step fixed-schedule combo (`124f 112.89s`, `56f 45.39s`) |
| `phase20` | `70% → 45% → 0%` | `off` | 20-step M3-Phase only |
| `phase8` | `70% → 45% → 0%` | `off` | 8-step turbo LoRA |
| `turbo4` | `75% → 45%` | `off` | 4-step turbo LoRA max speed (`13.92s`) |
| `turbo4_hq` | `70% → 45% → 0%` | `off` | 4-step turbo LoRA best quality (`14.33s`, `PSNR +2.8 dB`) |
| `off` | `0%` | `off` | Bypass / remove upstream patch |

Optional parameters:
- `start_block` (`6`), `end_block` (`40`), `verbose` (`False`)
- `taylor_mode` (`auto` / `off` / `curv_v2_safe` / `curv_v2_fast` / `conservative_3` / `balanced_4`): override velocity extrapolation mode.
- `min_cosine_sim` (default `-1.0` = disabled): motion safety valve clamping merges so dissimilar high-motion pairs are never force-merged. **Empirical calibration note**: at noisy `block 6` during Flow Matching (`124f` cafe scene), adjacent-frame cosine similarity quantiles sit around `p10 = 0.09–0.21`, `p30 = 0.17–0.28`, `p50 = 0.22–0.33`, `p90 = 0.35–0.45`. Use `0.15–0.25` when protecting extreme fast-camera scenes (do **not** set `0.85`, which exceeds noisy-space cosine values).

### `MiniMax H3 M3-Phase Patch (Advanced)` (`H3M3PhaseAdvanced`)
Exposes all ratios, phase cutoffs, `start_block`, `end_block`, `min_video_tokens`, `min_cosine_sim`, `preserve_residual`, `taylor_mode`, `taylor_damp`, `curv_thresh`, `curv_double_tail_thresh`, and `verbose`.

---

## Known Boundaries & Honest Caveats / 适用边界与已知限制

- **Choosing between `seed_lock_curv` and M3 presets**: `seed_lock_curv` (`CurvTaylorV2`) has **zero internal coupling** (compatible with `vsa` and upstream refactors) and stays tightly locked to the reference seed (`SSIM 0.6412` on 124f, `0.856–0.930` on 56f), but requires `≥ 12` sampling steps. M3-Phase token merging (`max_speed_curv` / `phase20` / `turbo4_hq`) works on 4/8-step Turbo and pushes 20-step speed further (`107.57s`), at the cost of coupling to H3's `PackedLayout` (incompatible with `vsa`) and mild seed drift.
- **Hardware coverage**: Verified extensively on RTX 5070 Ti 16 GB (Windows WDDM, PyTorch 2.14+cu130, ComfyUI 0.39.0). Community reports on RTX 4090 / 5090 / Linux are welcome!

---

## Running Tests / 运行单元测试

No weights or GPU required (18 unit tests covering merge/unmerge identity, `min_cosine_sim` safety valve, `CurvTaylorV2` zero-coupling & curvature gating & multi-stage sigma deduplication, `TaylorSeer` dual-stream CFG extrapolation, `< 12` step guard, and both `BlockSparseAttention` wiring orders):
```bash
python -m unittest discover -s tests -v
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.