# ComfyUI-H3-M3Phase

> *Primarily developed & authored by **Gemini Neon** ｜ 本项目与白皮书主要由 **Gemini Neon** 研发产出*

**Phase-Adaptive Motion-Gated Temporal Token Merging (`M3-Phase`) + Optional 20-Step `TaylorSeer` Velocity Extrapolation for MiniMax H3 in ComfyUI.**  
面向 **MiniMax H3** 的免训练加速插件：分阶段运动门控时序 Token 合并（`M3-Phase`）+ 可选 20 步阻尼一阶速度外推（`TaylorSeer`），支持与原生 `BlockSparseAttention`（`sol-attn` / `sla`）正交叠加。

> **Honest Attribution at a Glance / 归因口径透明声明**：
> - **This plugin's pure net speedup (same weights & attention backend)**:
>   - `M3-Phase` alone: **`1.24×`** over `Sage2++ Dense` (`269.52s → 216.53s` on 124f; `85.60s → 70.05s` = `1.22×` on 56f), and **`1.31×`** pure net speedup **on top of** `BlockSparseAttention (sol-attn)` (`187.76s → 143.15s` on 124f).
>   - `M3-Phase + TaylorSeer-4` (`phase20_taylor4`): **`1.66×`** pure net speedup **on top of** `BlockSparseAttention` on 124f (`187.76s → 112.89s`, saving **74.9s**), and **`1.51×`** over `Sage2++ Dense` on 56f (`85.60s → 56.74s`).
> - **Full-stack end-to-end speedup (combining `NVFP4-HQ` + `SageAttention 2++` + `BlockSparseAttention` + `M3-Phase` + `TaylorSeer-4` + `--reserve-vram`)**:
>   - 56f (2.33s) 768p / 20 steps: **`45.39s`** (`3.06×` vs `NVFP4-HQ SDPA Dense 138.89s`; `3.38×` vs `INT8 Baseline 153.63s`).
>   - 124f (5.17s) 768p / 20 steps: **`112.89s`** (`2.39×` vs `NVFP4-HQ Sage2++ Dense 269.52s`).

> 📄 **Technical Whitepaper / 深度技术白皮书**：[docs/H3_M3Phase_TechReport.md](docs/H3_M3Phase_TechReport.md)（包含五代探索实录、RTX 5070 Ti 16 GB WDDM 显存悬崖破案、32 kHz 音频 + 官方 LPIPS 多场景验收、完整 124 帧消融与竞品机制对比）。

---

## Visual Quality Verification / 肉眼 1:1 视觉对比验收

Pixel-level metrics like SSIM drop rapidly on diffusion models whenever camera speed or blink timing shifts by even a few pixels over 5 seconds—so judge directly from 1:1 native crops:

### 1. Short Video: 56 Frames (2.33s, 1344×768, 20 steps, Talking Portrait + Text Sign `seed=108`)
![56-frame Talking Portrait + Text 1:1 Comparison](docs/h3_sage2_20step.png)
*Rows (top → bottom): (1) `SDPA NVFP4 Dense` (`138.89s`) ｜ (2) `Sage2++ Dense` (`85.60s`) ｜ (3) `Sage2++ + M3` (`70.05s`) ｜ (4) `Sage2++ + M3 + Taylor4` (`56.74s`) ｜ (5) `Sage2++ + Sparse(0.2) + M3` (`54.80s`) ｜ (6) **`Sage2++ + Sparse(0.2) + M3 + Taylor4` (`45.39s`, `SSIM=0.7630`, `AudCos=0.9546`)**. Rightmost column = 1:1 native crop. `'MINIMAX H3 STUDIO 2026'` stays 100% crisp with zero misspellings.*

### 2. Medium-Long Video: 124 Frames (5.17s, 1344×768, 20 steps, Continuous Dolly-In Cafe + Latte Art + Text `seed=2026`)
![124-frame 5.17s Cafe Latte Art Storyboard + 1:1 Crop](docs/h3_long124f_20step.png)
*Rows (top → bottom): (1) `Sage2++ Dense` (`269.52s`) ｜ (2) `Sage2++ + Sparse(0.2) + M3` (`143.15s`) ｜ (3) **`Sage2++ + Sparse(0.2) + M3 + Taylor4` (`112.89s`, `1.66×` net over Sparse-Only, `AudCos=0.9654`, `TempDiff=0.0199`)** ｜ (4) `Cas4` experimental ablation (`109.58s`, not recommended). Columns = frames `0 / 40 / 80 / 123` + 1:1 crop of hands/pitcher/apron at frame 60. Despite pixel SSIM `0.4960` from subtle 5s dolly-in trajectory offset, chalkboard `'ROAST 2026'`, pouring milk stream, steam, and denim stitching remain razor sharp.*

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

- **Training-Free Temporal Token Merging (`M3-Phase`)**：在 DiT 中间层（默认 `blocks 6..40`）按相邻潜帧余弦相似度挑出最静态的 patch 对合并，保护前 6 层语义结构、后 9 层高频细节，以及 100% 物理豁免文本与 32 kHz 音频 Token。
- **Exact Residual Restore / 精确残差恢复**：合并时缓存半差残差 `0.5 * (x_b - x_a)`，在 `end_block` 还原 `m_out ∓ diff_half`，保持静态背景与边缘锐度。
- **Motion Safety Valve (`min_cosine_sim`) / 动态安全阀**：可选最低余弦相似度底线，避免在剧烈运镜或全场高动态镜头下强行凑满合并配额。
- **Optional 20+ Step `TaylorSeer` Velocity Extrapolation**：内置阻尼一阶速度外推（`phase20_taylor4` 预设 / `conservative_3` / `balanced_4`），仅在中段平滑区隔步跳过 3–4 步，**`total_steps < 12` 时自动安全禁用**（保护 4/8 步 Turbo），CFG 跨分支隔离、双流音视频同步外推。
- **Clean `ModelPatcher` Lifecycle / 无泄漏挂载**：使用 `model.clone()` + `WrappersMP.DIFFUSION_MODEL` + `CallbacksMP.ON_CLEANUP`，不原地修改权重，异常中断自动清理显存，重复挂载幂等覆盖。
- **Order-Independent Sparse Stacking / 与稀疏注意力无缝叠加**：无论 `BlockSparseAttention (sol-attn / sla)` 接在 `H3M3PhasePatch` 之前还是之后，均自动在合并后序列上运行并更新 `LayoutProxy` sink 边界。

---

## Verified Benchmarks & Clean Ablations (RTX 5070 Ti 16GB, 1344×768 / 20 steps, No LoRA)

### A. Medium-Long Video: 124 Frames (5.17s @ 24fps, $S = 37,804$, `--reserve-vram 5.5`) — Complete Clean Ablation

All 5 rows run on the exact same **`NVFP4-HQ + SageAttention 2++`** base stack (`seed=2026`):

| Configuration | 20-Step Time | Per-Step Avg | Speedup vs Sage2++ Dense | **Net Plugin Speedup (vs same base)** | PSNR / SSIM / ROI SSIM | 5.17s AudCos / TempDiff |
|---|---:|---:|---:|---:|---:|---:|
| `Sage2++ Dense` (Base Ref) | `269.52s` | `13.48s/it` | `1.00×` | `1.00×` | `∞ / 1.0000 / 1.0000` | `1.0000 / 0.0201` |
| `Sage2++ + M3-Phase20` *(no Sparse)* | `216.53s` | `10.83s/it` | `1.24×` | **`1.24×`** *(vs Dense)* | `14.97 / 0.5018 / 0.3816` | `- / 0.0192` |
| `Sage2++ + Sparse-Only` *(no M3)* | `187.76s` | `9.39s/it` | `1.44×` | `1.00×` *(Sparse Ref)* | `19.77 / 0.6612 / 0.5645` | `- / 0.0199` |
| `Sage2++ + Sparse + M3-Phase20` | `143.15s` | `7.16s/it` | `1.88×` | **`1.31×`** *(vs Sparse-Only)* | `14.98 / 0.4723 / 0.3745` | `0.9675 / 0.0200` |
| **`Sage2++ + Sparse + M3 + Taylor4`** | **`112.89s`** | **`5.64s/it`** | **`2.39×`** | **`1.66×`** *(vs Sparse-Only)* | **`15.13 / 0.4960 / 0.3797`** | **`0.9654 / 0.0199`** |

> Notice the **super-multiplicative synergy**: `M3-Only (1.24×) × Sparse-Only (1.44×) = 1.79×`, while measured `Sparse + M3` hits **`1.88×`** (`1.31×` pure net speedup on top of `Sparse-Only`), and adding `TaylorSeer-4` pushes net plugin speedup on top of `Sparse-Only` to **`1.66×` (`-74.9s`)** with higher SSIM (`0.4960` vs `0.4723`)!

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

| Preset | Early Phase | Mid Phase | Final Polish | TaylorSeer | Recommended Use |
|---|---|---|---|---|---|
| `phase20` | `< 50%`: `70%` | `50%–75%`: `45%` | `≥ 75%`: `0%` | `off` | 20-step no-LoRA (highest fidelity) |
| **`phase20_taylor4`** | `< 50%`: `70%` | `50%–75%`: `45%` | `≥ 75%`: `0%` | **`balanced_4`** | **20-step recommended (`1.66×` net over Sparse-Only on 124f; auto-off if steps `< 12`)** |
| `phase8` | `< 50%`: `70%` | `50%–75%`: `45%` | `≥ 75%`: `0%` | `off` | 8-step turbo LoRA |
| `turbo4` | `< 50%`: `75%` | `50%–100%`: `45%` | — | `off` | 4-step turbo LoRA max speed (`13.92s`) |
| `turbo4_hq` | `< 50%`: `70%` | `50%–75%`: `45%` | `≥ 75%`: `0%` | `off` | 4-step turbo LoRA best quality (`14.33s`, `PSNR +2.8 dB`) |
| `off` | `0%` | `0%` | `0%` | `off` | Bypass / remove upstream M3-Phase patch |

Optional parameters:
- `start_block` (`6`), `end_block` (`40`), `verbose` (`False`)
- `taylor_mode` (`auto` / `off` / `conservative_3` / `balanced_4`): override TaylorSeer step skipping.
- `min_cosine_sim` (default `-1.0` = disabled): motion safety valve clamping merges so dissimilar high-motion pairs are never force-merged. **Empirical calibration note**: at noisy `block 6` during Flow Matching (`124f` cafe scene), adjacent-frame cosine similarity quantiles sit around `p10 = 0.09–0.21`, `p30 = 0.17–0.28`, `p50 = 0.22–0.33`, `p90 = 0.35–0.45`. Use `0.15–0.25` when protecting extreme fast-camera scenes (do **not** set `0.85`, which exceeds noisy-space cosine values).

### `MiniMax H3 M3-Phase Patch (Advanced)` (`H3M3PhaseAdvanced`)
Exposes all ratios, phase cutoffs, `start_block`, `end_block`, `min_video_tokens`, `min_cosine_sim`, `preserve_residual`, `taylor_mode`, `taylor_damp`, and `verbose`.

---

## Known Boundaries & Honest Caveats / 适用边界与已知限制

- **Trajectory drift vs. perceptual quality**: Because merging alters mid-block attention context, exact pixel-for-pixel reproduction of the dense seed is not guaranteed (especially on 5s+ camera dolly-ins where SSIM drops to `~0.50` even while visual sharpness, text spelling, and audio sync remain intact). If strict pixel-faithful reproduction to a reference seed is required, use `Sparse-Only` or `Sage2++ Dense`.
- **Upstream ComfyUI coupling**: Depends on MiniMax H3's `PackedLayout` (`layout.segments`, `layout.signature`) and `WrappersMP.DIFFUSION_MODEL` / `patches_replace["dit"]` interfaces; not compatible with `BlockSparseAttention`'s `vsa` mode (requires intact 3D cube grid).
- **Hardware coverage**: Verified extensively on RTX 5070 Ti 16 GB (Windows WDDM, PyTorch 2.14+cu130, ComfyUI 0.39.0). Community reports on RTX 4090 / 5090 / Linux are welcome!

---

## Running Tests / 运行单元测试

No weights or GPU required (15 unit tests covering merge/unmerge identity, `min_cosine_sim` safety valve, `TaylorSeer` dual-stream CFG extrapolation, `< 12` step guard, and both `BlockSparseAttention` wiring orders):
```bash
python -m unittest discover -s tests -v
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.