# ComfyUI-H3-M3Phase

> *Primarily developed & authored by **Gemini Neon** ｜ 本项目与白皮书主要由 **Gemini Neon** 研发产出*

**Phase-Adaptive Motion-Gated Temporal Token Merging (`M3-Phase`) for MiniMax H3 in ComfyUI.**  
面向 **MiniMax H3** 的分阶段运动门控时序 Token 合并加速插件（零训练、即插即用、支持与 `BlockSparseAttention` 叠加）。

> 📄 **Technical Whitepaper / 深度技术白皮书**：[docs/H3_M3Phase_TechReport.md](docs/H3_M3Phase_TechReport.md)（包含四代探索实录、RTX 5070 Ti 16 GB WDDM 显存悬崖破案、32 kHz 音频 + 官方 LPIPS 多场景验收、竞品对比矩阵与 `v2` 工程蓝图）。

![MiniMax H3 Speedup vs Quality Pareto & WDDM Cliff](docs/h3_speed_quality_pareto.png)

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

- **Training-Free Speedup / 免训练加速**：在 DiT 中间层（默认 `blocks 6..40`）按相邻帧余弦相似度挑出最静态的 patch 对合并，保护前 6 层语义结构与后 9 层高频细节。
- **Exact Residual Restore / 精确残差恢复**：合并时缓存半差残差 `0.5 * (x_b - x_a)`，在 `end_block` 还原 `m_out ∓ diff_half`，保持运动边缘与时间一致性。
- **Phase-Adaptive Schedule / 分阶段退火**：基于 ComfyUI `sample_sigmas` 自动对齐任意步数（20 / 8 / 4 / 自定义），前段高比例合并、中段适度合并、末段全 Token 精修；兼容 CFG 与多阶采样器。
- **Clean `ModelPatcher` Lifecycle / 无泄漏挂载**：使用 `model.clone()` + `WrappersMP.DIFFUSION_MODEL` + `CallbacksMP.ON_CLEANUP`，不原地修改模型块，异常中断自动清理显存，重复挂载幂等覆盖。
- **Order-Independent Sparse Stacking / 与稀疏注意力无缝叠加**：无论 `BlockSparseAttention (sol-attn)` 接在 `H3M3PhasePatch` 之前还是之后，均自动在合并后序列上运行并更新 `LayoutProxy` sink 边界。

---

## Verified Benchmark (RTX 5070 Ti 16GB, 1344×768 / 56f / 20 steps, No LoRA)

| Configuration | 20-Step Time | Per-Step / Mid-Step | Speedup vs INT8 | LatentCos | PSNR | SSIM |
|---|---:|---:|---:|---:|---:|---:|
| INT8-ConvRot Dense Baseline (`19.53 GB`) | `153.63s` | `7.68s/it` | `1.00×` | `1.0000` | `∞` | `1.0000` |
| INT8-ConvRot + Sparse + M3-Phase20 | `76.47s` | `3.82s/it` | `2.01×` | `0.9081` | `17.21 dB` | `0.6783` |
| NVFP4-HQ Dense (`13.60 GiB`) | `149.07s` | `7.45s/it` | `1.03×` | Ref (NVFP4) | Ref | Ref |
| NVFP4-HQ + M3-Phase20 (no Sparse) | `117.57s` | `5.88s/it` | `1.31×` | `0.9383` | `18.86 dB` | `0.7489` |
| **NVFP4-HQ + Sparse + M3-Phase20 (`--reserve-vram 3.5`)** | **`65.4s`** (`69.35s` cold) | **`2.29s/it` mid** | **`2.35×`** | **`0.9458`** | **`19.39 dB`** | **`0.7554`** |

---

## Critical RTX 5070 Ti / 16GB Windows Tips / 16GB 显存必看调优

### 1. Always Launch ComfyUI with `--reserve-vram 3.5` for NVFP4-HQ + Sparse
On 16GB Windows GPUs (WDDM), `MiniMax-H3_Ref2VA-NVFP4-HQ.safetensors` (`~14.44 GB` resident) + `sol-attn` scratch buffers exceeds physical VRAM by ~0.5–1 GB without headroom, triggering **WDDM shared memory paging** (`16.8 GB`) and degrading 20-step speed from **`65.4s`** down to **`168s–324s`**!

Use `--reserve-vram 3.5` when launching ComfyUI:
```bat
.\python_embeded\python.exe -s ComfyUI\main.py --windows-standalone-build --reserve-vram 3.5
```

### 2. Set `BlockSparseAttention.min_tokens = 8192` When Stacking
At `1344×768 / 56 frames`, the packed sequence starts at `~17,357` tokens. During early 70% M3-Phase merging, the active sequence drops to `~11,712` tokens, which is **below** `BlockSparseAttention`'s default `min_tokens = 12288`. Lowering `min_tokens` to `8192` keeps `sol-attn` active on the merged steps for full `2.35×` speedup.

> **Note:** M3-Phase stacks cleanly with `BlockSparseAttention` in `sol-attn` and `sla` modes, but is **not** compatible with `vsa` mode (VSA requires an intact 3D `(T, H/2, W/2)` cube grid).

---

## Nodes & Presets / 节点与预设

### `MiniMax H3 M3-Phase Patch` (`H3M3PhasePatch`)
Drop-in node placed between `UNETLoader` / `BlockSparseAttention` and `BasicGuider` / `BasicScheduler`.

| Preset | Early Phase | Mid Phase | Final Polish Phase | Recommended Use |
|---|---|---|---|---|
| `phase20` | `< 50%` steps: `70%` | `50%–75%`: `45%` | `≥ 75%`: `0%` (full) | 20-step no-LoRA (`0..9 → 10..14 → 15..19`) |
| `phase8` | `< 50%` steps: `70%` | `50%–75%`: `45%` | `≥ 75%`: `0%` (full) | 8-step turbo LoRA (`0..3 → 4..5 → 6..7`) |
| `turbo4` | `< 50%` steps: `75%` | `50%–100%`: `45%` | — | 4-step turbo LoRA max speed (`0..1 → 2..3`) |
| `turbo4_hq` | `< 50%` steps: `70%` | `50%–75%`: `45%` | `≥ 75%`: `0%` (full) | 4-step turbo LoRA with final-step polish |
| `off` | `0%` | `0%` | `0%` | Bypass / remove upstream M3-Phase patch |

Optional parameters: `start_block` (default `6`), `end_block` (default `40`), `verbose` (default `False`).

### `MiniMax H3 M3-Phase Patch (Advanced)` (`H3M3PhaseAdvanced`)
Exposes `enabled`, `early_ratio`, `mid_ratio`, `late_ratio`, `early_end_percent`, `mid_end_percent`, `start_block`, `end_block`, `min_video_tokens`, `preserve_residual`, and `verbose`.

---

## Running Tests / 运行单元测试

No weights or GPU required (run from the repository root):
```bash
python -m unittest discover -s tests -v
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.
