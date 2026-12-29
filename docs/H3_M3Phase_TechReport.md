# 驯服 33B 音视频巨兽：MiniMax H3 在 16 GB 消费级显卡上的 `M3-Phase` 零训练加速、WDDM 显存悬崖破案与 `v2` 工程白皮书

> **实验平台**：NVIDIA GeForce RTX 5070 Ti（Blackwell `sm_120`, 16 GB GDDR7, Windows WDDM）｜ PyTorch 2.14 + CUDA 13.0 ｜ ComfyUI (`comfy-aimdo` DynamicVRAM + `comfy-kitchen`)
> **核心测试负载**：MiniMax H3（33B 密集单流音视频 Omni-DiT, 50 Transformer Blocks, $D=5376$），生产级 **768p / 56 帧（`1344×768`, 24 fps, `seed=42`, `res_multistep`, 联合序列长度 $S=17,357$）**
> **关键成果**：在 **零训练、零校准、不改权重、音频/文本/参考 Token 100% 物理豁免合并** 的前提下，将 20 步无 LoRA 原生 768p 生成从 **`153.63s`（`7.68s/it`）** 压缩至 **`65.4s`（暖循环 `3.27s/it`, `2.35×`；含首次冷启 `69.35s`, `2.22×`）**，中段单步飙至 **`2.29s/it`（`3.35×`）**，主观视觉观感高度接近（高动态赛车 `LatentCos = 0.9458 / PSNR = 19.39 dB / SSIM = 0.7554`）；进一步在**静态口播人像 + 清晰背景文字牌（`seed=108`）**与**统一热机 4 步 Turbo（`seed=42`）**上补齐音频量化与官方 LPIPS 验收，实测 20 步口播人像达 **`61.67s`（`2.25×`、`LPIPS-Alex = 0.2328`、32 kHz 音频 `Log-Mel Cos = 0.9481`、10 ms 能量包络相关性 `r = 0.9155`）**，4 步 Turbo 实测 **`13.92s–14.33s`（`2.17×–2.24×`、`LPIPS-Alex = 0.2350`、音频 `Log-Mel Cos = 0.9845`）**；同时彻底定位并修复了导致 16 GB 显卡一开稀疏注意力就暴跌至 **`324.28s`（`0.47×`）** 的 **Windows WDDM 16 GB 显存悬崖**。

---

## 目录

1. [执行摘要与核心基准天梯](#1-执行摘要与核心基准天梯)
2. [MiniMax H3 底层架构与 16 GB 显卡的三重瓶颈](#2-minimax-h3-底层架构与-16-gb-显卡的三重瓶颈)
3. [四代探索实录：从权重变形证伪到 `M3-Phase` 破局与 WDDM 破案](#3-四代探索实录从权重变形证伪到-m3-phase-破局与-wddm-破案)
4. [深度竞品与前沿学术横向对比（机制级矩阵）](#4-深度竞品与前沿学术横向对比机制级矩阵)
5. [`M3-Phase v2` 下一代工程蓝图与实测校准规范](#5-m3-phase-v2-下一代工程蓝图与实测校准规范)
6. [实战配置速查表、实验局限性与参考索引](#6-实战配置速查表实验局限性与参考索引)

---

## 1. 执行摘要与核心基准天梯

开源音视频全模态扩散模型 **MiniMax H3（Hailuo 3）** 将 32 kHz 立体声音频与高分辨率视频打包进统一的 **33B 密集单流 Diffusion Transformer（50 层 DiT）** 中联合生成，实现了原生的口型同步、物理拟音与电影级质感。然而，当它落地到最主流的 **16 GB 消费级显卡（如 RTX 5070 Ti）** 上时，生产级 `1344×768 / 56 帧` 的原生 20 步推理需要耗时 **2 分 34 秒（`153.63s`）**——而且更令人困惑的是，直接套用现成的社区加速（如 ComfyUI 官方 `BlockSparseAttention` 稀疏注意力，或换装 13.6 GB 的 NVFP4-HQ 量化权重）不仅常常无法提速，甚至会离奇暴跌至 **`324.28s`（倒慢 2.1×）**！

通过四代系统性的第一性原理实验（全部基于 RTX 5070 Ti 同种子 `seed=42` 端到端实测，原始日志与对比图均完整留档），我们完成了从算法到系统层的全链路闭环：

1. **证伪两条直觉陷阱（Gen 1–3）**：用 MiniMax H3 真实权重与激活谱证明，**无蒸馏权重级变形**（Neon 寄存器洗牌 / PMSM 跨层对齐）因权重有效秩高达 `2,199–4,250` 而数学失效；**在线线性层低秩分解**（OASF）因 46 层误差连乘与未削减注意力/PCIe 瓶颈而失效；**跨步中层残差复用**（M2-ResCache，与 TeaCache/FBCache 同源）在 4 步蒸馏 Turbo 上直接画面崩坏（`SSIM = 0.4217`）。
2. **提出 `M3-Phase`（Gen 4）**：面向音视频联合流 DiT 的 **相位自适应运动门控静态时序 Token 合并 + 残差保真还原（Phase-Adaptive Motion-Gated Temporal Token Merging with Residual-Preserving Unmerge）**，并通过轻量 `LayoutProxy` 与 ComfyUI 原生 `sol-attn` 稀疏注意力实现 100% 正交叠 Buff。
3. **破案 Windows WDDM 16 GB 显存悬崖**：揭示 `NVFP4-HQ`（运行时 `model_size = 14.44 GB`）叠加 `sol-attn` 工作区（`~2.37 GB`）及 Windows 桌面开销（`~0.8 GB`）后瞬时突破 `16.0 GB` 物理天花板、触发 Windows WDDM 共享系统内存分页风暴的根因；仅需配置 **`--reserve-vram 3.5`**，即刻将 `NVFP4-HQ + Sparse + M3-Phase20` 从 **`168.06s` / `324.28s` 的分页泥潭** 拉升至 **`65.4s`（暖循环，`2.35×`；含首次冷启 `69.35s`，`2.22×`）**！

![MiniMax H3 Speedup vs Quality Pareto & WDDM Cliff](./h3_speed_quality_pareto.png)
*图 1：20 步 768p/56f 延迟天梯与 WDDM 悬崖修复（左），以及 Gen 2–Gen 4 提速-画质 Pareto 演化（右；其中 4 步 `Sparse + M3-Phase` 标绘为同批 Baseline C 口径 `1.64×`，跨批保守口径 `1.47×` 见表 2A）。*

### 表 1：20 步原生无 LoRA 终极天梯表（`1344×768 / 56f`, `seed=42`, RTX 5070 Ti 16 GB）

| 配置方案 | 盘面 / 运行时体积 | 20 步总耗时 (均速) | 中段稳态最快单步 | 相对 INT8 提速 | `LatentCos` | `PSNR` (dB) | `SSIM` | 状态与验收结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **INT8-ConvRot Dense** *(Baseline)* | 19.53 GiB / 20.97 GB | `153.63s` (`7.68s/it`) | `7.62s/it` | `1.00×` | `1.0000` *(Ref)* | `∞` | `1.0000` | INT8 基准标尺（持续 PCIe 流式换页） |
| **NVFP4-HQ Dense** *(170 FP4 + 30 BF16)* | 13.60 GiB / 14.44 GB | `149.07s` (`7.45s/it`) | `7.22s/it` | `1.03×` | `1.0000` *(NV Ref)* | `∞` | `1.0000` | 3D 注意力掩盖线性层提速，画质与 INT8 同级 |
| **INT8 + M3-Phase20** | 19.53 GiB / 20.97 GB | `124.25s` (`6.21s/it`) | `5.40s/it` | `1.24×` | `0.9019` | `17.01` | `0.6737` | 零伪影，构图/光影/火花完整保真 |
| **NVFP4-HQ + M3-Phase20** | 13.60 GiB / 14.44 GB | `117.57s` (`5.88s/it`) | `4.92s/it` | `1.31×` | `0.9383` | `18.86` | `0.7489` | 无稀疏缓冲不触 WDDM 线，画质极稳 |
| **NVFP4-HQ + Sparse-Only** *(无预留)* | 13.60 GiB / 14.44 GB | **`324.28s`** (`16.21s/it`) | `16.18s/it` | **`0.47×` ☠️** | `0.9620` | `21.11` | `0.7722` | **WDDM 悬崖！** Step 6 尖峰 `52.01s/it` |
| **NVFP4-HQ + Sparse + M3** *(无预留)* | 13.60 GiB / 14.44 GB | **`168.06s`** (`8.40s/it`) | `7.23s/it` | **`0.91×` ⚠️** | `0.9458` | `19.39` | `0.7554` | WDDM 分页抖动（换档步 `12.17–14.74s`） |
| **INT8 + Sparse + M3-Phase20** | 19.53 GiB / 20.97 GB | `76.47s` (`3.82s/it`) | `2.76s/it` | **`2.01×`** | `0.9081` | `17.21` | `0.6783` | INT8 下最优：M3 缩小序列消除换页拥堵 |
| **🏆 NVFP4-HQ + Sparse + M3 + `--reserve-vram 3.5` (含冷启)** | 13.60 GiB / 14.44 GB | **`69.35s`** (`3.47s/it`) | **`2.29s/it`** | **`2.22×`** | **`0.9458`** | **`19.39`** | **`0.7554`** | 含 Step 1 模型冷启 `8.01s`（零画质差异） |
| **🏆 NVFP4-HQ + Sparse + M3 + `--reserve-vram 3.5` (暖循环)** | 13.60 GiB / 14.44 GB | **`65.4s`** (`3.27s/it`) | **`2.29s/it`** (`3.35×`) | **`2.35×`** | **`0.9458`** | **`19.39`** | **`0.7554`** | **终极甜点！较 WDDM 悬崖 `324.3s` 快 `4.96×`** |

> *注：表 1 中 INT8 组画质指标以 `INT8 Baseline-20` 为参考，NVFP4-HQ 组以 `NVFP4-HQ Dense` 为参考；`--reserve-vram 3.5` 仅调整 `comfy-aimdo` 显存常驻上限，不改变任何浮点/量化算子计算路径，数值与 `NVFP4-HQ + Sparse + M3` 完全等价。扩散模型在轨迹微偏移下像素级 PSNR/SSIM 天然偏保守，多场景与官方 LPIPS + 音频量化验收见下方 **表 2B**。原始日志归档于复现实验记录 `exp_20step_out.txt`、`exp_nvfp4_out.txt`、`exp_nvfp4_resv.txt`。*

### 表 2A：4 步 Turbo LoRA 768p 历史探索对照表（`1344×768 / 56f`, INT8-ConvRot, `seed=42`）

| 世代 | 实验组 | 4 步耗时 (热启) | 同批基线提速 / 跨批保守提速 | 有效序列长度 $S$ | `LatentCos` | `PSNR` (dB) | `SSIM` | 肉眼验收结论 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 基线 | Baseline A (`exp_ab_768p`) | `32.21s` (`8.00s/it`) | `1.00×` | `17,357` | `1.0000` | `∞` | `1.0000` | 跨批最快标尺 |
| Gen 2 | OASF-Fast (`pi=0, r=256→384`) | `30.26s` (`7.49s/it`) | `1.06×` / `1.06×` | `17,357` | `0.1853` | `12.13` | `0.3521` | **彻底崩坏**（灰色噪点） |
| Gen 2 | OASF-HQ (`pi=1, r=384→512`) | `33.13s` (`8.21s/it`) | `0.97×` / `0.97×` | `17,357` | `0.5132` | `8.97` | `0.3512` | **更慢且色彩/光影严重漂移** |
| 基线 | Baseline B (`exp_m2_m3`) | `32.53s` (`8.08s/it`) | `1.00×` | `17,357` | `1.0000` | `∞` | `1.0000` | 标尺（较 A 漂移 `+1.0%`） |
| Gen 3 | M2-ResCache (17 块 × 2 步跳过) | `29.50s` (`5.94s/it` 跳步) | `1.10×` / `1.09×` | `17,357` | `0.5401` | `10.87` | `0.4217` | **彻底崩坏**（暗色糊块 + 浮空火花） |
| Gen 3 | M2 + M3-ToMe35 叠加 | `26.00s` (`5.28s/it` 跳步) | `1.25×` / `1.24×` | `14,535` (`-16.3%`) | `0.5827` | `11.39` | `0.4112` | 受 M2 拖累，画面崩坏 |
| Gen 4 | M3-ToMe35 (35% 静态对, `b8..36`) | `28.93s` (`7.08s/it`) | `1.12×` / `1.11×` | `14,535` (`-16.3%`) | **`0.8204`** | **`13.73`** | **`0.5480`** | **主观观感高度接近，零伪影** |
| 基线 | Baseline C (`exp_m3_sweep`) | `35.92s` (`8.93s/it`) | `1.00×` | `17,357` | `1.0000` | `∞` | `1.0000` | 标尺（受热态/后台漂移较 A 慢 `+11.5%`） |
| Gen 4 | M3-60 (60% 静态对, `b6..40`) | `26.79s` (`6.57s/it`) | `1.34×` / `1.20×` | `12,519` (`-27.9%`) | `0.7851` | `13.66` | `0.5181` | 锐利清晰，构图光影稳定 |
| Gen 4 | M3-Phase (早 75% → 晚 45%, `b6..40`) | `26.85s` (`6.19→7.15s/it`) | `1.34×` / `1.20×` | `11,309 → 13,728` | `0.7897` | `13.51` | `0.5295` | 细节更扎实，路面反光锐利 |
| 竞品 | Sparse-Only (`sol-attn`, `tau=1.3`) | `59.30s` (`12.4–21.5s/it`) | `0.61×` / `0.54×` | `17,357` | `0.8138` | `13.39` | `0.5377` | 官方稀疏注意力（首编 + 显存拥堵） |
| **Gen 4** | **🏆 Sparse + M3-Phase 叠加** | **`21.87s`** (`4.47s/it` 最快) | **`1.64×`** / **`1.47×`** | `11,309 → 13,728` | `0.7619` | `13.04` | `0.5278` | **SSIM 与官方 Sparse 仅差 `0.01`** |

> *口径说明（消除基线漂移误导）：表 2A 跨三个独立脚本批次测得，Baseline C（`35.92s`）因长时间连续跑测下的 GPU 温控/桌面后台占用较 Baseline A（`32.21s`）偏慢约 `11.5%`，故上表**双口径并列标注**「同批提速 / 相对最快基线 A 的保守提速」（如 `Sparse + M3-Phase` 同批 `1.64×`、保守 `1.47×`）。为彻底消除跨批漂移并验证音画全维指标，下方表 2B 给出了**同进程统一暖机**下的 NVFP4-HQ 完整音视频 + LPIPS 复测结果。*

### 表 2B：同进程统一热机多场景全维验收（视频 LPIPS + 32 kHz 音频量化 + 静态人像/文字压力测试，`NVFP4-HQ`, `--reserve-vram 3.5`）

> *复现脚本：`./exp_audit_verify.py` + `./compute_lpips.py`（官方 `lpips v0.1 AlexNet`），原始 JSON：`./audit_results.json`，视频/音频分别采用 `minimax_h3_video_vae_fp16` 与 `minimax_h3_audio_vae_fp32` 解码。*

| 场景与种子 | 实验配置（同进程 1-step 暖机后连跑） | 耗时 (`s/it`) | 实测提速 | `VidLatCos` | `PSNR` / `SSIM` *(全图)* | `SSIM` *(中心 ROI)* | **`LPIPS-Alex`** *(全图 / ROI ↓)* | **`AudLatCos`** *(均值 / 最低帧)* | **`32kHz Log-Mel Cos`** *(L1 ↓)* | **`10ms RMS 包络 r`** *(音量比)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Part A：4 步 Turbo**<br>高动态赛车 `seed=42` | `NVFP4-HQ Dense` *(统一热机基线)* | `31.12s` (`7.78`) | `1.00×` | `1.0000` | `∞` / `1.0000` | `1.0000` | `0.0000 / 0.0000` | `1.0000 / 1.0000` | `1.0000` (`0.000`) | `1.0000` (`1.000`) |
| 4 步 Turbo `seed=42` | `+ Sparse + M3-v1 (turbo4: 75→45%)` | **`13.92s`** (`3.48`) | **`2.24×`** | `0.9461` | `21.39` / `0.7033` | `0.5924` | `0.2696 / 0.3974` | `0.9700 / 0.9198` | `0.9858` (`0.585`) | `0.7834` (`0.999`) |
| 4 步 Turbo `seed=42` | 🏆 `+ Sparse + M3-v1 (turbo4_hq: 70→45→0%)` | **`14.33s`** (`3.58`) | **`2.17×`** | **`0.9622`** | **`24.21`** / **`0.7365`** | **`0.6831`** | **`0.2350 / 0.3210`** | `0.9656 / 0.8798` | `0.9845` (`0.601`) | **`0.7914`** (`1.007`) |
| 4 步 Turbo `seed=42` | `+ Sparse + M3-v2 原型 (Lap λ=0.35 + MidRoPE + 128Tile)` | `14.37s` (`3.59`) | `2.17×` | `0.9594` | `22.13` / `0.7351` | `0.5996` | `0.2713 / 0.4053` | **`0.9739 / 0.9326`** | **`0.9916`** (`0.419`) | `0.7594` (`0.999`) |
| **Part B：20 步无 LoRA**<br>静态口播人像 + 文字牌 `seed=108` | `NVFP4-HQ Dense` *(统一热机基线)* | `138.89s` (`6.95`) | `1.00×` | `1.0000` | `∞` / `1.0000` | `1.0000` | `0.0000 / 0.0000` | `1.0000 / 1.0000` | `1.0000` (`0.000`) | `1.0000` (`1.000`) |
| 20 步口播+文字 `seed=108` | 🏆 `+ Sparse + M3-v1 (phase20)` | **`61.67s`** (`3.08`, 稳态 `2.18`) | **`2.25×`** | **`0.9079`** | **`16.94`** / `0.7574` | `0.5827` | **`0.2328 / 0.3163`** | **`0.9342 / 0.5772`** | `0.9481` (`0.239`) | `0.9155` (`1.002`) |
| 20 步口播+文字 `seed=108` | `+ Sparse + M3-v2 原型 (Lap λ=0.35 + MidRoPE + 128Tile)` | `61.69s` (`3.08`, 稳态 `2.15`) | `2.25×` | `0.9068` | `16.68` / **`0.7623`** | **`0.6025`** | `0.2492 / 0.3308` | `0.9311 / 0.5460` | **`0.9521`** (`0.227`) | **`0.9161`** (`0.978`) |

![Static Talking Portrait + Text 20-Step Visual Audit](./audit_portrait_text_20step.png)
*图 2：20 步静态口播人像与背景文字牌（`seed=108`）视觉验收及 1:1 原生裁剪对比（Dense vs. M3-v1 vs. M3-v2 原型）。*

> **表 2B 四个关键实验真知（实验直接校准直觉）**：
> 1. **4 步 NVFP4-HQ 实测快于此前预估**：此前预估 `~16–18s`，实际统一热机跑出 **`13.92s`（`2.24×`）**；且推荐优先用 `turbo4_hq`（`14.33s`，仅多 `0.41s`，但 `PSNR` 暴涨 `+2.82 dB`、`LPIPS` 从 `0.2696` 降至 **`0.2350`**）！
> 2. **静态口播人像与 `'MINIMAX H3 STUDIO 2026'` 文字牌未糊**：见上方 1:1 放大列，得益于 `M3-Phase` 的精确半差值残差还原 $\hat{h} = m' \mp \delta$，即便在纯静态镜头下，**`v1` 的睫毛、肤质、唇部微表情与背景文字全部保持锐利清晰**；`PSNR = 16.94 dB` 偏低的主因是扩散轨迹微偏移导致左侧摆件切换与眨眼时序相差数帧（非画质模糊），而官方感知距离 **`LPIPS-Alex = 0.2328`** 与赛车场（`0.2350`）处于同一健康区间。
> 3. **首次给出 32 kHz 音频实测验收（打破“零影响”过度断言）**：尽管音频 Token 100% 物理豁免合并，但中段 35 层跨模态注意力中视频 K/V 的压缩仍会带来温和可测的音频微偏移——4 步跑车 `AudioLatCos = 0.966–0.974`、`Log-Mel Cos = 0.985–0.992`；20 步真人语音口播 `AudioLatCos = 0.934`、`Log-Mel Cos = 0.948–0.952`、**10 ms 语音能量包络相关性高达 `r = 0.916`**（口型节奏高度对齐），但单帧最低余弦在呼吸停顿处可下探至 `0.55–0.58`。因此文中严格将措辞限定为**“音频 Token 自身零压缩、口播节律高度对齐（`r=0.916`），但跨模态耦合仍存在轻度频谱微偏移”**。
> 4. **对 `v2` 构想的诚实证伪与校准**：无条件将无模型拉普拉斯门控权重设为 $\lambda_{\text{struct}} = 0.35$ 时，虽然把静态人像中心 ROI `SSIM` 推升了 **`+0.0198`**（`0.5827 → 0.6025`）并提升了双场景音频 `Log-Mel Cos`，但反而使 `LPIPS` 略微变差（人像 `0.2328 → 0.2492`，赛车 `0.2350 → 0.2713`）——因为强迫跳过静态高对比纹理后，固定配额会把原本微动的平滑区域（脸颊/烟雾）挤进合并池！同时 `128-Tile` 对齐虽将稳态中段压快了 `0.02–0.03s/it`（`2.18 → 2.15s/it`），但 **Steps 6/11/16 的 `+0.35–0.44s` 换档毛刺依然存在**（根因在于 PyTorch 显存分配器随序列长度变更重分配缓冲，而非 Tile 对齐）。因此 `v2` 工程路线必须将拉普拉斯门控降级为**极低权重或仅搭配语义/人脸探针的可选开关**。

---

## 2. MiniMax H3 底层架构与 16 GB 显卡的三重瓶颈

要理解为什么传统加速手段在 MiniMax H3 上屡屡失效，必须先拆解其真实的张量与系统结构（通过直接读取本机权重头部与 ComfyUI 实际推理布局验证）：

### 2.1 Omni-DiT 单流音视频联合架构
- **规模与维度**：MiniMax H3 核心是一个 **50 层（`blocks[0..49]`）的 Flow-Matching DiT**，隐藏维度 $D = 5,376$，共 56 个注意力头（`head_dim = 128`），单层核心投影形状为：
  - `attn.qkv_proj`: $[21504, 5376]$（$W_Q, W_K, W_V$ 各 $[7168, 5376]$）
  - `attn.out_proj`: $[5376, 7168]$
  - `mlp.fc1`: $[28672, 5376]$（SwiGLU Gate/Up 各 $[14336, 5376]$）；`mlp.fc2`: $[5376, 14336]$
  - 全网主干共 **200 个大线性投影层**（50 块 × 4 矩阵），辅以模态特异的 **AdaLN 路由（`mod_segments`）** 与 **多模态旋转位置编码（MM-RoPE `rope_freqs`）**。
- **联合序列打包布局（`NestedTensor` / `minimax_h3_layout`）**：文本条件（由 Qwen3-VL-32B 提取）、32 通道立体声音频潜变量、参考图/参考视频 Token 与 24 通道高压缩视频潜变量被展平拼接为一条长度为 $S$ 的连续序列 `x: [S, 5376]`。在 `1344×768 / 56 帧` 生产负载下：
  - 联合总序列长度 **$S = 17,357$**；
  - 由四组不同比例 `M3` 实测 Token 削减量反推校验（`35% → -2,822`、`45% → -3,629`、`60% → -4,838`、`75% → -6,048`），视频相邻潜空间帧配对总数精确满足 **$N_{\text{pairs}} = 8,064$**（即每帧 $1,008$ 空间 Patch × 8 对相邻潜帧 = $16,128$ 视频 Token，加上 $1,229$ 文本/音频条件 Token）。
  - **关键约束**：音频、文本与视频在每一层的 3D 全注意力中深度耦合，任何粗暴打乱序列段或污染非视频 Token 的加速方法，都会直接破坏提示词遵循与原生音画口型同步！

### 2.2 16 GB 消费级显卡的“三重绞杀”
在 RTX 5070 Ti（16 GB）上跑 MiniMax H3 768p，端到端耗时同时受制于三个互相耦合的系统与算法瓶颈：
1. **瓶颈一：PCIe 权重流式换页**：`int8_convrot` 权重盘面 `19.53 GiB`（运行时 `model_size = 20.97 GB`），超出 16 GB 物理显存约 `5–8 GB`，每一步去噪都必须依靠 `comfy-aimdo`（DynamicVRAM）在内存与显存间来回流式搬运权重。
2. **瓶颈二：$O(S^2)$ 3D 全注意力平方墙**：当 $S = 17,357$ 时，单层注意力矩阵规模达 $17357^2 \approx 3.01 \times 10^8$ 元素（× 56 头 × 50 层）。这也是为何仅把权重从 INT8 换成 NVFP4-HQ（线性层提速 + 体积缩至 13.6 GiB），20 步总耗时却仅从 `153.63s` 降到 `149.07s`（仅快 3%）——**因为全量 3D 注意力把线性层收益几乎完全吞没了**。
3. **瓶颈三：Windows WDDM 16 GB 悬崖（隐形杀手）**：当模型体积刚好卡在 `14.44 GB` 附近（如 `NVFP4-HQ`），一旦开启需要额外工作区缓冲的稀疏注意力（`sol-attn`，约 `+2.37 GB` PyTorch 分配 + `~0.8 GB` Windows WDDM 桌面占用），总显存需求飙升至 `~17.6 GB > 16.0 GB`。在 Windows WDDM 驱动模型下，CUDA 不会立刻 OOM 崩溃，而是**静默把活跃张量换出到共享系统内存（Shared GPU Memory）**，引发灾难性的 PCIe 页错误风暴，把速度拖垮 `2.5×–5×`！

---

## 3. 四代探索实录：从权重变形证伪到 `M3-Phase` 破局与 WDDM 破案

我们走过了四代截然不同的技术路线，前三次失败并非弯路，而是用实测数据一步步逼近真相的必要阶梯。

![Systems and Spectral Root-Cause Analysis](./h3_vram_and_rank_anatomy.png)
*图 3：16 GB 显存预算与 Windows WDDM 分页机制解剖（左，图 3A）及权重与真实视频激活的 Roy-Vetterli 有效秩对比（右，图 3B）。*

### Gen 1（证伪）：权重空间原地变形（Gemini 4 Neon vs. PMSM）
- **原始构想**：Gemini 4 Neon 提出“寄存器原地权重变形”（同层内通过 Warp `shfl_xor` 洗牌 + 符号翻转 + 低秩残差将 $W_Q$ 变形为 $W_K, W_V$）；我们提出改进版 **PMSM**（跨层同角色 $W_Q^{(l)} \to W_Q^{(l+1)}$ + 每头 $128\times 128$ 块对角正交 Procrustes 对齐）。
- **真机 SVD 实测证伪**（`exp_pmsm_vs_neon.py` / `exp_out.txt`）：
  - 虽然相邻层同角色矩阵的奇异值谱高度一致（Block 25 $Q_{25}\to Q_{26}$ 奇异值 $L_2$ 距离仅 `0.0052`，远优于同层 $Q_{25}\to K_{25}$ 的 `0.0199`），但**权重矩阵本身的 Roy-Vetterli 有效秩极高**（`b25.W_Q EffRank = 3,303.8`，`b25.MLP_Gate EffRank = 4,249.6`，90% 能量需 `2,864–3,692` 秩），且相邻层奇异向量几乎正交（`CosSim(W_src, W_tgt) = +0.00042`）！
  - 结果在 Rank=128 残差预算下，**Neon `Q25→K25` 输出相对误差高达 `0.9535`（`OutCosSim = 0.3006`）**，即便最优的 **PMSM-BlockGauge(128) `V25→V26` 误差仍高达 `0.9347`（`OutCosSim = 0.3549`）**。
- **核心结论**：在 33B 满秩 DiT 权重上，**任何无重训的纯权重空间变形在数学上都是死路**。

### Gen 2（发现与踩坑）：激活空间低秩分解（ASVD → OASF）
- **关键科学发现**（`exp_real_activations_h3.py` / `exp_real_out.txt`）：抓取 MiniMax H3 真实视频扩散激活（`512×288 / 22f`, $S=1,112$）后发现了一个惊人的 **50×–147× 秩剪刀差**（见图 3B）——尽管权重是满秩（`3,303.8`），**真实视频激活流形的有效秩竟然只有 `22.4 – 60.9`**（`b5: 29.0–31.9`, `b25: 22.4–42.6`, `b40: 50.6–60.9`）！单层激活感知谱切片（ASVD, 20% 秩 $r=1075$）可将输出余弦相似度拉到 **`0.9997`**。
- **端到端踩坑**（`exp_ab_video_h3.py` / `exp_ab_768p_out.txt`）：将在线随机投影分解（OASF）接入 46 层 `qkv_proj`/`mlp.fc1` 跑 768p 端到端生成后，暴露两大死穴：
  1. **深度误差雪崩**：单层 1–2% 的投影误差经 46 层非线性连乘放大，导致 `OASF-Fast (pi=0)` 仅快 `1.06×` 却彻底崩成灰噪（`LatentCos = 0.1853, SSIM = 0.3521`）；
  2. **打错了瓶颈**：`OASF-HQ (pi=1)` 加入 QR 幂迭代后反比 INT8 Tensor Core 基线更慢（`33.13s` vs `32.21s`, `0.97×`），因为线性层低秩分解**既没省掉 PCIe 权重搬运，也没削减 $O(S^2)$ 3D 注意力**！

### Gen 3（排雷）：选择性中层残差缓存（`M2-ResCache`）在 4 步 Turbo 的雪崩
- **原理与测试**（`exp_m2_m3_h3.py` / `exp_m2_m3_out.txt`）：借鉴 TeaCache/FBCache 的跨步复用思想，在 4 步 Turbo 的中间两步（Step 1, 2）跳过 17 个偶数中层（`blocks 6, 8, ..., 38`），直接注入按范数对齐的 Step 0 残差。
- **实测结果**：虽然速度提升 `1.10×`（`32.53s → 29.50s`），但画面直接崩坏成暗色模糊纹理（`LatentCos = 0.5401, PSNR = 10.87 dB, SSIM = 0.4217`）。
- **根因诊断**：在 4 步蒸馏调度（`sigmas = [1.0, 0.973, 0.9231, 0.8, 0.0]`）下，Step 0 从纯高斯噪声出发，每步在流形上跨越巨大距离——`exp_real_out.txt` 显示 `b40` 相邻步余弦仅 `0.5711–0.6044`、`RelDelta = 0.8664–0.9072`。这从实验上印证了 **TeaCache / First-Block Cache 等步间缓存路线在 4 步蒸馏模型中存在先天死穴**。

### Gen 4（破局）：`M3-Phase` 运动门控静态时序 Token 合并 + 残差保真还原
既然激活流形的真正冗余在于 **视频帧间时空相关性**，而 768p 的真正瓶颈在于 **$O(S^2)$ 注意力与显存工作区**，我们在 `exp_m2_m3_h3.py` → `exp_m3_sweep_h3.py` → `exp_20step_h3.py` 中迭代出 **第四代架构 `M3-Phase`**。其四大核心设计环环相扣：

1. **时序轴运动门控（Motion-Gated Temporal Pairing）**：
   进入中段 `blocks[6]` 前，仅提取 `layout.segments` 中的视频段 $X_{\text{vid}} \in \mathbb{R}^{T_{\text{lat}} \times F_{\text{tok}} \times D}$（**文本、音频、参考条件 Token 100% 物理豁免**），将相邻潜空间帧配对 $(2k, 2k+1)$，逐空间 Patch 计算余弦相似度：
   $$s_{k,p} = \frac{\langle h_{2k,p},\; h_{2k+1,p} \rangle}{\|h_{2k,p}\|_2 \cdot \|h_{2k+1,p}\|_2}$$
   按当前步合并率 $r(t)$ 选取相似度最高的 Top-$K$ 对（即夜空、远山、静止路面等**静态背景**），合并其均值为单个代表 Token $m = \frac{1}{2}(h_a + h_b)$；而**所有高速运动主体（漂移跑车、白烟、火花、动态人物）相似度偏低，自动 100% 豁免不合并**！
2. **残差保真还原（Residual-Preserving Unmerge）**：
   合并前精确保存每对静态 Token 的半差值 $\delta = \frac{1}{2}(h_b - h_a)$；经过 35 层中段计算（`blocks[6..40]`）后，在离开 `block[40]` 时用输出 $m'$ 还原两帧：
   $$\hat{h}_a = m' - \delta, \qquad \hat{h}_b = m' + \delta$$
   该恒等残差跳连将静态背景的高频纹理和帧间微差 100% 透传过中段压缩区，彻底杜绝普通 Token Merging 常见的“背景涂抹发糊”问题。
3. **相位自适应调度（Phase-Adaptive Schedule）**：
   利用扩散前期构造宏观结构、后期精修高频细节的动力学规律，在 20 步下采用三段退火：
   - **前 10 步（Steps 0–9）**：合并 `70%` 静态对（总序列 $17,357 \to 11,712$，`-32.5%`，注意力计算量理论降 **`54.5%`**）；
   - **中 5 步（Steps 10–14）**：收紧至 `45%`（$S = 13,728$，`-20.9%`）；
   - **末 5 步（Steps 15–19）**：**完全关闭 M3（0%）**，100% 全量 Token 精修最终质感，直接把 `LatentCos` 从 4 步的 `0.76` 拉升至 **`0.908–0.946`**！
4. **`LayoutProxy` 无缝协同 `sol-attn` 稀疏注意力**：
   为 `transformer_options["minimax_h3_layout"]` 注入动态序列长度代理视图，使 ComfyUI 官方 `BlockSparseAttention (sol-attn, tau=1.3, sink_conditioning="exact_kv_and_rows")` 在压缩后的视频序列上照常精准保护文本与音频 Sink 行，且意外收获 **16 GB 显存正反馈红利**——在 4 步 Turbo 下单开 `sol-attn` 因显存拥堵反慢成 `59.30s (0.61×)`，叠上 `M3-Phase` 后瞬间杀到 **`21.87s (1.64×)`**！

### 终极破案：20 步逐迭代曲线与 Windows WDDM 16 GB 显存悬崖

![Per-Step Latency Profile across Steps 1 to 20](./h3_step_latency_profile.png)
*图 4：20 步无 LoRA 逐迭代单步延迟曲线（4 阶段退火、WDDM 分页尖峰与 `--reserve-vram 3.5` 修复效果）。*

将 `M3-Phase20` + `sol-attn` 迁移至社区 **13.60 GiB 混合精度权重 `MiniMax-H3_Ref2VA-NVFP4-HQ.safetensors`**（170 层 Blackwell 原生 NVFP4 + 30 个最敏感层保留 BF16/F32）时，我们捕获了本次研究最具工程价值的现象（见图 4 红色虚线 vs. 翠绿色实线）：

- **悬崖暴跌（无显存预留）**：
  - 单独 `NVFP4-HQ + Sparse-Only` 在 Step 6（`sol-attn` 启动瞬间）单步暴涨至 **`52.01s/it`**，后续 14 步死锁在 **`16.2–16.8s/it`**，20 步总耗时 **`324.28s`（`0.47×`）**！
  - 即便叠上 `M3-Phase20`，无预留时每逢序列长度切换（Step 6 / 11 / 16）均触发 `sol-attn` 工作区重新分配，爆出 **`12.17s → 12.57s → 14.74s`** 三座 WDDM 分页尖峰，总耗时退化至 `168.06s (0.91×)`！
  - **定量破案**：测量显示 `NVFP4-HQ` 在 ComfyUI 中的实际 `model_size = 14.44 GB`，加上 PyTorch 激活与稀疏掩码工作区 `PeakAlloc = 2.37–2.38 GB` 与 Windows DWM/WDDM 驱动开销 `~0.8 GB`，峰值显存需求达 **`~17.6 GB`**，越过 RTX 5070 Ti `16.0 GB` 红线，触发 Windows 共享内存分页抖动（见图 3A）。
- **一行参数满血逆转（`--reserve-vram 3.5`）**：
  - 向 `comfy-aimdo` 传入 **`3.5 GB` 显存预留余量**（等效 ComfyUI 启动参数 `--reserve-vram 3.5`），主动将常驻 GPU 权重上限封顶在 `~12.1–12.5 GB`，让仅剩的 `~2 GB` 权重通过 `aimdo` 异步有序流式预取，同时给 PyTorch + `sol-attn` + OS 留足绝对安全的无分页跑道。
  - **实测四阶段单步延迟曲线（`exp_nvfp4_resv.txt`）**：
    - **Phase 1（Steps 1–5, M3 70%, Sparse OFF）**：`8.01s* (冷启) → 5.04 → 4.88 → 4.89 → 4.95s/it`（稳态 **`4.89s/it`**）
    - **Phase 2（Steps 6–10, Sparse ON + M3 70%）**：`2.69 → 2.30 → 2.29 → 2.29 → 2.29s/it`（稳态 **`2.29s/it`，较 INT8 基线快 `3.35×`！**）
    - **Phase 3（Steps 11–15, Sparse ON + M3 45%）**：`2.85 → 2.57 → 2.56 → 2.57 → 2.57s/it`（稳态 **`2.56s/it`，`3.00×`**）
    - **Phase 4（Steps 16–20, Sparse ON + 100% 全量精修）**：`3.40 → 3.04 → 3.04 → 3.04 → 3.04s/it`（稳态 **`3.04s/it`，`2.53×`**）
  - **最终总成绩**：20 步暖循环仅 **`65.4s`（`3.27s/it`, `2.35×`）**，含首次冷启 **`69.35s`（`3.47s/it`, `2.22×`）**，主观视觉观感与原生 `NVFP4-HQ` 高度接近（构图、色彩与动作连贯性完整保留，仅存在扩散模型轨迹微漂移常见的细微纹理/火花偏移；`LatentCos = 0.9458 / PSNR = 19.39 dB / SSIM = 0.7554`）。

---

## 4. 深度竞品与前沿学术横向对比（机制级矩阵）

为了精准定位 `M3-Phase` 的技术护城河与改进空间，我们系统调研了 2023–2026 年间最具代表性的开源插件与顶会论文——涵盖 **MiniMax H3 专属插件、经典与最新动态 Token Merging/Pruning、步间缓存、稀疏注意力及低比特量化注意力核**。

### 表 3：视频 DiT 推理加速全景机制对比矩阵

| 方法 / 项目 | 论文 / 仓库来源 | 核心加速轴 | 运动 / 显著性 / 人脸保护 | 残差保真还原 | H3 音视频联合流兼容 | 4 步 Turbo vs 20 步兼容 | 叠加 `sol-attn` + NVFP4 | 零训练 |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`M3-Phase` (Ours)** | 本白皮书 (`v1` 实测 + `v2` 原型) | **时序轴**（相邻潜帧静态 Patch 对） | **运动门控**（高余弦静态背景优先，运动主体自动豁免；表 2B 实测静态人像与文字牌亦保持 1:1 清晰） | **是**（精确半差值 `±0.5(x_b-x_a)` 透传） | **原生隔离兼容**（音频/文本 100% 物理豁免；实测 32kHz 口播 `Log-Mel Cos=0.948`, `RMS 包络 r=0.916`） | **双通**（4 步 NVFP4 `2.17–2.24×` / 20 步 `2.25–2.35×`） | **完美正交**（且反向缓解 16GB 显存压力） | **是** |
| **`ComfyUI-H3-Hourglass`** | [alisson-anjos/ComfyUI-H3-Hourglass](https://github.com/alisson-anjos/ComfyUI-H3-Hourglass) *(受 HDiT [arXiv:2401.11605](https://arxiv.org/abs/2401.11605) 启发)* | **空间轴**（中层 `2×2` 空间网格合并 + 均值 RoPE） | **内置 22 KB 线性人脸探针 `face_probe.safetensors`**（读 Block 28 保持小人脸全分辨率）；但快运动/小字易略软 | 否（双线性/空间上采样还原，要求宽高整除 64） | **原生兼容**（H3 专用，过渡层保留文本/音频全上下文） | **双通**（在 RTX 5090 2K 下约 `1.70–1.85×`） | **可叠加**（可与 Sparse / Turbo LoRA 联用） | **否/微探针**（主干零训，人脸探针预训练） |
| **`ToMe` / `ToMeSD`** | Bolya et al., ICLR 2023 [arXiv:2210.09461](https://arxiv.org/abs/2210.09461); CVPR 2023W [arXiv:2303.17604](https://arxiv.org/abs/2303.17604) / [GitHub](https://github.com/dbolya/tomesd) | **空间轴**（单帧内二分软匹配 BSM） | 无（纯余弦贪心匹配，无时间/运动感知） | 否（直接复制均值回填 unmerge） | **差**（直接套用会混并音视频 Token 并破坏跨帧一致性） | 图像为主；直接迁移视频易帧间闪烁 | 理论可叠，但全局匹配排序开销大 | **是** |
| **`VidToMe`** | Li et al., CVPR 2024 [arXiv:2312.10656](https://arxiv.org/abs/2312.10656) / [VISION-SJTU/VidToMe](https://github.com/VISION-SJTU/VidToMe) | **跨帧自注意力**（块内局部 + 块间全局 Token 合并） | 依赖跨帧注意力对齐以提升零样本视频编辑一致性，无前景/运动豁免门 | 否（均值合并回填） | **弱**（面向 2D T2I U-Net 视频编辑，非 3D 音视频单流 DiT） | 面向多步 DDIM 反演/编辑，不适配 4 步 Turbo | 未针对 DiT `sol-attn` 块布局设计 | **是** |
| **`DaTMe`** | Cha et al., NeurIPS [arXiv:2610.22370](https://arxiv.org/abs/2610.22370) / [SeungJuCha/DaTMe](https://github.com/SeungJuCha/DaTMe) | **空间轴 + 扩散动力学**（基于 Tweedie 干净估计构建重要性图） | **极强**：融合*步间时间变化信号* + *局部空间高频结构信号*，消除“只保前景丢背景细节”的盲区 | 锚点保留 + 安全候选合并 | 面向图像 DiT（FLUX / PixArt-$\alpha$），需适配视频与音频隔离 | 依赖步间 Tweedie 差分，20+ 步最佳，4 步信噪比偏低 | 可正交叠加 | **是** |
| **`ToMA`** | Lu et al., [arXiv:2509.10918](https://arxiv.org/abs/2509.10918) / [WenboLuu/ToMA](https://github.com/WenboLuu/ToMA) | **空间轴 GPU 友好矩阵化合并**（次模优化替代排序） | 注意力引导合并矩阵 | 线性矩阵反投影 | 面向图像 DiT（SDXL / FLUX），需定制音频段保护 | 双通，工程吞吐转化率极高 | 高度契合 Tensor Core 流水线 | **是** |
| **`TAPE`** | Li et al., [arXiv:2605.17837](https://arxiv.org/abs/2605.17837) | **时空剪枝**（视频 Token Pruning + 跨层重选） | **时序平滑**对齐相邻帧重要性 + **时间步预算调度**（早激进、晚保守，与 M3-Phase 异曲同工） | **否**（直接剪枝丢弃，靠跨层重选补救） | 面向纯视频 DiT（HunyuanVideo / Wan2.1），需加音频豁免 | 20–50 步有效；剪枝在 4 步 Turbo 下容错低于残差合并 | 可与稀疏/量化叠加 | **是** |
| **`PARE`** | Wang et al., NeurIPS [arXiv:2605.27336](https://arxiv.org/abs/2605.27336) | **宽度（头剪枝）+ 深度（内容自适应块路由）** | 区分空间头与时间头，优先保护运动相关时间注意力头 | 跳跃路由 | 面向纯视频 Wan2.1-14B，重训成本高 | 需渐进式蒸馏与路由器训练 | 权重结构改变，难即插即用 | **否**（需训练） |
| **`TeaCache` / `FBCache`** | Liu et al., [arXiv:2411.19108](https://arxiv.org/abs/2411.19108) / [ali-vilab/TeaCache](https://github.com/ali-vilab/TeaCache); Comfy-WaveSpeed FBCache | **去噪步间缓存**（根据时间步调制/首块残差跳过整步或后续全层） | 无空间/运动粒度区分（全图一刀切复用） | 整步残差复用 | 需为音视频分别设阈值，否则音频易出现重影或断字 | **20–50 步强（`1.5–4×`）；4 步 Turbo 基本失效/崩坏**（与我们 M2 实测完全一致！） | **正交**（步间跳过 × 单步内压缩可乘性叠加） | **是** |
| **`Radial Attention`** | Li et al. (MIT HAN Lab), [arXiv:2506.19852](https://arxiv.org/abs/2506.19852) / [GitHub](https://github.com/mit-han-lab/radial-attention) | **静态 $O(n \log n)$ 稀疏注意力**（时空能量指数衰减掩码） | 空间/时间距离越远窗口指数收缩 | N/A（注意力核替换） | 静态局部掩码易切断视频-音频全局对齐，需加全局 Sink | 20+ 步长视频表现极佳，通常需轻量 LoRA 微调保画质 | 与 Token 合并部分竞争，与 NVFP4 正交 | **微调最佳** |
| **`Sparse VideoGen (SVG / SVG2)`** | Xi et al., [arXiv:2502.01776](https://arxiv.org/abs/2502.01776), NeurIPS Spotlight [arXiv:2505.18875](https://arxiv.org/abs/2505.18875) / [GitHub](https://github.com/svg-project/Sparse-VideoGen) | **动态块稀疏注意力**（SVG2 语义重排 + Flash k-Means） | 语义聚类自动将相似/关联块聚在一起计算 | N/A | 面向纯视频（CogVideoX / Wan / Hunyuan），未内置 H3 音频行稠密保真 | 双通（约 `~2×`） | 与 NVFP4 正交；和 M3 属同层级叠加项 | **是** |
| **`Sol-Attn` (`BlockSparseAttention`)** | NVIDIA NVlabs [arXiv:2607.24027](https://arxiv.org/abs/2607.24027), [arXiv:2606.23743](https://arxiv.org/abs/2606.23743) / ComfyUI 原生 | **在线块路由稀疏注意力 + 长尾代理补偿**（单次 Online Softmax） | 按每头分布动态阈值 `tau` 路由，保留长尾近似不硬丢弃 | 长尾代理修正 | **原生 H3 级保护**：`sink_conditioning="exact_kv_and_rows"` 保证文本/音频全稠密 | 双通（但 16 GB 显卡需配 M3 + `--reserve-vram` 防 WDDM 悬崖） | **与 `M3-Phase` + `NVFP4-HQ` 黄金三连叠加** | **是** |
| **`SageAttention 1 / 2 / 3`** | Zhang et al. (`thu-ml`) [arXiv:2410.02367](https://arxiv.org/abs/2410.02367), [2411.10958](https://arxiv.org/abs/2411.10958), [2505.21136](https://arxiv.org/abs/2505.21136), NeurIPS Spotlight [2505.11594](https://arxiv.org/abs/2505.11594) / [GitHub](https://github.com/thu-ml/SageAttention) | **注意力算子低比特量化**（v1 INT8, v2 INT4+FP8, v3 Blackwell 原生微块 FP4） | 逐块/逐线程平滑离群值 | N/A（底层算子核） | 全模态通用（仅替换稠密/分块注意力矩阵乘） | 100% 全步数通用 | **完全正交底层乘数**（可作为 Phase 1 稠密步与稀疏块内的最终核加速） | **是** |

### 4.1 深度对决：`M3-Phase` vs. `ComfyUI-H3-Hourglass`（两大 H3 专属加速范式）

目前开源社区专门针对 MiniMax H3 的 Token 合并方案是 `alisson-anjos/ComfyUI-H3-Hourglass`。将其与我们的 `M3-Phase` 放在显微镜下对比，能看出极其清晰的**互补与代差**：

1. **压缩维度正交——时间轴 vs. 空间轴**：
   - `ComfyUI-H3-Hourglass` 走的是 **空间轴 `2×2` 合并**（把同一帧内相邻 4 个 Patch 合成 1 个，天然需要宽高被 64 整除，且会不可避免地软化未被人脸探针覆盖的小物体、远景文字、复杂纹理与高速运动边缘）。
   - `M3-Phase` 走的是 **时间轴运动门控合并**（只合并相邻潜帧中同一 `(h, w)` 位置高度静止的背景，**绝不降低任何一帧的空间分辨率**！因此即便没有外部检测器，高速漂移的跑车、火星与飞溅水雾也天然 100% 保持原分辨率）。
2. **还原机制差距——有损上采样 vs. 精确残差透传**：
   - `H3-Hourglass` 的空间合并在中段丢失了 `2×2` 格子内部的高频细节差，出中段靠上采样和尾部 `last_blocks=16` 层硬修补；
   - `M3-Phase` 通过 $\hat{h}_a = m' - \delta,\; \hat{h}_b = m' + \delta$ 精确保留了合并前帧间半差值，且仅需保留 6 首层 + 9 尾层（`blocks 0..5, 41..49`）即可在 20 步下达到 `SSIM = 0.7554 / LatentCos = 0.9458`。
3. **`M3-Phase v1` 暴露出的 4 个真实短板（从竞品中学到的关键启发）**：
   - **短板 A（来自 `H3-Hourglass` 与 `DaTMe` 的启发）**：当视频中存在 **静止人物特写 / 缓慢说话的人脸 / 静止字幕 Logo** 时，相邻帧间余弦相似度也会非常高！`M3-Phase v1` 纯靠时间余弦门控，会把“静止但视觉极其敏感的人脸/文字”误当作静止背景合并掉。
   - **短板 B（来自 `TAPE` 与实测 Step 6/11/16 尖峰的启发）**：`v1` 的合并率硬编码在步号（`step < 10 → 0.70, < 15 → 0.45`）上，既不能自动适配 4/8/12/20/50 步任意采样器，又因为每次改变 `seq_len`（`11,712 → 13,728 → 17,357`）在 `sol-attn` 中触发 `+0.36s ~ +0.56s` 的 Triton/工作区重排抖动，且未对齐 `128` Block Tile 边界。
   - **短板 C（RoPE 时间相位微小偏移）**：`v1` 丢弃奇数帧 `idx_b` 后直接保留偶数帧 `idx_a` 的 `rope_freqs[:, keep_idx]`，而非两帧 RoPE 的中点相位（`H3-Hourglass` 明确采用了 averaged RoPE），在长中段 35 层传播中会引入微小的半帧时间相位偏置。
   - **短板 D（系统层显存悬崖仍需用户手动设参）**：当前需要用户手动在启动脚本写 `--reserve-vram 3.5`；一旦换用 1080p 或 85 帧，`3.5 GB` 可能不够，而换用 480p 又偏保守。

---

## 5. `M3-Phase v2` 下一代工程蓝图与实测校准规范

基于上述竞品盲区分析、逐迭代性能画像以及 **表 2B 的 `v2` 原型真机实测校准**，我们给出经过实验检验与源码核验的 **`M3-Phase v2`** 工程规范（重点区分 **已实测收益** 与 **需谨慎权衡的实验现象**）：

### 5.1 五大核心数学与工程升级（经真机实测校准）

#### 升级 1：运动-显著性双门控（Motion-Salience Dual-Gated Scoring，**实测校准为可选低权重开关**）
借鉴 `DaTMe`（局部高频结构信号）与 `H3-Hourglass`（人脸敏感保护）的思想，直接在 `block 6` 入口视频特征 $V \in \mathbb{R}^{T_{\text{lat}} \times H_p \times W_p \times D}$ 上（注意：核实 ComfyUI 源码 `comfy/ldm/minimax/model.py::_frame_grid` 可知 MiniMax H3 对潜空间做了 **`2×2` 空间 Patchify**，因此空间网格尺寸为 **$H_p = H_{\text{lat}} / 2,\; W_p = W_{\text{lat}} / 2$**，768p 下为 `24×42 = 1,008` 而非 `48×84`！）用 `< 0.2 ms` 纯 GPU 算子构造联合分数：

1. **时序静止度（Temporal Stability, 运动门）**：
   $$S_{\text{temp}}(k, h, w) = \cos\!\big(V_{2k, h, w},\; V_{2k+1, h, w}\big) \in [-1, 1]$$
2. **局部空间高频结构显著性（带 `replicate` 边界填充防污染）**：
   记帧对均值 $\bar{V}_{k} = \frac{1}{2}(V_{2k} + V_{2k+1})$。**关键实现细节**：绝不可直接使用 `F.avg_pool2d(..., padding=1)`（零填充会让画框四条最外缘与 `0` 求均值，导致整圈静态边框的拉普拉斯能量异常虚高而误判为前景细节！），必须先执行 **`F.pad(v_nchw, (1, 1, 1, 1), mode="replicate")`** 再以 `padding=0` 做 $3\times 3$ 平均池化：
   $$E_{\text{struct}}(k, h, w) = \frac{\big\|\bar{V}_{k,h,w} - \text{AvgPool}_{3\times 3}^{\text{replicate}}(\bar{V}_{k})_{h,w}\big\|_2}{\big\|\bar{V}_{k,h,w}\big\|_2 + \epsilon}$$
3. **（可选）轻量线性人脸探针 / 主体掩码保护**：
   若加载类似 `H3-Hourglass` 的 22 KB 线性人脸探针或参考主体掩码 $M_{\text{subj}} \in [0, 1]$，直接叠加罚项 $\gamma M_{\text{subj}}$。
4. **最终双门控合并优先分（经表 2B 真机实测校准）**：
   $$\text{Score}(k, h, w) = \tilde{S}_{\text{temp}}(k, h, w) - \lambda_{\text{struct}} \cdot \tilde{E}_{\text{struct}}(k, h, w) - \gamma \cdot M_{\text{subj}}(k, h, w)$$
   - **实验校准结论（表 2B）**：实测 $\lambda_{\text{struct}} = 0.35$ 在静态口播场景下将中心人像/文字 ROI `SSIM` 提升 **`+0.0198`**（`0.5827 → 0.6025`）并略微改善音频 `Log-Mel Cos`，但同时使 `LPIPS` 略升（`0.2328 → 0.2492`，赛车场 `0.2350 → 0.2713`），原因是在固定合并配额下保护静态高对比纹理会把微动平滑区挤入合并池。因此建议在 `v2` 节点中**默认保持 $\lambda_{\text{struct}} = 0.0$（纯运动门控），仅在静态文字/特写需求时按需开启低权重 $\lambda_{\text{struct}} \in [0.10, 0.20]$ 或语义主体探针**。

#### 升级 2：$\sigma_t$ 噪声驱动平滑调度 + 严格 128-Tile 钳位对齐
- **连续噪声驱动率 $r(\sigma_t)$**：用 ComfyUI 传入的 Flow-Matching 噪声水平 $\sigma_t \in [0, 1]$（或 `sample_sigmas` 进度索引）取代硬编码 `step_idx`：
  $$r(\sigma_t) = \begin{cases} r_{\max}, & \sigma_t \ge \sigma_{\text{hi}} \;\;(0.65) \\ r_{\text{mid}}, & \sigma_{\text{lo}} \le \sigma_t < \sigma_{\text{hi}} \;\;(0.30 \le \sigma_t < 0.65) \\ 0, & \sigma_t < \sigma_{\text{lo}} \;\;(0.30,\;\text{全量精修}) \end{cases}$$
- **严格 128-Tile 边界对齐（修复极端合并率下截断退化漏洞）**：
  令最大可合并对数 $M = N_{\text{pairs}} \cdot F_{\text{tok}}$、最小允许序列长度 $S_{\min} = S - M$，则严格保证输出长度 $S' = S - n_{\text{merge}}$ 在任意 `ratio`（含 `1.0`）下均对齐 128 块（当且仅当区间 $[S_{\min}, S]$ 内存在 128 倍数时）：
  $$S_{\text{min,aligned}} = \left\lceil \frac{S_{\min}}{128} \right\rceil \times 128, \qquad S_{\text{target}} = \min\!\Big(S,\;\max\!\Big(S_{\text{min,aligned}},\;\left\lfloor \frac{S - \text{round}(M \cdot r)}{128} \right\rfloor \times 128\Big)\Big)$$
  - **实验校准结论（表 2B）**：实测 128-Tile 对齐把 Phase 2/3 稳态单步压快了 `0.02–0.03s/it`（`2.18 → 2.15s/it`），但 **Steps 6/11/16 的 `+0.35–0.44s` 换档毛刺仍然存在**（证伪了“换档毛刺源于 Tile 未对齐”的猜测——真正根因是序列长度变化触发 PyTorch 缓存分配器重分配工作区）。这也进一步印证了**必须坚持 2 档离散平台而非每步变长**的必要性。

#### 升级 3：RoPE 中点相位插值（已核实 ComfyUI 源码排布）+ 通用多模态隔离契约
- **源码核实的 RoPE 排布与中点插值**：核对 ComfyUI 源码 `comfy/ldm/minimax/model.py::rope_rotation_table`（L149–155）确认，MiniMax H3 的 `rope_freqs` 实际以实数 **`[1, S, 1, rot_dim/2, 2, 2]`** 旋转矩阵 `[[cos θ, -sin θ], [sin θ, cos θ]]` 存储；且相邻潜帧时间步差 $\Delta t = 1$ 时最大旋转角 $\Delta\theta \le 1.0\text{ rad} \ll \pi$（$\cos(\Delta\theta/2) \ge 0.877 > 0$，无 $180^\circ$ 归零退化风险）。因此对合并位置取均值并沿 `dim=-1` 行归一化：
  $$R_{\text{mid}} = \text{Normalize}_{\text{dim}=-1}\!\left(\frac{R(\theta_a) + R(\theta_b)}{2}\right)$$
  实测开销 `< 0.05 ms`，数学上精确等价于两帧中点旋转角 $(\theta_a + \theta_b)/2$。
- **通用多模态区段同步与坐标平移**：
  解析 `layout.segments` 仅选中目标生成段 `kind == "video"`（`[va, vb)`），不假设 `vb == S`：使用布尔掩码 `vid_keep_mask = keep_mask[va:vb]` 对 `video` 段的逐 Token `mod_segments` 切片，并**对所有位于 `a >= vb` 的后续区段同步执行 `(a - n_merge, b - n_merge)` 坐标平移**（该严谨逻辑已实装在生产版 `ComfyUI-H3-M3Phase/m3_phase.py` 中）。

#### 升级 4：早期极端静态背景 4 帧级联压缩（长视频 80–160 帧专项倍增器）
在 `56 帧` 时 2 帧对合并已将中段序列压掉 `32.5%`；而当用户生成 `100–160 帧`（4–7 秒）长视频时，静止背景在连续 4 个潜帧间几乎完全不变。`v2` 在早期高噪声段（$\sigma_t \ge 0.75$）可选开启 **两级时序合并（Hierarchical 4-Frame Merge）**：对第一轮已合并的相邻静态对 $(m_{2q}, m_{2q+1})$ 再做一次高门槛（$\cos > 0.985$）二阶合并，记录二阶半差值 $\delta^{(2)}$ 并在出 `block[40]` 时逆序两级精确还原（属长视频场景理论推算，待后续 120+ 帧实测验证）。

#### 升级 5：Windows WDDM 自动显存守卫（口径统一校准确认为 `3.50 GB`）
统一按 ComfyUI `--reserve-vram` 的真实语义（**为非模型工作区保留的物理显存下限**）定义公式，使公式、正文与代码三者严格自洽：
$$H_{\text{reserve}}(\text{GB}) = \operatorname{clip}\!\Big(W_{\text{act}}(S) + \mathbb{I}_{\text{sparse}}\cdot W_{\text{sol}}(S) + M_{\text{os}} + M_{\text{margin}},\;\; 0,\;\; 0.35\,V_{\text{phys}}\Big)$$
- **实测锚定系数校核**（RTX 5070 Ti $V_{\text{phys}} = 16.0\text{ GB}$、Windows WDDM、`NVFP4-HQ` $M_{\text{model}} = 14.44\text{ GB}$、768p/56f $S = 17,357$、`use_sparse=True`）：
  - 稠密激活缓冲 $W_{\text{act}}(17357) = 1.40 + 0.35 \times 1.0 = \mathbf{1.75\text{ GB}}$
  - `sol-attn` 稀疏额外工作区 $W_{\text{sol}}(17357) = 0.65 \times 1.0 = \mathbf{0.65\text{ GB}}$（两者合计 **`2.40 GB`**，与实测 `PeakAlloc = 2.37–2.47 GB` 精确吻合！）
  - Windows DWM/WDDM 桌面常驻开销 $M_{\text{os}} = \mathbf{0.80\text{ GB}}$（与空载 `nvidia-smi` 实测 `768 MiB` 精确吻合！）
  - 安全防抖余量 $M_{\text{margin}} = \mathbf{0.30\text{ GB}}$
  - **三方严格一致结果**：$H_{\text{reserve}} = 1.75 + 0.65 + 0.80 + 0.30 = \mathbf{3.50\text{ GB}}$！当 $M_{\text{model}} + H_{\text{reserve}} > V_{\text{phys}}$（如 `14.44 + 3.50 = 17.94 > 16.0`）时，自动提示/注入 `--reserve-vram 3.50`，将 `comfy-aimdo` 模型常驻上限安全封顶在 `~12.5 GB`；而在 24 GB 显卡上（`17.94 <= 24.0`）则无需强制降常驻权重。

### 5.2 经真机与源码校验的 `M3-Phase v2` 工程核心参考代码（PyTorch / ComfyUI Node）

```python
import math
import platform
import torch
import torch.nn.functional as F


def compute_safe_vram_reserve_gb(
    model_size_gb: float, seq_len: int, use_sparse: bool, total_vram_gb: float
) -> float:
    """Upgrade 5: Unified non-model VRAM reserve (--reserve-vram) matching measured 3.50 GB on 16GB Win10/11."""
    is_windows = (platform.system() == "Windows")
    scale = seq_len / 17357.0
    act_gb = 1.40 + 0.35 * scale                           # 1.75 GB @ 768p/56f
    sparse_ws_gb = (0.65 * scale) if use_sparse else 0.0   # +0.65 GB => 2.40 GB PeakAlloc (measured 2.37-2.47 GB)
    os_overhead = 0.80 if is_windows else 0.30             # 0.80 GB Windows DWM/WDDM (measured ~768 MiB idle)
    safety_margin = 0.30 if is_windows else 0.15
    reserve = act_gb + sparse_ws_gb + os_overhead + safety_margin  # Exact 3.50 GB @ 768p/56f Windows+Sparse
    if model_size_gb + reserve <= total_vram_gb:
        # Plenty of physical VRAM (e.g. 24GB/32GB GPU): no forced weight offload needed
        return 0.0
    return round(min(reserve, 0.35 * total_vram_gb), 2)


class M3PhaseV2Controller:
    """
    M3-Phase v2: Sigma-Driven Temporal Token Merging with Optional Replicate-Padded
    Laplacian Salience, Midpoint MM-RoPE, Strict 128-Tile Clamping & General Segment Shifting.
    """
    def __init__(
        self,
        m3_start: int = 6,
        m3_end: int = 40,
        ratio_hi: float = 0.70,
        ratio_mid: float = 0.45,
        sigma_hi: float = 0.65,
        sigma_lo: float = 0.30,
        lambda_struct: float = 0.0,   # Empirically calibrated: 0.0 default; 0.10-0.20 optional for static text/faces
        tile_align: int = 128,
    ):
        self.m3_start = m3_start
        self.m3_end = m3_end
        self.ratio_hi = ratio_hi
        self.ratio_mid = ratio_mid
        self.sigma_hi = sigma_hi
        self.sigma_lo = sigma_lo
        self.lambda_struct = lambda_struct
        self.tile_align = tile_align

    def get_ratio_from_sigma(self, sigma: float, total_steps: int) -> float:
        """Upgrade 2: Noise-level sigma_t driven 2-bucket quantized schedule."""
        if total_steps <= 6:
            return self.ratio_hi if sigma >= 0.94 else self.ratio_mid
        if sigma >= self.sigma_hi:
            return self.ratio_hi
        elif sigma >= self.sigma_lo:
            return self.ratio_mid
        return 0.0  # Final low-noise polish: 100% native tokens

    @staticmethod
    def _midpoint_rope(rope_a: torch.Tensor, rope_b: torch.Tensor) -> torch.Tensor:
        """Upgrade 3: Normalized midpoint rotation for ComfyUI H3 [1, S, 1, rot_dim/2, 2, 2] matrices."""
        # Verified in comfy/ldm/minimax/model.py::rope_rotation_table (real 2x2 [[c, -s], [s, c]]).
        # Adjacent frames have |d_theta| <= 1.0 rad << pi, so cos(d_theta/2) >= 0.877 (no antipodal cancellation).
        mid = 0.5 * (rope_a.float() + rope_b.float())
        norms = mid.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return (mid / norms).to(rope_a.dtype)

    def merge_tokens_v2(self, x, mod_segments, rope_freqs, layout, sigma: float, total_steps: int):
        ratio = self.get_ratio_from_sigma(sigma, total_steps)
        if ratio <= 0.0:
            return x, mod_segments, rope_freqs, layout, None

        # Upgrade 3: Strict omni-modal isolation — target video segment ONLY
        vid_seg = next((s for s in layout.segments if s[2] == "video"), None)
        if vid_seg is None:
            return x, mod_segments, rope_freqs, layout, None
        va, vb, _ = vid_seg
        _, T_lat, H_lat, W_lat, _ = layout.signature  # (text_len, latent_t, latent_h, latent_w, audio_t)
        # MiniMax H3 applies 2x2 spatial patchify in _frame_grid(latent_h, latent_w)
        H_p, W_p = H_lat // 2, W_lat // 2
        F_tok = H_p * W_p
        n_pairs = T_lat // 2
        if n_pairs < 1 or F_tok < 1 or (vb - va) != T_lat * F_tok:
            return x, mod_segments, rope_freqs, layout, None

        S, D = x.shape
        vid = x[va:vb].view(T_lat, H_p, W_p, D)
        v_a = vid[0 : 2 * n_pairs : 2]  # [n_pairs, H_p, W_p, D]
        v_b = vid[1 : 2 * n_pairs : 2]  # [n_pairs, H_p, W_p, D]

        # Upgrade 1A: Temporal Stability (Motion Gate)
        sim_temp = F.cosine_similarity(v_a.float(), v_b.float(), dim=-1)  # [n_pairs, H_p, W_p]

        # Upgrade 1B: Optional Spatial Structural Salience with REPLICATE padding (zero border artifact)
        if self.lambda_struct > 0.0:
            v_mid = 0.5 * (v_a.float() + v_b.float())                     # [n_pairs, H_p, W_p, D]
            v_nchw = v_mid.permute(0, 3, 1, 2)                            # [n_pairs, D, H_p, W_p]
            v_padded = F.pad(v_nchw, (1, 1, 1, 1), mode="replicate")
            v_smooth = F.avg_pool2d(v_padded, kernel_size=3, stride=1, padding=0)
            lap_energy = (v_nchw - v_smooth).norm(dim=1) / (v_nchw.norm(dim=1) + 1e-5)
            z_temp = (sim_temp - sim_temp.mean()) / (sim_temp.std() + 1e-5)
            z_struct = (lap_energy - lap_energy.mean()) / (lap_energy.std() + 1e-5)
            merge_score = (z_temp - self.lambda_struct * z_struct).reshape(-1)
        else:
            merge_score = sim_temp.reshape(-1)

        # Upgrade 2: Strict 128-tile alignment clamped to valid [S_min, S] even at ratio=1.0
        max_pairs = merge_score.numel()
        raw_merge = int(round(max_pairs * ratio))
        if self.tile_align > 1:
            s_min = S - max_pairs
            min_aligned_s = int(math.ceil(s_min / self.tile_align)) * self.tile_align
            desired_s = ((S - raw_merge) // self.tile_align) * self.tile_align
            target_s = min(S, max(min_aligned_s, desired_s))
            n_merge = max(0, min(S - target_s, max_pairs))
        else:
            n_merge = max(0, min(raw_merge, max_pairs))
        if n_merge <= 0:
            return x, mod_segments, rope_freqs, layout, None

        _, top_ids = torch.topk(merge_score, k=n_merge, largest=True, sorted=False)
        pair_k = top_ids // F_tok
        patch_p = top_ids % F_tok
        idx_a = va + (2 * pair_k) * F_tok + patch_p
        idx_b = va + (2 * pair_k + 1) * F_tok + patch_p

        keep_mask = torch.ones(S, dtype=torch.bool, device=x.device)
        keep_mask[idx_b] = False
        # Hard contract: every non-video segment before `va` and after `vb` is 100% untouched
        assert keep_mask[:va].all() and keep_mask[vb:].all(), "Omni-modal isolation violated!"

        diff_half = 0.5 * (x[idx_b] - x[idx_a])
        x_new = x.clone()
        x_new[idx_a] = 0.5 * (x[idx_a] + x[idx_b])
        keep_idx = torch.nonzero(keep_mask, as_tuple=False).squeeze(1)
        x_merged = x_new[keep_idx]

        # Upgrade 3: Midpoint RoPE interpolation at merged anchor positions
        rope_new = rope_freqs.clone()
        rope_new[:, idx_a] = self._midpoint_rope(rope_freqs[:, idx_a], rope_freqs[:, idx_b])
        rope_merged = rope_new[:, keep_idx]

        old_to_new = torch.empty(S, dtype=torch.long, device=x.device)
        old_to_new[keep_idx] = torch.arange(keep_idx.numel(), device=x.device)
        merged_pos_a = old_to_new[idx_a]

        # General segment update: handles trailing segments (a >= vb) safely without assuming vb == S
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
        state = dict(S=S, keep_idx=keep_idx, idx_a=idx_a, idx_b=idx_b,
                     merged_pos_a=merged_pos_a, diff_half=diff_half, orig_layout=layout)
        return x_merged, new_mod_segments, rope_merged, layout_proxy, state
```

### 5.3 `M3-Phase v2` 收益复盘与长期底层算子路线分离

> *注：下表严格区分 **已实测数据（Measured）**、**v2 原型已实测校准（Tested Prototype）** 与 **长期独立工程推算（Long-Term Projection）**。*

| 模块 / 方向 | 类别与状态 | 实测 / 预期速度影响（20 步 768p / 56f） | 实测 / 预期画质与音频影响 | 工程定位结论 |
| :--- | :---: | :---: | :---: | :--- |
| **v1 生产基线** (`NVFP4-HQ+Sparse+M3+Resv3.5`) | **Measured** | 赛车 `65.4s`（`2.35×` vs INT8）；口播 `61.67s`（`2.25×` vs NVFP4 Dense） | 口播 `LPIPS=0.2328`、`SSIM=0.7574`、音频 `Log-Mel Cos=0.9481`、`RMS r=0.9155` | **当前默认最优生产档** |
| **+ 升级 1：拉普拉斯双门控** (`replicate` pad) | **Tested (`λ=0.35`)** | 持平（`< 0.01s` 总开销） | 静态人像中心 ROI `SSIM +0.0198`、双场景音频 `Log-Mel Cos` 提升，但 `LPIPS +0.016~+0.036` | **降级为可选低权重开关**（默认 `0.0`，建议后续改接语义人脸探针） |
| **+ 升级 2：$\sigma_t$ 分桶 + 128-Tile 钳位** | **Tested** | Phase 2/3 稳态快 `0.02–0.03s/it`；换档 `+0.35s` 分配器尖峰仍在，总耗时持平 | 跨 4/8/20/50 步调度器泛化更稳 | 纳入 `v2` 工程标准实现 |
| **+ 升级 3：中点 RoPE + 通用段平移** | **Tested** | 持平（`< 0.05 ms`/步） | 消除半帧相位偏置，音频 `Log-Mel Cos` 在两场景均小幅改善 | 纳入 `v2` 工程标准实现 |
| **+ 升级 4：100+ 帧早期 4 帧级联压缩** | **Projected** | 56 帧关闭；100–160 帧长视频预计额外提速 `+12% ~ +20%` | 仅限高噪声极静态背景（待长视频实测验收） | 长视频专项可选特性 |
| **+ 升级 5：Auto-WDDM 显存守卫 (`3.50 GB`)** | **Verified** | 杜绝 `324.28s / 168.06s` 悬崖（最高 `4.96×` 止损） | 零画质影响 | 已落地至 ComfyUI 启动参数指南与自动化校验公式 |
| **独立长期方向：叠加 `SageAttention3` (FP4 核)** | **Long-Term R&D** | 若仅替换 Phase 1 前 5 步稠密注意力核，有望压缩 `~6–8s`；若与 `sol-attn` 稀疏核深度融合，总耗时理论可向 `~54–58s` 逼近 | 需独立验证 H3 注意力量化误差 | **独立于 `M3-Phase v2` 节点的长期底层算子项目**（稀疏核融合涉及底层 Triton/CUTLASS kernel 改写） |

---

## 6. 实战配置速查表、实验局限性与参考索引

### 6.1 RTX 5070 Ti (16 GB) Windows 生产级“黄金配置”

| 场景需求 | 推荐权重 | 启动参数（极其关键！） | 加速组合 | 768p / 56 帧统一热机实测耗时与指标 |
| :--- | :--- | :--- | :--- | :---: |
| **极速草稿 / 运镜抽卡（4 步 Turbo）** | `NVFP4-HQ` + 4-step Turbo LoRA | `--reserve-vram 3.5` | `sol-attn (tau=1.3, min_tokens=8192)` + `M3-Phase (turbo4_hq: 70→45→0%)` | **实测 `14.33s`（`2.17×`；`turbo4` 为 `13.92s`, `2.24×`）**<br>`PSNR=24.21 dB / LPIPS=0.2350 / AudLogMel=0.9845` |
| **电影级成片（20 步无 LoRA）** | `MiniMax-H3_Ref2VA-NVFP4-HQ` | **`--reserve-vram 3.5`** | `sol-attn (tau=1.3, start=0.2, min_tokens=8192)` + `M3-Phase20 (70→45→0%)` | **实测 `61.67s–65.4s`（`2.25×–2.35×`，中段 `2.18–2.29s/it`）**<br>口播 `LPIPS=0.2328 / AudLogMel=0.9481 / RMS r=0.9155` |
| **纯 INT8 底模用户（20 步无 LoRA）** | `minimax_h3_ref2va_pruned_int8_convrot` | 默认 DynamicVRAM | `sol-attn (tau=1.3, start=0.2, min_tokens=8192)` + `M3-Phase20 (70→45→0%)` | **实测 `76.47s`（`2.01×`，中段 `2.76s/it`）** |

> **关键叠加复现须知（切勿遗漏）**：
> 1. **必须将 `BlockSparseAttention.min_tokens` 设为 `8192`**：在 `1344×768 / 56f` 下，原始联合序列长度约为 `17,357`，但开启 70% `M3-Phase` 合并后会降至 `11,712`，**低于 ComfyUI `BlockSparseAttention` 的默认值 `12288`**。若未调低至 `8192`，稀疏注意力会在高合并步静默跳过，无法复现 `2.29s/it` 与 `65.4s` 的叠加成绩。
> 2. **稀疏模式兼容性**：`M3-Phase` 可与 `BlockSparseAttention` 的 `sol-attn` 与 `sla` 模式无缝正交叠加（无论节点先后顺序），但**不兼容 `vsa` 模式**（`vsa` 依赖完整未压缩的 3D `(T, H/2, W/2)` 网格）。
> 3. **插件安装与节点用法**：见仓库根目录 [README.md](../README.md)。

### 6.2 实验局限性与后续基准规划
1. **样本规模仍偏小**：目前系统实测覆盖 2 类典型互补场景（高动态夜景跑车 `seed=42` + 静态棚拍人像口播与背景文字牌 `seed=108`），尚未覆盖 10+ 随机种子的大样本统计置信区间，也未覆盖 100–160 帧超长视频与双人多语种对白场景。
2. **音频评估以客观频谱/包络为主**：表 2B 已补齐 32 kHz 潜变量余弦、Log-Mel 余弦与 10 ms 能量包络相关性（`r = 0.916`），但尚未引入 ASR 字错率（WER）或 SyncNet 口型置信度评分，后续将在多人对白测试集中补充。
3. **动态拉普拉斯保护需向语义级演进**：表 2B 证明纯低层特征拉普拉斯在固定配额下存在“保纹理边、挤微动平滑区”的权衡，后续若要进一步降低特写人像 `LPIPS`，更合理路径是接入 `H3-Hourglass` 同类的超轻量级人脸/文字语义探针而非提高拉普拉斯权重。

### 6.3 本仓库复现资产索引（相对路径）
- **核心图表与脚本**：
  - `./plot_benchmarks.py`
  - `./h3_speed_quality_pareto.png`
  - `./h3_step_latency_profile.png`
  - `./h3_vram_and_rank_anatomy.png`
- **多场景音画 + LPIPS 复测资产**：
  - `./exp_audit_verify.py` ｜ `./compute_lpips.py` ｜ `./audit_results.json`
  - `./audit_portrait_text_20step.png`（20 步静态口播人像 + `'MINIMAX H3 STUDIO 2026'` 文字牌 1:1 放大对照图）
  - `./audit_car_4step_compare.png`（4 步统一热机赛车对照图）
- **历史探索实验归档清单**（本地完整日志保留于实验归档目录，公开发布版已脱敏去除个人本机路径）：
  - Gen 1 权重谱分析：`exp_pmsm_vs_neon.py` / `exp_out.txt`
  - Gen 2 激活谱与 OASF：`exp_real_activations_h3.py` / `exp_real_out.txt` / `exp_ab_768p_out.txt`
  - Gen 3 & Gen 4 4 步探索：`exp_m2_m3_out.txt` / `exp_m3_sweep_out.txt`
  - Gen 4 20 步 INT8 / NVFP4-HQ / WDDM 修复：`exp_20step_out.txt` / `exp_nvfp4_out.txt` / `exp_nvfp4_resv.txt`

### 6.4 参考文献与开源项目
1. **MiniMax H3**: MiniMaxAI, *MiniMax-H3 Open-Weights Omni-Modal Video-Audio Generation Model*, Hugging Face `MiniMaxAI/MiniMax-H3`.
2. **ComfyUI-H3-Hourglass**: alisson-anjos, *ComfyUI-H3-Hourglass* (Hourglass Token Merging + `face_probe.safetensors` for MiniMax-H3), https://github.com/alisson-anjos/ComfyUI-H3-Hourglass
3. **HDiT**: K. Crowson, S. A. Baumann, A. Birch et al., *Scalable High-Resolution Pixel-Space Image Synthesis with Hourglass Diffusion Transformers*, ICML 2024, https://arxiv.org/abs/2401.11605
4. **ToMe & ToMeSD**: D. Bolya et al., *Token Merging: Your ViT But Faster*, ICLR 2023, https://arxiv.org/abs/2210.09461; D. Bolya & J. Hoffman, *Token Merging for Fast Stable Diffusion*, CVPR 2023W, https://arxiv.org/abs/2303.17604 (https://github.com/dbolya/tomesd)
5. **VidToMe**: X. Li et al., *VidToMe: Video Token Merging for Zero-Shot Video Editing*, CVPR 2024, https://arxiv.org/abs/2312.10656 (https://github.com/VISION-SJTU/VidToMe)
6. **DaTMe**: S. Cha et al., *Which Tokens to Merge? Diffusion Dynamics for Efficient Image Generation*, NeurIPS, https://arxiv.org/abs/2610.22370 (https://github.com/SeungJuCha/DaTMe)
7. **ToMA**: W. Lu et al., *ToMA: Token Merge with Attention for Diffusion Models*, https://arxiv.org/abs/2509.10918 (https://github.com/WenboLuu/ToMA)
8. **TAPE**: S. Li, Y. Sui, J. Ran, B. Yuan, Y. Dai, X. Tang, *Temporal Aware Pruning for Efficient Diffusion-based Video Generation*, https://arxiv.org/abs/2605.17837
9. **PARE**: Y. Wang et al., *PARE: Pruning and Adaptive Routing for Efficient Video Generation*, NeurIPS, https://arxiv.org/abs/2605.27336
10. **TeaCache**: F. Liu et al., *Timestep Embedding Tells: It's Time to Cache for Video Diffusion Model*, https://arxiv.org/abs/2411.19108 (https://github.com/ali-vilab/TeaCache)
11. **Radial Attention**: X. Li et al. (MIT HAN Lab), *Radial Attention: $O(n \log n)$ Sparse Attention with Energy Decay for Long Video Generation*, https://arxiv.org/abs/2506.19852 (https://github.com/mit-han-lab/radial-attention)
12. **Sparse VideoGen (SVG & SVG2)**: H. Xi et al., *Sparse VideoGen: Accelerating Video Diffusion Transformers with Spatial-Temporal Sparsity*, https://arxiv.org/abs/2502.01776; *Sparse VideoGen2*, NeurIPS Spotlight, https://arxiv.org/abs/2505.18875 (https://github.com/svg-project/Sparse-VideoGen)
13. **Sol-Attn & Sol Video Inference Engine**: NVIDIA / NVlabs, *Sol-Attn: Accelerating Video Generation Inference via On-the-Fly Attention Sparsification*, https://arxiv.org/abs/2607.24027; *Sol Video Inference Engine*, https://arxiv.org/abs/2606.23743
14. **SageAttention 1 / 2 / 2++ / 3**: J. Zhang et al. (`thu-ml`), https://arxiv.org/abs/2410.02367, https://arxiv.org/abs/2411.10958, https://arxiv.org/abs/2505.21136, NeurIPS Spotlight (Blackwell FP4) https://arxiv.org/abs/2505.11594 (https://github.com/thu-ml/SageAttention)
