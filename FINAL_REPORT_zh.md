# Wan2.1 TC-STA / Adaptive 课题结题报告

**更新时间**：2026-10-25
**代码与结果**：`/root/wan_srtp/adaptive_multiroute_experiment/`、`/root/wan_srtp/correspondence_sta_experiment/`
**基准**：Wan2.1-T2V-1.3B，832×480，81 帧，50 步，CFG 6，shift 8，A800-80GB

---

## 0. 一页结论

| 问题 | 结论 |
|---|---|
| 视频里的横条 / 右侧彩虹色带是什么？ | 不是实现 bug，是**每层被窗口化的 head 太多**导致的模型级崩坏 |
| 有没有"安全"的稀疏度？ | 有，且边界很陡：每层 ≤ ~3 个 local head（有效 QK ≥ 78%）时画面干净；≥4 个就开始崩 |
| 安全配置的质量？ | 三条 prompt 平均 SSIM 0.710 / PSNR 18.6 / RMSE 30.6（对 Full）；原默认配置只有 0.590 且画面是坏的 |
| 安全配置省多少时间？ | 去噪 177.95 s vs dense 185.82 s（**−4.1%**）；去掉冗余锚点后 174.84 s（**−5.9%**） |
| 结论有多稳？ | 2 seed × 3 prompt = 6 条视频，画面全部干净；两套配置配对检验 p=0.175（不可区分） |
| 端到端（墙钟）呢？ | ≈ 持平（308.9 s vs 官方 311.0 s）。attention 只占去噪 30%、墙钟 18% |
| 能不能更快？ | 不能靠"再砍 head/window"。要动 FFN/交叉注意力（去噪的 70%）或 133 s 固定开销 |

**一句话**：这套"离线标定 + 窗口化 head"的稀疏注意力，在本模型上能安全兑现的加速上限约为**去噪 6% / 墙钟 1%**；
原交接文档里"有效 QK 50%"的配置在视觉上是损坏的，不能作为质量结论的依据。

---

## 1. 研究问题

给 Wan2.1-T2V-1.3B 的 self-attention 找质量与速度的折中：
每层 12 个 head、32760 个 token，全注意力昂贵；STA 的做法是离线为每个 (去噪步, 层, head) 选一个固定窗口
或保留 full，推理时窗口不随内容变化。TC-STA 在此基础上加入"在线时序对应锚点 + 空间扩窗方向选择"，
Adaptive 再把"只选一个方向"放宽到"按不确定度选 1/2/3 个方向"。

本报告的增量不是再发明一种路由，而是**把这条路线到底能走多远量化清楚**，并给出可用的工作点。

---

## 2. 交付物

### 2.1 代码

| 文件 | 作用 |
|---|---|
| `correspondence_hybrid_flex_fast.py` | mask 等价的生产快路径（head 分桶 + 路由并集重建），与参考实现逐位一致 |
| `run_correspondence_wan.py` | 入口：新增 `--local-head-cap` / `--all-full` / `--min-temporal-window` / `--dynamic-windows` / `--fast-path` |
| `build_stepped_strategy.py` | 按任意阈值 / 任意 step 调度重建策略 |
| `build_robust_strategy.py` | 用 mean / max / p90 / mean+K·std 聚合 16 条标定 prompt 的误差 |
| `analyze_variants.py`、`analyze_caps.py`、`analyze_seeds.py` | 配置矩阵、上限扫描、seed 统计 |
| `profile_fast_path.py` | 逐层"稀疏 vs dense"实测（CUDA 同步取中位数） |
| `make_pareto.py` | 质量-耗时前沿图 |
| `run_clean_default.sh` | 推荐配置一键复现（`ANCHORS=quality\|speed`） |
| `test_fast_path_equivalence.py` | 快路径等价性回归（12 组合，0 失败） |

### 2.2 结果目录

```
adaptive_multiroute_experiment/
├── benchmark_multi_prompt/        full / sta / tcsta / adaptive / fast 四套视频 + analysis_four_way
├── benchmark_ablation/            多路路由（无 full-head 削减）消融
├── benchmark_final/               多路 + 无削减 + fast path
├── benchmark_control/allfull/     dense 对照（同一桥接、全 head 满注意力）
├── benchmark_cap/                 阈值/上限矩阵（mse002, th003, th004, cap4/6/8, dynonly, noanchor, early535 ...）
├── benchmark_clean_default/       推荐配置产物 + pareto.png
└── benchmark_seeds/               第二 seed 的成对实验
```

---

## 3. 证据链（一）：先证明不是 bug

三条独立验证，全部通过：

1. **flex vs 逐 tile 参考实现**（真实 32760 token、bf16）：窗口 `(1,2,2)` max|Δ|=0.0039，`(5,3,5)` max|Δ|=0.00098；
   最右列 token 与内部同量级，**没有边缘异常**。
2. **全窗 `(7,6,13)` flex vs dense SDPA**：max|Δ|=0.126、mean=0.009（bf16 累积量级），
   误差在 13 个 w-tile 上均匀（0.0088–0.0092）。
3. **all-full 桥接**（所有 head 强制 full 跑完 50 步）：画面干净，对官方 Full 的 SSIM 0.906 / PSNR 26.75 dB，
   差异只是扩散轨迹分叉。

因此后续所有质量问题都归因于**掩码策略**，不是打包/索引/写回。

---

## 4. 证据链（二）：可用稀疏度边界

同一 prompt（sports_car）、同一 seed（1234），只改策略：

| 配置 | local heads/层 | 有效 QK | SSIM | PSNR | 画面 |
|---|---:|---:|---:|---:|---|
| dense（all-full） | 0 | 100% | 0.9056 | 26.75 | 干净 |
| `mse_0p02` | 2.76 | 78.3% | 0.7301 | 18.65 | **干净** |
| `cap4` | 2.90 | ~77% | 0.6857 | 16.97 | **干净** |
| 阈值 0.03 | 3.39 | ~75% | 0.7262 | 18.60 | **干净** |
| 阈值 0.04 | 4.02 | ~72% | 0.7020 | 17.13 | 干净但糊 |
| `cap6` | 4.24 | ~70% | 0.6318 | 14.21 | 横条 + 色带 |
| `mse_0p05` | 4.46 | — | — | — | （介于两者之间，未单独跑） |
| `late002`（后期收紧） | 4.67 | ~68% | 0.6130 | 13.69 | 横条 + 色带 |
| `mse_0p1`（原默认） | 6.10 | 51.3% | 0.6015 | 13.66 | 横条 + 色带 |
| `cap8` | 5.31 | ~58% | 0.5929 | 13.42 | 横条 + 色带 |
| `dynfix`（(2,2,2) 保窗） | 6.10 | — | 0.5867 | 13.53 | 横条 + 色带 |

**边界在 4.0–4.2 之间翻转**，且换用"跨 prompt 最坏情形"的 head 选择准则（`max`/`p90`）也推不动
（4.18 干净 / 5.21 崩）——说明限制来自"掉了多少上下文"，不是"选哪些 head"。

另外两条负结果：

- **前 12 步不能稀疏**：把那 12 步全部改成 `(5,3,5)`，去噪 167.45 s（−10%），但 PSNR 只剩 **6.51 dB**。
- **后期收紧也没用**：把 step 35–49 的阈值收紧到 0.02（step49 从 9.6 个 local head 降到 5.0），仍然是坏画面。

---

## 5. 证据链（三）：时间到底花在哪

串行、无并发，sports_car：

| 配置 | 去噪 | 墙钟 |
|---|---:|---:|
| dense（all-full 桥接） | 185.82 s | 320.37 s |
| `mse_0p02` | 178.25 s | 310.98 s |
| `mse_0p02` + 去固定锚点 | **174.43 s** | 306.18 s |
| 官方 `generate.py` full | — | 308.26 s |

墙钟分解：

```
320 s
├─ 133 s  固定开销（进程启动 + 权重加载 + VAE 解码）   43%
└─ 186 s  去噪
   ├─ ~55 s  self-attention（稀疏化唯一能影响的）       30%
   └─ ~131 s FFN / 交叉注意力 / norm
```

逐层实测（同一层跑稀疏 vs 强制 dense，CUDA 同步取中位数）：**每个 local head 约省 1.7 ms，
但每层走局部路径固定要付约 2.6 ms 开销**；2 个 local head 时基本白干。
这解释了为什么 22% 的 QK 节省只兑现成 4% 的去噪时间。

---

## 6. 可用配置与指标

### 6.1 质量（三条 prompt，seed 1234；seed 5678 见第 7 节）

| prompt | SSIM（质量优先） | SSIM（速度优先） | PSNR | RMSE |
|---|---:|---:|---:|---:|
| sports_car | 0.7301 | 0.7319 | 18.65 / 18.63 | 29.80 / 29.86 |
| station_walk | 0.6582 | 0.6540 | 16.28 / 16.24 | 39.11 / 39.32 |
| ocean_lighthouse | 0.7426 | 0.7344 | 21.00 / 20.69 | 22.73 / 23.54 |
| **均值** | **0.7103** | **0.7068** | 18.64 / 18.52 | 30.55 / 30.91 |

### 6.2 耗时（串行）

| prompt | 质量优先 | 速度优先 |
|---|---:|---:|
| sports_car | 178.25 s | 174.43 s |
| station_walk | 177.59 s | 175.24 s |
| ocean_lighthouse | 178.00 s | 174.85 s |
| **均值** | **177.95 s** | **174.84 s（−1.75%）** |

### 6.3 与旧配置的对比

| 指标 | 原默认（0p1 + Adaptive） | 推荐（0p02） |
|---|---:|---:|
| SSIM | 0.5897（画面损坏） | **0.7103（干净）** |
| PSNR | 14.97 | **18.64** |
| RMSE | 46.97 | **30.55** |
| 去噪 | 160.4 s | 178.0 s |

**结论**：原默认配置的"速度优势"是用画面换来的，不能算数。推荐配置慢 11%，
但它是唯一一个画面干净的配置组。

---

## 7. seed 稳健性

**方法学注意**：每条生成必须和**同 seed** 的 Full 比。第一次做 seed 研究时我误用了 seed 1234 的 Full
去比 seed 5678 的生成，得到 PSNR 6.6 dB 的"灾难"——其实是两个完全不同的样本（一个是远景、一个是特写），
画面本身是干净的。补跑 seed 5678 的 Full 后重算，结论完全不同。

seed 5678 的三条稀疏视频与对应 Full 的抽帧对比见
`adaptive_multiroute_experiment/benchmark_seeds_5678_sheet.png`（每组上为 Full、下为稀疏），画面均无横条/色带。

### 7.1 配置差异（同 prompt、同 seed 成对比较）

| seed | prompt | SSIM anchors | SSIM noanchor | ΔSSIM | ΔPSNR |
|---|---|---:|---:|---:|---:|
| 1234 | sports_car | 0.7301 | 0.7319 | +0.0018 | −0.016 |
| 1234 | station_walk | 0.6582 | 0.6540 | −0.0041 | −0.046 |
| 1234 | ocean_lighthouse | 0.7426 | 0.7344 | −0.0082 | −0.306 |
| 5678 | sports_car | 0.7298 | 0.7264 | −0.0034 | −0.082 |
| 5678 | station_walk | 0.6518 | 0.6522 | +0.0004 | +0.004 |
| 5678 | ocean_lighthouse | 0.7511 | 0.7505 | −0.0006 | −0.033 |

配对检验（n=6）：**ΔSSIM = −0.0024 ± 0.0037，t = −1.58，p = 0.175** → 两套配置在统计上不可区分。
因此"去掉固定锚点省 1.75% 去噪"是一条**质量中性的**优化，可以放心采用。

### 7.2 跨 seed / 跨 prompt 的波动

| 配置 | SSIM 均值 | 标准差 | 最小 | 最大 | n |
|---|---:|---:|---:|---:|---:|
| 质量优先 | 0.7106 | 0.0439 | 0.6518 | 0.7511 | 6 |
| 速度优先 | 0.7082 | 0.0434 | 0.6522 | 0.7505 | 6 |

**prompt 之间的波动（sd 0.044）比两套配置的差异（0.0024）大 18 倍**——
这说明：在这个任务上，任何小于 0.01 的 SSIM 差异都不该被当成方法优劣的证据，
除非做多 prompt × 多 seed 的配对检验。第一轮报告里"Adaptive 比 TC-STA 好 0.0026"这类结论，
按这个标准是不成立的。

---

## 8. 负结果清单（对结题同样重要）

1. 继续降低阈值（更激进）→ 画面损坏，且不可用后期补偿挽救。
2. 换更严格的 head 选择准则（max/p90）→ 边界不动。
3. 前 12 步稀疏 → 灾难性。
4. 边界窗口"截断 → 平移"的猜想：实测窗口 key 数左右对称（`(5,3,5)` 名义 75，均值 50.1，左右都是 33.1），
   解释不了"只有右侧有色带"，因此没有继续走这条线。
5. `--offload_model False`（80 GB 卡）只省 1.5%，不是杠杆。
6. 快路径的 CPU 侧优化单层能省 11%，但端到端只有 1.1%（GPU-bound，CPU 节省被重叠掉）。

---

## 9. 局限

1. 所有质量结论基于 3 条 prompt、1–2 个 seed，指标是"对 Full teacher 的像素接近度"，
   与主观质量不完全一致；定量结论以相对比较为准。
2. 标定只覆盖 step ≥ 12（原始 16 条 prompt × 38 步）。前 12 步没有标定数据，
   本轮只能证明"全窗稀疏不行"，未证明"少量 head 稀疏也不行"。
3. 未做 VBench 等感知指标；`VBench` 环境存在但未跑。
4. 桥接实现比官方 `generate.py` 慢约 4%（dense 对照 320 s vs 官方 308 s），
   所以"相对官方基线"的加速要再打个折。

---

## 10. 复现

```bash
cd /root/wan_srtp
export PYTHONPATH=$PWD:$PWD/correspondence_sta_experiment/code

# 1) 推荐配置（质量优先），三条 prompt
bash adaptive_multiroute_experiment/run_clean_default.sh
ANCHORS=speed bash adaptive_multiroute_experiment/run_clean_default.sh   # 速度优先

# 2) dense 对照
bash adaptive_multiroute_experiment/scripts/run_timing.sh

# 3) 快路径等价性（应输出 failures: 0，max_abs_error: 0.0）
python correspondence_sta_experiment/code/test_fast_path_equivalence.py \
  --strategy sta_calibration_50/strategies/sta_strategy_mse_0p02.json \
  --steps 23 40 49 --layers 0 6 23 28 --repeats 5

# 4) 阈值/上限矩阵与前沿
python adaptive_multiroute_experiment/analyze_variants.py
python adaptive_multiroute_experiment/make_pareto.py

# 5) seed 统计（需要同时存在 seed 5678 的 Full 与两次稀疏生成）
bash adaptive_multiroute_experiment/scripts/run_seed_anchors.sh
bash adaptive_multiroute_experiment/scripts/run_seed_noanchor.sh
bash adaptive_multiroute_experiment/scripts/run_full_seed.sh sports_car 5678   # 另两条同理
python adaptive_multiroute_experiment/analyze_seeds.py
```
