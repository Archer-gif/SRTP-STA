# TC-STA / Adaptive 课题续接报告（2026-10-24）

> 接 `HANDOFF_TC_STA_ADAPTIVE.pdf`。本报告只记录**本次实际跑出**的数字与代码改动，路径与命令均可复现。
> 服务器：`srtp`（117.50.190.113:23，root），A800-80GB，Ubuntu 22.04.5，torch 2.13.0+cu132。
> 生成配置固定：832×480、81 帧、50 步、CFG 6、shift 8、seed 1234。

## 0. 本次做了什么（TL;DR）

| # | 内容 | 结果 |
|---|---|---|
| 1 | 补齐交接文档缺失的 **TC-STA production × 3 prompt** 基线 | 完成，`tcsta_production.mp4` |
| 2 | 四路成对对比 STA / TC-STA / Adaptive | STA→TC-STA 大幅提升；TC-STA→Adaptive 几乎无收益 |
| 3 | **归因消融**：把 Adaptive 拆成「多路路由」和「200-point 削减」 | 多路路由有效（+0.0070 SSIM）；200-point 削减不划算 |
| 4 | 实现 **mask 等价 fast path**（head 分桶 + 路由并集重建） | 输出逐位一致，端到端 denoise −1.1% |
| 5 | **视觉复核**：发现所有稀疏变体存在严重横条/边缘色块 | PSNR 仅 12–14 dB；已排除打包索引 bug |

---

## 1. 四路对比（3 条 prompt 均值，相对 Full teacher）

| 方法 | RMSE↓ | PSNR↑ | SSIM↑ | 时序SSIM↑ | 纯去噪↓ | 墙钟↓ |
|---|---:|---:|---:|---:|---:|---:|
| STA 0.1 production | 52.155 | 14.069 | 0.55237 | 0.75612 | 151.16 s | 285.73 s |
| **TC-STA production**（本次新增） | 46.959 | 14.959 | 0.58712 | **0.76597** | 160.72 s | 296.35 s |
| Adaptive production | 46.968 | 14.968 | 0.58970 | 0.75617 | 160.41 s | 292.70 s |
| Adaptive + fast path（本次新增） | 46.968 | 14.968 | 0.58970 | 0.75617 | **158.64 s** | 294.60 s |
| 多路路由，不做削减（本次新增） | 46.690 | 15.020 | 0.59412 | 0.75970 | 162.20 s | 296.80 s |
| **推荐组合：多路 + 无削减 + fast path** | **46.690** | **15.020** | **0.59412** | **0.75970** | **158.66 s** | **292.77 s** |

逐 prompt：

| prompt | STA SSIM | TC-STA SSIM | Adaptive SSIM | STA RMSE | TC-STA RMSE | Adaptive RMSE |
|---|---:|---:|---:|---:|---:|---:|
| sports_car | 0.5467 | **0.5964** | 0.5921 | 61.20 | **52.26** | 53.77 |
| station_walk | 0.4898 | 0.5147 | **0.5176** | 60.59 | 56.70 | **55.60** |
| ocean_lighthouse | 0.6205 | 0.6503 | **0.6594** | 34.68 | 31.92 | **31.53** |

**结论 1**：STA → TC-STA 的收益是稳的：SSIM +0.0348、RMSE −9.96%、PSNR +0.89 dB，代价 denoise +6.3%（151.2 → 160.7 s）。

**结论 2**：TC-STA → Adaptive **不是稳的**。均值 SSIM +0.0026 全靠 ocean 拉着；在 sports_car 上 Adaptive 反而比 TC-STA 差 0.0038。速度上两者没有差别（denoise −0.19%，墙钟 292.7 vs 296.4 s 属噪声），时序 SSIM 则三条全部下降（均值 −0.0098）。

> 这与交接文档里「Adaptive 相对 TC-STA 有跨场景收益」的印象不符——那份结论只在 Victorian 单条 prompt 上成立。

---

## 2. 归因消融：多路路由 vs 200-point full-head 削减

Adaptive = **多路路由**（Top-1/2/3 并集） + **离线削减 200 个 full 点**。这两个改动之前没有被分开验证。本次补上「只有多路路由、不做削减」这一格：

| 配置 | SSIM（均值） | 时序 SSIM | RMSE | denoise |
|---|---:|---:|---:|---:|
| TC-STA（单路，无削减） | 0.58712 | 0.76597 | 46.959 | 160.72 s |
| **多路路由，无削减** | **0.59413** | 0.75970 | 46.69 | 162.20 s |
| Adaptive（多路 + 削减） | 0.58970 | 0.75617 | 46.968 | 160.41 s |

逐 prompt 的多路增量（相对 TC-STA）：

| prompt | SSIM Δ | RMSE 变化 | 时序 SSIM Δ | denoise Δ |
|---|---:|---:|---:|---:|
| sports_car | **+0.0051** | 52.26 → 52.94 | +0.0008 | +0.81% |
| station_walk | **+0.0045** | 56.70 → 55.76 | −0.0109 | +0.97% |
| ocean_lighthouse | **+0.0114** | 31.92 → 31.38 | −0.0087 | +0.98% |

**结论 3**：多路路由本身是**有效**的（三条 prompt SSIM 全涨，均值 +0.0070），代价只有 ~0.9% 去噪时间。

**结论 4**：那 200-point 削减等于「用 0.0044 平均 SSIM 换 1.2% 速度」——而本次的 fast path 用**零质量代价**就能拿到 1.1%。所以**建议取消 full-head 削减**，把速度交给实现层拿。

**结论 5（最终配置）**：把「多路路由 + 不做削减 + fast path」组合起来实跑三条 prompt，得到：

| 对比对象 | SSIM | RMSE | 时序 SSIM | denoise |
|---|---:|---:|---:|---:|
| vs STA | +0.0418 | −10.5% | +0.0036 | +5.0% |
| vs TC-STA | +0.0070 | −0.6% | −0.0063 | **−1.3%** |
| vs Adaptive（当前推荐） | **+0.0044** | **−0.6%** | +0.0035 | **−1.1%** |

即：相对当前推荐的 Adaptive，**质量更高、速度更快**，这是本次给出的新默认配置（`benchmark_final/`）。
代价是时序 SSIM 仍低于 TC-STA（−0.0063），但已高于 STA 和 Adaptive。

---

## 3. Fast path：mask 等价的两处改写

新文件 `correspondence_sta_experiment/code/correspondence_hybrid_flex_fast.py`，用 `--fast-path` 启用。两处改动都**不改变任何路由决策**：

1. **Head 分桶**：原实现无论本层有几个 local head，都把 head 维度补齐到 12，于是「4 个 local head 的层」也要付 12 个 head 的 FlexAttention 计算量。fast path 只补到 `(4, 8, 12)` 的下一个桶。
   - 实测分布（3000 次调用）：每个 layer-call 的 local head 数均值 6.24；补到 12 的空转率 92%，分桶后降到 16%。
2. **路由并集重建**：原实现为并集构造 `[B, H, 3, tiles, keys]` 的 `route_ids` 再拼接、排序（宽度约 3×）。由于三条路线都是缓存并集几何的子集，改为对 membership 做 OR、再在（已排序的）并集 id 上压缩，中间张量窄 3 倍，省掉一次大排序。

### 等价性证据

`test_fast_path_equivalence.py`，12 个 (step, layer) 组合覆盖 4–12 个 local head 的全部情形：

- 可见 key 集合（按 counts 截断后逐元素比较）：**12/12 完全一致**
- 输出张量：`max_abs_error = 0.0`、`different_values = 0`，即**逐位相同**
- 端到端视频指标：SSIM / RMSE / 时序 SSIM 与 Adaptive 完全一致（差值 0.00000）

### 收益

- 单层调用中位加速 **11.2%**；6–7 个 local head 的层 **9–17%**（分桶起作用），10–11 个 local head 的层 3–5%（只有并集重建起作用）
- 端到端 denoise **160.41 → 158.64 s（−1.1%）**

**为什么端到端只有 1% 而不是 11%**：production 的去噪循环是 GPU-bound，fast path 省下的主要是 CPU 侧算子与调度，会和 GPU 执行重叠掉；真正减少的 GPU 工作量只有"空转 head"那一块。这解释了为什么继续抠 Python 开销的边际收益很低——下一步要动就动 GPU 工作量（窗口/head 数），或者动算子融合。

---

## 4. 视觉复核：所有稀疏变体都有严重损坏（重要）

报告里的 PSNR 只有 12–15 dB，这个量级不可能是"轻微 tile 伪影"。逐帧抽图确认：

- `full.mp4` 干净；`sta / tcsta / adaptive / fast` 四条都存在**整幅横条错位**和**右侧约 1 个 tile 宽的彩虹色带**。
- 逐帧 PSNR（sports_car，相对 Full）：TC-STA 11.58–15.69 dB（均值 13.89），STA 10.43–14.55 dB（均值 12.50）。
- 误差不是均匀分布，而是**按 tile 行列结构化**：列 46–51（最右侧 6 个 token 列）误差 58–61，内部约 20；行 19–22、25–29 误差 40–60，行 16–17 只有 15。

**已排除实现 bug**（两项独立证据）：

1. 用全窗 `(7,6,13)` 跑 `fixed_flex_attention` 与 dense SDPA 对比（真实 32760 token、bf16）：`max_abs_diff = 0.126`、`mean = 0.009`，属 bf16 累积误差量级。
   该误差在 13 个 w-tile 上完全均匀（0.0088–0.0092），在 6 个 h-tile 上单调轻微下降（0.0112→0.0069），**没有边缘集中**。
2. 打包/解包、块掩码索引由 `test_saswa_flex.py` + 上述全窗实验共同覆盖，token 没有被错排。

**主因判断**（部分待验证）：

1. mask 策略过于激进，这是主因。按 strategy，最后几个 step 每层 12 个 head 里有 10–11 个被限制到小窗（全 50 step 平均只有 3.12 个 full head/call）。这些 head 看到的是被截断的注意力，误差经 VAE 解码放大成横条。
2. 边界截断的影响比预想小。实测窗口 key 数（tile 数）：`(5,3,5)` 名义 75，平均只有 50.1，边角 24.9，但**左右对称**（left = right = 33.1），所以截断本身解释不了"只有右侧有色带"。
3. 因此右侧色带需要单独实验定位：把边缘 tile 改成"窗口平移取完整窗"再跑一次，看色带是否消失。这是下一步最便宜的一个验证。

**含义**：现有所有"质量提升"都是在严重退化区间里的相对改善；SSIM/PSNR（对 Full）这个指标**低估**了视觉损坏的严重性。要交付可看的视频，必须先解决边界窗口与晚期 local head 比例。

---

## 5. 建议的下一步（按收益排序）

1. **新默认配置（已跑通，可直接用）**：基础策略（不做 full-head 削减）+ 多路路由 + fast path。
   实测 SSIM 0.59412、denoise 158.66 s、墙钟 292.77 s；比当前推荐的 Adaptive 高 0.0044 SSIM 且快 1.1%。
   入口：`run_multi_prompt_fast.sh` 里把 `--sta-strategy` 换成 `sta_calibration_50/strategies/sta_strategy_mse_0p1.json`（即本次 `benchmark_final` 的做法）。
2. **边界窗口改为平移而非截断**（边缘 tile 用最近的完整窗），目标是消掉右侧/下侧的色带。改动小、零额外计算量，建议先做。
3. **给 local head 数量设上限 / 按 layer 重标定**：晚期 11/12 太激进。用"视觉检查 + 指标"双判据重做 16 prompt 标定，而不是只看逐帧 MSE。
4. 之后再考虑算子级优化（pack→flex→unpack 融合、避免重复打包）；本次 profile 表明单靠 Python 侧优化已接近收益上限。

---

## 6. 产物与复现

```
adaptive_multiroute_experiment/
├── run_multi_prompt_tcsta.sh          # 本次新增：TC-STA production × 3 prompt
├── run_multi_prompt_fast.sh           # 本次新增：Adaptive + fast path × 3 prompt
├── analyze_multi_prompt_tcsta.py      # 本次新增：四路成对评测（CSV/JSON/对比图）
├── benchmark_multi_prompt/            # full / sta / tcsta / adaptive / fast 五套视频
│   └── analysis_four_way/             # 本次生成：四路指标 + comparison.png
├── benchmark_ablation/                # 本次新增：多路路由（无削减）消融
└── benchmark_final/                   # 本次新增：推荐组合（多路 + 无削减 + fast path）

correspondence_sta_experiment/code/
├── correspondence_hybrid_flex_fast.py # 本次新增：mask 等价 fast path
└── test_fast_path_equivalence.py      # 本次新增：等价性 + 计时
```

复现命令：

```bash
# 等价性（12 组合，应输出 failures: 0，max_abs_error: 0.0）
cd /root/wan_srtp && PYTHONPATH=/root/wan_srtp:/root/wan_srtp/correspondence_sta_experiment/code \
  /usr/local/miniconda3/envs/py312/bin/python correspondence_sta_experiment/code/test_fast_path_equivalence.py \
  --strategy sta_calibration_50/strategies/sta_strategy_mse_0p1.json \
  --steps 23 40 49 --layers 0 6 23 28 --repeats 5

# 四路评测
cd /root/wan_srtp && PYTHONPATH=/root/wan_srtp:/root/wan_srtp/correspondence_sta_experiment/code \
  /usr/local/miniconda3/envs/py312/bin/python adaptive_multiroute_experiment/analyze_multi_prompt_tcsta.py \
  --benchmark-dir adaptive_multiroute_experiment/benchmark_multi_prompt \
  --out-dir adaptive_multiroute_experiment/benchmark_multi_prompt/analysis_four_way
```
