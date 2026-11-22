# SASWA 最小原型

## 官方 Wan 接入与 A800 探针

### 整层块稀疏 FlexAttention 后端（A800 单视频已验证）

`saswa_flex.py` 新增可选 `--saswa-backend flex`。它将原本 60-token 的
`(3,5,4)` tile 排成连续的 64-token 块，屏蔽每块补齐的 4 个 key 位置，
把一层全部 query tile 交给一次 FlexAttention 调用。固定窗的块索引和
mask 缓存；自适应阶段复用池化选方向，选出的块索引留在 GPU。
`probe_saswa_flex.py` 同时测 Wan 几何下的全局 SDPA、同布局全局 Flex、
大窗 Flex 和中窗 Flex；首次编译耗时与热 kernel 延迟分别报告。
本地与 A800 小张量均已验证固定窗、边缘截断和动态选向与参考实现一致；
BF16 的 A800 小张量最大绝对差为 0.00390625。Wan 几何下热运行的单层
GPU 延迟为全局 SDPA 39.3 ms、同布局全局 Flex 180.3 ms、固定大窗 Flex
18.4 ms、固定中窗 Flex 8.5 ms、后期自适应 Flex 6.8 ms；这些数值不含
首次编译与模型其他层。相同首条提示词、seed、50 步的端到端视频：官方
Wan 377 秒，旧 5/8/7/30 调度的 `progressive --saswa-backend flex` 252 秒，
`base --saswa-backend flex` 252 秒；各方案均输出可完整解码的 81 帧视频。
这是一条视频的性能探针，不是 VBench 质量结果，也不是统计显著的加速比。
原有 `grouped` 后端保持可选。

**质量门槛未通过。**同一提示词的配对视频抽帧显示，base 和 progressive
均出现明显画面破碎；旧 grouped progressive 也有相近现象，而校准 STA
相对接近原版。全 Wan 几何合成 QKV 的 Flex 与慢速参考比较：固定大窗输出
RMSE 0.000078，后期自适应 RMSE 0.000194，选方向与 QK 配对数完全一致。
初步判断是窗口日程过于稀疏，仍需真实激活和更多提示词确认。
50 步最终 QK 配对数占原版全局的比例：base 3.22%，旧 5/8/7/30
progressive 12.76%；当前 10/8/7/25 progressive 的解析上界约为 22.64%，
STA 51.27%。在调整窗口、阶段分配并完成质量验证前，不运行完整 VBench。
本地配对抽帧在 `artifacts/wan_flex_pilot/contact_sheet.png`。

2026-09-22 已在同一 A800、提示词和 seed 上完成 10/8/7/25 progressive
Flex 复测：50 步去噪 127 秒（2.56 秒/步），完整墙钟 306.8 秒，QK 为
全局的 22.64%。相对旧 5/8/7/30，逐帧对全局视频的 8-bit RMSE 从 82.10
降至 73.60、PSNR 从 9.84 dB 升至 10.79 dB，但画面仍明显破碎，增加
全局步数只有有限改善。新配对抽帧位于
`artifacts/progressive10/progressive10_comparison.png`。

`wan_saswa_integration.py` 可在官方 Wan2.1-T2V-1.3B 推理时替换**视频 self-attention** 的 `forward`；`run_wan13b_saswa.py` 是调用官方 `generate.py` 的可选入口。它沿用 Wan 原始 QKV 投影、QK norm、3D RoPE 和输出投影，保留文字 cross-attention；CFG 的有条件/无条件两次模型调用共用同一个去噪阶段。只支持单卡、batch=1、无 padding、1.3B T2V，形状不符会报错。没有修改官方 Wan 源码或权重。

2026-09-18 已在 A800 用真实 Wan 权重验证：官方全局、校准 STA、SASWA base 和 progressive 各完成一条相同设置的 50 步视频。旧参考后端的 base 单步去噪约 125.5 秒；新 Flex 后端将全部 tile 合并为整层块稀疏计算，base 与 progressive 的单视频各约 252 秒。STA 参考路径位于 `wan_sta_reference.py`，通过 `--saswa-mode sta --sta-strategy <JSON>` 使用按步/层/头的窗口表；它完成一条 50 步视频但耗时约 1447 秒，不能称为原论文 H100 ThunderKittens kernel 的速度。新增 `wan_sta_flex.py`：全局 head 合并为一次 SDPA，所有不同窗口的局部 head 合并为一次整层 FlexAttention，使每层最多两次主要 attention kernel 下发；尚待 A800 数值与端到端计时。`--saswa-mode sta_search --sta-search-out <CSV>` 可用真实激活搜索候选窗；`select_sta_strategy.py` 将完整搜索记录转换成 1.3B 专用掩码表。搜索仅抽取部分 query tile，是近似校准。`make_sta_smoke_strategy.py` 的掩码只用于接入测试，必须显式加 `--allow-uncalibrated-sta`。

STA 校准使用与 VBench 不重叠的 16 条提示词和固定的 50 步/30 层/12 头搜索；16 份 CSV 已完成并回传到本地 `artifacts/sta_calibration_50`。`run_sta_calibration.py` 的相对 MSE 阈值默认 `0.1`，已生成 `/root/wan_srtp/sta_calibration_50/sta_wan13b_strategy.json`；这是待独立视频质量验证的起点。`build_sta_strategy_sweep.py` 已从同一批 CSV 生成 `0.02/0.05/0.1/0.2/0.5` 五种掩码，估算 QK 成本占全局的 78.31%、64.68%、51.27%、40.68%、30.04%。这些比值不是实测加速比，供后续质量和速度配对验证。

在已配置官方 Wan 代码和模型权重的服务器，从官方 Wan 仓库目录运行。下面的 `--saswa-preflight-only` 会在第一次真实 Wan self-attention 投影和 RoPE 后核对 QKV 形状与 dtype，随即正常结束，**不计算 SASWA，也不生成视频**：

```bash
PYTHONPATH=/root/wan_srtp:/root/wan_srtp/Wan2.1 \
  /usr/local/miniconda3/envs/py312/bin/python /root/wan_srtp/run_wan13b_saswa.py \
  --saswa-mode base --saswa-preflight-only \
  --wan-repo /root/wan_srtp/Wan2.1 \
  --task t2v-1.3B --size '832*480' --frame_num 81 \
  --sample_steps 4 --sample_guide_scale 6 --sample_shift 8 \
  --base_seed 1234 --offload_model True --t5_cpu \
  --ckpt_dir /model/HuggingFace/Wan-AI/Wan2.1-T2V-1.3B \
  --prompt 'A red car driving slowly through a city street on a sunny day.' \
  --save_file /root/wan_srtp/results/saswa_base_probe.mp4
```

把 `--saswa-preflight-only` 换成 `--saswa-first-attention-only`，可让真实 Wan 第一层执行一次注意力后停止；移除探针选项则完整生成。将 `--saswa-mode` 设为 `progressive` 可切换四阶段方案。`--saswa-backend flex` 对两版的固定窗与自适应窗均使用整层块稀疏算子，是当前性能实验后端；`grouped` 保留作中间对照；默认 `reference` 保留作数值对照。正式评估脚本 `run_wan13b_eval.py` 默认仍选择 `grouped`，运行新后端时必须显式指定 `--saswa-backend flex`。

### 四方案与 VBench 任务入口

`prepare_vbench_manifest.py` 从官方 `VBench_full_info.json` 生成共享任务清单。当前 VBench 版本有 944 个不同提示词；按官方每提示词 5 个视频、时间闪烁提示词 25 个视频的规则，每方案需 **6,220** 个视频。`run_wan13b_eval.py` 对 `full`、`sta`、`base`、`progressive` 使用同一清单、seed、50 步和输出命名，默认仅 dry-run，显式 `--execute` 才生成视频。STA 正式运行要求 16 条校准提示词生成的 50 步策略。视频齐全后，`score_vbench.py` 调用独立 VBench 环境逐维评分；缺视频时拒绝将不完整结果称为标准 VBench 分数。独立 VBench Python 3.10/PyTorch 2.5.1+cu121 环境已安装；Detectron2 CUDA 运算和 16 个维度的单视频执行探针通过。四方案完整清单共需 24,880 条视频，按已有约 5–7 MB/条估算需 125–175 GB；云机可写盘已扩至约 276 GiB，容量检查通过。正式全量运行仍需先估计总时间与独立视频质量。

`prefetch_vbench_core_weights.py` 和 `prefetch_vbench_remaining_weights.py` 可断点续传并校验 VBench 明确引用的权重；`check_eval_readiness.py` 列出各文件状态。七个明确权重、CLIP 两个模型与 DINO 均已缓存。官方 VBench 的 16 个维度各用一条真实 Wan 视频完成执行探针，`static_filter` 的 RAFT 路径也通过；探针有意使用不完整的提示词/视频集，所得数字**不能写成标准 VBench 分数**。正式分数仍需每方案 6,220 条匹配的视频和官方完整清单。

四套正式评分的 16 个维度都完成后，运行 `python summarize_vbench_comparison.py --eval-root /root/wan_srtp/evaluation`；它要求四套各 16 维的成功记录，调用固定 VBench 仓库的官方归一化及总分公式，输出 JSON 和 CSV。缺失任何维度时直接拒绝汇总。

统一生成入口每条视频保存完整日志、可解码性和文件 SHA256，并以 1 秒间隔记录 A800 的显存、利用率、功率及统计摘要。STA 与两版 SASWA 还按去噪步汇总候选 QK 和最终 QK 配对数；这些是算法计数，不等同于实测 CUDA FLOPs 或延迟。

云机上的只读准备检查和四方案命令预览：

```bash
cd /root/wan_srtp
python check_eval_readiness.py
for mode in full base progressive; do
  python run_wan13b_eval.py --mode "$mode" --manifest vbench_jobs.tsv \
    --out-root /root/wan_srtp/evaluation --limit 1
done
python run_wan13b_eval.py --mode sta --manifest vbench_jobs.tsv \
  --out-root /root/wan_srtp/evaluation --limit 1 \
  --sta-strategy /root/wan_srtp/sta_calibration_50/sta_wan13b_strategy.json
python score_vbench.py --mode full --manifest vbench_jobs.tsv \
  --eval-root /root/wan_srtp/evaluation --dimension temporal_flickering
```

正式执行时在生成命令后加 `--execute`；先用 `--limit 1` 做 50 步单条验证，确认速度、画面与存储，再决定完整清单。评分命令也需加 `--execute`，且要求该方案清单中的所有视频齐全。

运行 `python example.py`。需要 PyTorch；示例只使用 CPU 小张量。

`saswa_attention(q, k, v, features, config, step, total_steps)` 的输入约定：

- `q/k/v`: `[batch, heads, time, height, width, head_dim]`，这里的三维是 **DiT token 网格**，不是原视频像素。
- `features`: `[batch, time, height, width, channels]`，当前层用于计算相邻特征差异的隐藏状态。
- `step`: 从 0 开始的实际采样顺序；较大的值表示去噪后期。
- 返回输出与 `q` 同形状。`diagnostics["chosen"]` 中，0 表示基础窗，1/2/3 分别表示时间/高度/宽度扩窗。

核心参数在 `SASWAConfig` 和 `StageConfig` 中：

| 参数 | 含义 | 初次实验建议 |
| --- | --- | --- |
| `tile_size` | 一个 query tile 的 `(t,h,w)` token 数 | 从小张量 `(1,1,1)` 开始；接入模型时依据实际 token 网格和 kernel 约束确定 |
| `base` | 基础窗口，单位是 tile 数 | 小张量 `(1,1,1)`；不能把它直接当作 STA 的 token 窗口 |
| `time/height/width` | 沿单一方向扩大的三个窗口，必须增加相同数量的 tile | 小张量分别用 `(3,1,1)/(1,3,1)/(1,1,3)` |
| `expand_fraction` | 每层每头最多扩窗的 query tile 比例 | 默认 `1.0`：每个有合法新增 key 的 tile 保留一个最佳方向；较低比例只用于成本消融 |
| `threshold` | 扩窗收益必须超过的阈值 | 首版取 `0` |
| `detail_lambda` | 特征差异对扩窗收益的权重 | 在默认 `expand_fraction=1.0, threshold=0` 时不影响方向选择，也不会被计算；只有限制扩窗比例或提高阈值时才起作用 |
| `spatial_scale/temporal_scale` | 将特征差异缩放到 `[0,1]` 的参考尺度 | 从校准样本的差异分布确定，示例中的 `1.0` 无通用意义 |
| `spatial_weight` | 空间差异所占比例 | 先试 `0.5` |
| `routing_mode` | 扩窗方向评分方式 | 默认 `"pooled"`：每个 tile 的 Q/K 各取均值；`"exact"` 保留旧的逐 token 候选并集评分，供消融对照 |

若研究的是论文中的 HunyuanVideo token 网格 `30×48×80`，可将
`tile_size=(6,8,8)` 与 `base=(3,3,3)` 作为**几何示例**：基础窗相当于
`18×24×24` 个 token。等成本的三种扩窗可设为 `(5,3,3)`、`(3,5,3)`、
`(3,3,5)`，分别相当于 `30×24×24`、`18×40×24`、`18×24×40`。
时间方向最多只有 5 个 tile，因此计划文档里的 `7×3×3` 在这个几何下不合法。
这组数字并非论文免训练搜索得到的逐步、逐层、逐头配置。

当前实现是推理正确性原型：默认先在每个 tile 内，对已经完成 RoPE 的 Q/K
分别按 token 求平均。每个 query tile 只用一个平均 Q，与候选并集内每个
key tile 的平均 K 计算一次 QK；在 tile 级 softmax 后，累加各方向新增 tile
的概率作为扩窗收益。默认对每个有新增 key 的 query tile 都保留得分最高的
**一个**扩窗方向，不再按固定比例丢弃其他 tile。选好方向以后，仍在选中的完整窗口内做逐 token 的
QK、softmax 和 AV。`diagnostics["candidate_qk_pairs"]` 计数粗筛时的
tile 对乘法，`final_qk_pairs` 计数最终逐 token 乘法；两者都只统计 QK，
不包含求平均、AV、数据搬运和排序。平均池化可能漏掉局部高注意力 token，
必须在真实 Wan 激活上与 `routing_mode="exact"` 比较方向一致率和输出误差。
本 Python 循环实现不能用于推断 GPU kernel 延迟。

## Wan2.1-T2V-1.3B 用例

`wan13b.py` 提供该模型的尺寸换算、试验配置，以及展平 Q/K/V 的形状适配。
官方默认生成 81 帧、480×832 时，VAE 之后约为 `21×60×104`，再经过
`(1,2,2)` patch embedding，DiT 的视频 token 网格为 `21×30×52`，共
32,760 个 token。模型宽度为 1536，12 个头，因此每头 128 维。这里只
替换视频 self-attention；文字 cross-attention 保持原样。

运行 `python -c "from wan13b import wan13b_geometry_report; print(wan13b_geometry_report())"`
可查看配置尺寸，不会加载权重或分配完整 Q/K/V。

试验用 `tile_size=(3,5,4)`：一个 tile 含 60 个 token，整幅视频分成
`7×6×13=546` 个 tile。三个阶段使用不同的基础窗口：

| 阶段 | 基础窗（tile） | 基础窗（token） | 单方向扩窗（tile） | ρ | λ |
| --- | --- | --- | --- | --- | --- |
| 前期 | `3×3×3` | `9×15×12` | `5×3×3` / `3×5×3` / `3×3×5` | 1.0 | 0 |
| 中期 | `2×2×2` | `6×10×8` | `4×2×2` / `2×4×2` / `2×2×4` | 1.0 | 0.5 |
| 后期 | `1×2×2` | `3×10×8` | `2×2×2` / `1×4×2` / `1×2×4` | 1.0 | 1.0 |

这些基础窗和比例只是待校准的起点，不能视为 STA 的原版配置，也不能
直接用于声称生成质量或速度。前期候选并集在内部区域可达 4,860 key token，
即 81 个 tile；默认池化评分对每个 query tile 最多计算 81 个 tile 对 QK，
旧的精确评分则对每个 query token 计算最多 4,860 个 key QK。
边缘窗口截断后，实际平均值低于这些内部区域上界。使用适配函数前，
Wan 的 Q/K 必须已经完成 QK norm 和
3D RoPE；`features` 应取该层 self-attention 的输入。原版 Wan 还可能把
不同样本 pad 到统一序列长度，本适配器只接受无 padding 的单一网格。

## 逐步验证

1. 运行 `python example.py`，检查基本窗口选择。
2. 运行 `python local_probe.py --repeats 3`，对同一组小张量比较固定窗、
   不同扩窗比例和全注意力。`total_QK` 包含评分与最终计算；
   `rel_MSE_to_full` 只用于检查数值趋势。随机特征不代表视频质量。
3. 运行 `python -c "from wan13b import wan13b_geometry_report; print(wan13b_geometry_report())"`
   检查 Wan 尺寸和理论成本。计入边缘截断后，默认池化评分加最终 QK
   配对数相对同阶段固定基础窗的上界比值约为 1.65、1.99、2.00；
   这尚未包含池化、AV、softmax、
   数据搬运和排序。
4. 在有 CUDA 和模型权重的环境，先用 Wan 官方推理命令生成一段固定
   seed、prompt、帧数的视频，记录输出和总耗时。之后从一个 self-attention
   层、一个去噪步截取 Q/K/V 与隐藏特征，先比较固定窗、候选方案和全注意力
   的输出误差与成本。不要先在 30 层、所有去噪步运行此 Python 原型。
5. 在真实激活上依次扫基础窗、扩窗比例、细节权重，记录评分开销、最终
   attention 开销、误差和候选并集的全局注意力覆盖。小样本校准后再用独立
   prompt 检验，最后才进行完整视频质量评测。

本地 Windows Python 是 CPU 版 PyTorch。A800 云机已完成第 4 步的官方
Wan2.1 推理冒烟测试。普通 PyTorch 原型的耗时只用于定位开销，不能直接
代表优化后的 STA/SASWA kernel 速度。

## A800 云机环境（2026-09-17 已验证）

- 工作目录：`/root/wan_srtp`；Wan 官方代码在 `/root/wan_srtp/Wan2.1`。
- 权重已预置于只读目录 `/model/HuggingFace/Wan-AI/Wan2.1-T2V-1.3B`，无需复制到根盘。
- 环境：Python 3.12、PyTorch 2.13.0+cu132、CUDA 13.2、A800 80 GB、FlashAttention 2.8.4。
- Wan 推理依赖已装入 `py312` 环境；额外补装了系统库 `libgl1` 以及 Python 包 `einops`、`dashscope`。
- 运行 `bash /root/wan_srtp/run_wan13b_smoke.sh` 可重复 81 帧、480×832、4 步的真实推理；日志位置为 `/root/wan_srtp/wan13b_smoke.log`。
- 已生成 `/root/wan_srtp/smoke_81f_4steps.mp4`。OpenCV 读取验证为 81 帧、832×480、16 fps；首次整次运行耗时 3 分 36 秒，包含加载、去噪、解码和保存。

4 步仅用于验证环境，不能评价生成质量或代表常规 50 步的性能。下一步应
固定 prompt、seed、帧数和采样步数，记录官方全注意力基线，然后在单层、
单去噪步的真实 Q/K/V 上验证 SASWA 成本和误差。

## 备选方案：先全局、后局部

原版三阶段自适应实现保留在 `saswa.py` / `wan13b.py`。新增的
`saswa_progressive.py` / `wan13b_progressive.py` 单独实现不等长四阶段：

| 阶段 | 50 步默认范围（从 0 开始） | 注意力 | 每个 query 的 key 数或上界 |
| --- | --- | --- | --- |
| 全局 | 0–9（10 步） | PyTorch SDPA 全注意力 | 32,760 |
| 大窗 | 10–17（8 步） | 固定 `5×3×5` tiles，即 `15×15×20` tokens | 4,500 |
| 中窗 | 18–24（7 步） | 固定 `3×3×3` tiles，即 `9×15×12` tokens | 1,620 |
| 小窗 | 25–49（25 步） | 基础 `1×2×2` tiles，即 `3×10×8` tokens；每个有新增 key 的 tile 选择最佳单方向扩窗 | 池化评分最多 16 个 key tile／query tile；边缘截断后最终平均最多约 422 个 key token／query token |

`make_progressive_wan13b_config(ends=(0.20, 0.36, 0.50, 1.0))` 调整阶段
边界；`late_adaptive=False` 可将最后一段改成纯固定小窗，单独检验阶段
调度是否有效。窗口始终以 **tile 数** 指定；靠近边缘时直接丢弃越界
tile，不向内平移。例如宽度 3 的窗口以 0 为中心时保留 `[0,1]`，
不会改为 `[0,1,2]`。阶段的 `end_fraction` 是按去噪步顺序计算的，和噪声时间
参数不是一回事。

运行 `python compare_schedules.py` 可在同一组可复现的随机 Q/K/V 上对比
两种机制的 QK 配对数、与全注意力的相对均方误差，以及固定输入下窗口切换
带来的输出变化。运行 `python wan13b_progressive.py` 可查看 Wan 1.3B
50 步的几何估算。计入边缘截断后，默认池化配置的累计 QK 估算上界，
渐进版约为基础版的 **6.78 倍**，主要由前 10 步全局注意力造成；其累计
最终 QK 上界约占 50 步全局注意力的 **22.64%**。
候选并集和固定窗口的平均大小按实际边界逐 tile 统计；自适应最终窗口
假设扩窗预算全部用在可增加最多 key 的 tile 上，因此仍是上界。
该比值不表示实际耗时或最终质量，FlashAttention 等实现细节也会改变运行时间。

固定输入上的“切换差异”可帮助发现掩码突变，但不能直接预测视频是否
割裂：真实去噪每一步的 Q/K/V 也在变化。`compare_schedules.py` 仅使用
合成张量，不能代表已完成的官方 Wan 接入探针或真实视频质量。两版已通过
`run_wan13b_saswa.py` 接入官方生成流程；后续仍须用一致的 prompt、seed
和 50 步采样进行成套对比。
