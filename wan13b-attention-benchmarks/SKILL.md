---
name: wan13b-attention-benchmarks
description: 接手 Wan2.1-T2V-1.3B 视频 self-attention 实验时，按当前代码准备、移植、校准并比较原版全注意力、STA、SASWA base 与 SASWA progressive；适用于继续实现、运行 A800 测试或解释结果。
---

# Wan 1.3B 四方案实验交接

## 先确认当前状态

在仓库根目录 `D:\srtp\DiT_improvement` 阅读 `README.md`、`plan.md`、`theory_optimization.md` 和本文，再检查代码及 Git 状态；本文记录的是 2026-09-18 的状态，代码变动后以代码为准。用户本轮已授权连接 A800、同步代码并运行短探针和环境准备；完整四方案/VBench 评估留待后续明确启动。不要将 SSH 密码、私钥、云机地址写入仓库或报告。

| 方案 | 当前实现与状态 | 下一道必要工作 |
| --- | --- | --- |
| 原版 Wan 全注意力 | 同一 VBench 首条提示词的 50 步、81 帧视频完成，377 秒；**正式 VBench 基线尚未生成** | 扩大独立质量/速度样本，再按统一 manifest 正式生成 |
| 移植并重新校准 STA | 16 条独立提示词的 50 步校准完成；阈值 0.1 策略通过一条参考后端 50 步视频，1447 秒；新增整层 `wan_sta_flex.py`，混合层最多一次 SDPA 加一次 FlexAttention | 在 A800 验证 Flex 数值与完整速度，再决定是否写 `sm_80` 专用 Triton/CUDA kernel；参考速度不能冒充原版 H100 kernel |
| SASWA base | 新 `flex` 后端将整层 tile 合并为一次块稀疏注意力；A800 一条 50 步视频完成，252 秒；选向/输出与参考一致，但抽帧画面明显破碎 | 先增大窗口或保留更多全局阶段，在独立提示词上校准质量，再扩大评估 |
| SASWA progressive | `flex` 后端的固定/自适应阶段均整层执行；10/8/7/25 已在 A800 完成同 prompt/seed 的 50 步视频，去噪127秒、完整墙钟306.8秒；较旧5步全局版本的配对RMSE有所改善，但画面仍明显破碎 | 下一步增大或平滑全局后第一个局部窗口，检验质量和阶段切换，再扩大评估 |

`example.py`、`local_probe.py`、`compare_schedules.py`、`test_pooled_routing.py` 只测合成 QKV、几何或算法正确性，不会加载 Wan 权重或生成视频。`compare_wan13b_schedule_costs()` 是 QK 次数估算上界，不是 GPU 耗时或 VBench 分数。四方案均为推理实验，不涉及模型训练；报告中不要虚构训练结果。

新 `saswa_flex.py` 是 A800 可运行的整层块稀疏后端；在生成入口显式用 `--saswa-backend flex`，默认仍是旧 `grouped`。`probe_saswa_flex.py --full-shape` 在 32,760 token、12 头、128 维的合成 Wan 几何上测得热单层 GPU 延迟：全局 SDPA 39.3 ms，同布局全局 Flex 180.3 ms，固定大窗 Flex 18.4 ms，中窗 Flex 8.5 ms，后期自适应 Flex 6.8 ms。该脚本会单独报告编译预热时间。A800 BF16 小张量与参考输出最大绝对差 0.00390625，选方向完全一致；两版 Flex 的真实 Wan 50 步单视频均完成。不能用这一个提示词的耗时或视频推断 VBench 总分。

**当前 SASWA 质量失败：**相同提示词的五行配对抽帧见本地 `artifacts/wan_flex_pilot/contact_sheet.png`。base 和 progressive 画面明显破碎；旧 grouped progressive 同样破碎。全 Wan 几何合成 QKV 对照 Flex 与参考：固定大窗 RMSE 0.000078、自适应窗 RMSE 0.000194，选方向/QK 计数完全一致。已运行的旧调度中，三方案 50 步最终 QK 相对全局分别为 base 3.22%、progressive 12.76%、STA 51.27%；当前 10/8/7/25 progressive 的解析 QK 上界约为全局的 22.64%，尚未重跑真实视频。初步判断是 SASWA 默认窗口和阶段安排过于稀疏，仍需真实激活确认；不要直接启动完整 VBench，应先校准窗口/全局步数并用多提示词视频与基线配对核验。

云端已同步到 `/root/wan_srtp`；官方 Wan 提交为 `9737cba9c1c3c4d04b33fcad41c111989865d315`。VBench 官方代码和提示词位于 `/root/wan_srtp/VBench`，固定提交 `fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490`；`prepare_vbench_manifest.py` 已生成 `/root/wan_srtp/vbench_jobs.tsv`，共 944 个不同提示词、每方案 6,220 个视频任务（普通提示词 5 个、时间闪烁 25 个）。评分 Python 在独立 `/root/wan_srtp/vbench_env`，使用 CUDA 12.1 的 PyTorch；Detectron2 CUDA 运算、所有显式权重、CLIP、DINO、16 维单视频执行探针和 `static_filter` 均已通过。探针数字不是标准分数。`run_wan13b_eval.py` 与 `score_vbench.py` 默认 dry-run，只有 `--execute` 才运行；`summarize_vbench_comparison.py` 要求四套完整 16 维结果后用官方公式汇总。STA 正式执行必须提供 16 条校准提示词的 50 步策略 JSON。完整官方 VBench 四方案共需 24,880 个视频；云机可写盘已扩至约 276 GiB，按已有视频约 5–7 MB/条估算全量需 125–175 GB，容量检查通过；正式全量运行仍需先估计总时间并验证独立视频质量。

## 固定共同实验协议

1. 使用**同一份** Wan2.1-T2V-1.3B 权重、模型代码提交、A800 80GB、精度、CFG、调度器、随机种子和提示词；各方案的注意力 kernel/后端可以不同，但要逐项记录，原版全局注意力的参考后端固定。默认生成 81 帧、`832×480`、50 个去噪步、guidance 6。当前基线脚本默认 `sample_shift=8`，必须在正式比较前固定这一值，并在四方案保持一致；如果为官方 VBench 协议改值，四方案全部重跑并记录。CFG 两个分支采用同一注意力规则。
2. 仅替换视频 DiT 的 **video self-attention**。文本 cross-attention、QKV 投影、QK norm、3D RoPE、输出投影、VAE、采样器都保持相同。接入点应消费完成 QK norm 与 RoPE 后的 Q/K，V 保持原模型定义；当前 `wan13b.py` 适配器只接受无 padding、单一 token 网格，官方批处理如有 padding 必须正确处理。
3. 将提示词划为不重叠的校准集、开发集和最终评估集。STA 窗口搜索、SASWA 参数调节只使用校准/开发集；最终 VBench 与锁定参数的配对测试使用评估集。保存提示词清单、seed、prompt 顺序、模型和代码哈希。四方案串行跑同一 GPU；设备空闲、相同预热方式、同样视频编码和监测方法。
4. 先定义可接受的输出误差和资源预算，再扫窗口/路由参数；同时给出默认点与相近 QK 预算或相近实测延迟的配对点。只按默认点比较，可能把质量差异误读成算法差异。

## 几何和当前算法，单位必须写清

Wan 输入 81 帧、480×832 时，VAE/patch 后的视频 **DiT token 网格**为 `(T,H,W)=(21,30,52)`，总计 32,760 token。模型 30 层、12 个 attention head、每头 128 维。当前两版 SASWA 的 `tile_size=(3,5,4)` 以 **DiT token** 为单位，一个 tile 有 60 token；tile 网格为 `(7,6,13)`，共 546 个 query tile。窗口三元组以 **tile** 为单位，顺序是时间、高度、宽度；名义 key token 数为三维 tile 数的乘积再乘 60。窗口碰到边界时直接截断越界位置，**不向视频内部平移补足大小**，因此边缘实际 key 数较少。不得把论文中别的模型窗口尺寸直接当成 Wan 配置。

| 方案/阶段 | 50 步默认区间，按 0 起始采样顺序 | 基础或固定窗（tile） | 可选单方向扩窗（tile） |
| --- | --- | --- | --- |
| SASWA base 前/中/后 | `0–16` / `17–33` / `34–49`（实际以代码 `step //` 为准，运行前核验） | `(3,3,3)` / `(2,2,2)` / `(1,2,2)` | 前：`(5,3,3)/(3,5,3)/(3,3,5)`；中：`(4,2,2)/(2,4,2)/(2,2,4)`；后：`(2,2,2)/(1,4,2)/(1,2,4)` |
| progressive 全局 | `0–9` | 全局 32,760 key/token | 无 |
| progressive 大窗 | `10–17` | `(5,3,5)` | 无 |
| progressive 中窗 | `18–24` | `(3,3,3)` | 无 |
| progressive 后期自适应 | `25–49` | `(1,2,2)` | `(2,2,2)/(1,4,2)/(1,2,4)` |

两版自适应阶段默认 `routing_mode="pooled"`：在已加 RoPE 的 Q/K 上逐 tile 平均池化，用每个 query tile 的平均 Q 与候选并集内 key tile 的平均 K 做粗筛，在 tile 级 softmax 后选新增注意力质量最大的一个方向。默认 `expand_fraction=1.0, threshold=0`，**所有有合法新增 key 的 query tile 都保留一个最优扩窗方向**；候选方向不会全用于最终注意力。`routing_mode="exact"` 是逐 token 候选并集评分的消融，不适合作为速度默认值。默认全扩窗时 `detail_lambda`/特征差异权重不影响选择，也不会计算；它们只在收紧扩窗比例或设置正阈值时发挥作用。最后仍需在所选完整窗口内做 token 级 QK、softmax、AV。当前 Python 循环实现偏向正确性，**不能用其耗时代表优化版 SASWA 性能**。候选粗筛的 `candidate_qk_pairs` 以 tile 对为单位，最终 `final_qk_pairs` 以 token 对为单位；记录总量时必须说明两种计数口径及池化/AV/搬运未计入。

## 前期准备与共同执行顺序

1. **本地无模型核对：**在仓库根目录运行 `python -m unittest -q test_wan_saswa_integration.py test_pooled_routing.py`、`python compare_schedules.py`、`python -c "from wan13b import wan13b_geometry_report; print(wan13b_geometry_report())"`。`python example.py` 和 `python local_probe.py --repeats 3` 可补查小张量行为。修复代码与文档不一致之处，记录结果；这些都不能替代真实生成测试。
2. **云端预检（获得新的运行授权后）：**核对 A800、剩余磁盘、Python/PyTorch/CUDA/FlashAttention 版本、Wan 仓库提交和模型权重路径；确认可写结果目录，使用 `tmux`/日志保障长任务。此前已验证的云端路径是 `/root/wan_srtp/Wan2.1`、权重 `/model/HuggingFace/Wan-AI/Wan2.1-T2V-1.3B`、Python `/usr/local/miniconda3/envs/py312/bin/python`，但重连后均须重新核对。`/model` 曾只读，不在那里创建实验目录。
3. **统一接入及记录：**为四方案实现同一 self-attention 后端选择入口，逐层/逐步记录实际选择的后端、形状、窗口、key 数和 kernel。加真实 Wan QKV/隐藏特征抓取钩子；只抽样指定步、层、头并流式落盘/统计，避免一次保存全量 50×30×12 的巨大激活。先做单层单步数值对照，再做少步小提示词，再跑完整 50 步。
4. **校准并冻结参数：**在单独校准提示词上选 STA 掩码、SASWA 窗口与 progressive 阶段分界；记录搜索空间、预算、误差标准、实际耗时及最后配置。用开发集验证，调整后重新冻结；最终评估集不参与搜索。
5. **完整评估：**按四方案、相同提示词与 seed 生成所有视频，逐运行保存 manifest、完整 stdout/stderr、视频、元数据、校验和、GPU 采样及按层/阶段的时序数据。确认每个输出有效后再评分，任何中断/OOM/悄悄回退到全局 attention 都标失败，不计作该方案成绩。

## 四方案具体流程

### 1. 原版 Wan 全注意力，作为教师与性能基线

当前脚本 `run_wan13b_baseline50.sh` 在上述云端目录运行：`bash /root/wan_srtp/run_wan13b_baseline50.sh`，支持 `RUN_DIR`、`SEED`、`PROMPT`、`SAMPLE_SHIFT` 等环境变量。它调用官方 `generate.py`、50 步、81 帧、guide 6、`--offload_model True --t5_cpu`，每秒记录 `nvidia-smi`，输出 `manifest.txt`、`generate.log`、`gpu.csv`、`video.mp4`、`video_info.txt`、`video.sha256`。完成后运行 `python collect_wan13b_baseline_metrics.py <RUN_DIR>` 生成 `metrics.json`；只在 `complete=true`、帧数/尺寸正确且视频可解码时接受。**脚本当前只处理一个提示词**，扩展为批量标准评估前先保持每条运行的设置完全一致。采集同一输入下各层注意力输出，供 STA 校准和 SASWA 误差分析。

### 2. Wan 1.3B 上的 STA，重新校准

当前 16 条真实 Wan 校准提示词与 VBench 的 944 条提示词完全不重叠。`run_sta_calibration.py` 的默认归一化输出 MSE 阈值为 `0.1`，属于待开发集质量验证的保守起点；同一批 CSV 可用 `build_sta_strategy_sweep.py` 生成 `0.02/0.05/0.1/0.2/0.5` 五种掩码，比较理论 QK 成本与后续真实质量。A800 上实际运行的是 PyTorch 参考滑窗，不能把速度称作原版 H100 ThunderKittens STA kernel。

先查阅 [STA 论文](https://arxiv.org/html/2502.04507) 与 [FastVideo STA 实现说明](https://github.com/hao-ai-lab/FastVideo/blob/main/docs/attention/sta/index.md)。明确其原始实验模型、掩码搜索、前期全局阶段和 kernel 支持；不能直接搬用 HunyuanVideo 或 Wan 14B 的 JSON、时间步或窗口。以同一 Wan 1.3B 全局注意力输出为教师，在校准提示词真实 QKV 上按 **采样步×层×头** 探索 STA 支持的窗口/偏移，记录输出相对误差和实际 key 数；对早期全局步数也做本模型校准。保存搜索配置、教师误差、最终 mask 表及代码版本。在 A800 上先确认所选 kernel 真正可运行，是否落入 Triton 或其他后端，并验证 padding、边界与 RoPE 语义；随后接入完整生成，跑与全局基线相同的评估集。若移植后只剩慢速参考路径，保留质量/理论成本结果，但实际速度比较必须标明后端差异。

### 3. SASWA base，三阶段自适应

以 `make_wan13b_config()` 为默认起点，确认实际 50 步阶段映射和每层同配置。先在真实 QKV 上比较 `pooled` 与 `exact` 的方向一致率、近似评分误差、所选窗口输出相对教师的误差、边缘 tile 的实际 key 数及路由开销。验证全部合格 tile 都扩一个方向，`chosen` 的 0/1/2/3 分别为基础/时间/高度/宽度；排查全局教师高注意力质量落在候选并集之外的比例。再建立优化 GPU 后端并接入 Wan 完整推理，独立计时粗筛和最终 attention；不能仅把 Python 原型嵌入 30 层×50 步后据此宣称算法慢。校准基础窗与方向长度时保持同一质量/预算约束，并保留默认配置结果。

### 4. SASWA progressive，全局→大窗→中窗→小自适应窗

以 `make_progressive_wan13b_config()` 的 10/8/7/25 步为起点；全局阶段应与同后端原版 Wan 全注意力数值一致，大/中阶段是固定窗，后期复用 SASWA `pooled` 路由及全 tile 扩窗规则。检验实际 `step` 是 0 起始**采样顺序**，而非倒序噪声时间；记录每个转换点前后同一真实激活的注意力输出变化，并在生成视频里检查局部割裂、物体身份/位置跳变和运动连续性。扫描全局步数与两次固定窗的时长/尺寸，可做 `late_adaptive=False` 作为后期固定小窗消融。冻结配置后再进入与其余三方案相同的完整评估。

## 期望输出和可比指标

最终至少交付一张四行结果表，以及每个视频/运行的原始文件与分阶段明细；所有指标区分**实测**、**解析估算**、**尚未取得**。

| 维度 | 指标及口径 |
| --- | --- |
| 生成正确性 | 成功/失败数；视频帧数、宽高、fps、可解码性；NaN/Inf、shape、意外回退、复现性 |
| 质量 | 标准 VBench 提示词集与官方实现下的总分和各维分数，记录 VBench 版本、提示词数、seed 数和评分模型；同 seed 对全局视频的 LPIPS/SSIM/PSNR 可作辅助，不能代替 VBench；保存转折步/运动边界的人工配对审查样本 |
| 注意力保真 | 在相同真实 QKV 上按步×层×头统计相对 MSE/归一化 L2（教师为全局），分位数与极值；关键位置/边缘单列；pooled 与 exact 方向一致率、候选并集及最终窗对教师注意力质量的覆盖率（仅在确实计算全局权重的抽样上报告） |
| 计算量 | 每 query/head/步的候选评分与最终 QK 配对数、AV 配对数、有效 key 数均值/分位数、全局覆盖比例；STA mask 分布；SASWA 方向直方图与边缘截断比例。明确理论值和真实 kernel 操作量不同 |
| 速度 | 同 GPU、同批大小下注意力 kernel、池化/路由、逐层、逐步和整段生成的 CUDA event 或同步计时；中位数、p95、均值；相对原版 Wan 加速比及吞吐量。另记编码/模型装卸时间，报告是否包含在总耗时 |
| 资源 | 峰值显存、平均/峰值 GPU 利用率、CPU 峰值内存、磁盘占用；若可测，再列能耗或平均功率 |
| 权衡 | VBench 总分/分维与实测速度、显存、QK 成本的配对曲线；同预算下比较 STA/base/progressive，而非只报一个默认配置点 |

正式 VBench 必须使用一致的标准提示词与评分协议；单条 50 步视频、合成张量 `rel_MSE_to_full` 和几何 QK 报告均不能称为 VBench 跑分。若内存或时间不足，按“真实单层误差 → 少量完整视频 → 标准评估集”递进，并清楚标记未完成指标。

## 交接时更新

每次结束写下：仓库提交与未提交改动、云端代码/模型路径是否仍有效、已完成运行目录和 `complete` 状态、四方案接入/校准进度、冻结参数、已知错误、下一条可执行命令。尤其不要把中断的 50 步运行写成完成基线；也不要把代码参考实现写成已测的 A800 加速结果。
