# 基于自适应多路时序对应的 STA 视频注意力加速方法

## 中期答辩项目进展与实验结果

更新时间：2026 年 11 月 21 日

项目目录：`/home/wyq/STA`

---

## 一、研究背景与问题定义

本项目面向 Wan2.1-T2V-1.3B 视频生成模型的推理加速。模型在每个去噪步都要执行 30 层 Transformer，每层包含 12 个 self-attention head。当前测试设置为 832×480、81 帧、50 个去噪步，视频 token 数为：

```text
时间 × 高度 × 宽度 = 21 × 30 × 52 = 32760 tokens
```

如果所有 head 都执行全注意力，每个 head 都要计算完整的 token-to-token 关系，计算量和显存访问量很大。视频中相邻帧和相邻空间区域通常具有较强的局部对应关系，因此可以让不同 head 使用不同的局部窗口，减少无效的远距离计算。

本项目研究的问题是：

> 在尽量保持 Full attention 生成质量的同时，减少 Wan2.1-T2V-1.3B 的 self-attention 计算和推理时间。

项目目前采用三组基线和一组提出方法：

1. **Full**：全注意力，作为质量 teacher 和速度基准。
2. **STA**：基于离线标定的静态稀疏时间注意力。
3. **TC-STA**：在 STA 基础上增加置信度门控的时序对应锚点。
4. **Adaptive 多路 TC-STA**：根据当前输入、去噪步、网络层、head 和 query tile 的 Q/K 内容，动态选择一条、两条或三条路线。

当前工作重点是第四种 Adaptive 方法。Full、STA、TC-STA 的默认行为已经冻结，用于公平对比。

---

## 二、总体技术路线

```mermaid
flowchart LR
    A[Full attention teacher] --> B[16 条 prompt 离线标定]
    B --> C[step-layer-head STA 策略]
    C --> D[STA 静态局部窗口]
    D --> E[TC-STA 时序对应锚点]
    E --> F[Adaptive 多路路线评分]
    F --> G[BlockMask / FlexAttention]
    G --> H[Wan2.1 视频生成]
```

完整推理过程可以概括为：

1. 使用 Full attention 对 16 条 calibration prompt 进行离线标定。
2. 为每个去噪 step、Transformer layer 和 attention head 选择 `full` 或局部窗口。
3. 对局部 head 进行 Q/K tile pooling，得到每个 tile 的低成本表示。
4. 根据池化后的 Q/K 计算候选时间对应区域的相关性。
5. 为当前 query tile 生成时间、空间高度、空间宽度三条候选路线。
6. 根据路线得分差决定使用 Top-1、Top-2 或 Top-3 路线的并集。
7. 将路线集合转换为 BlockMask，并交给 FlexAttention 执行 token-level attention。
8. 对 Full head 使用 dense attention，对局部 head 使用统一的稀疏 FlexAttention kernel。

---

## 三、STA 基线与离线策略

### 3.1 STA 标定

STA 以 Full attention 输出作为 teacher，针对 16 条 prompt 计算不同局部窗口的误差。当前主策略使用 `mse=0.1` 标定结果，允许的主要窗口为：

| 模式 | 含义 |
|---|---|
| `full` | 完整 token-to-token attention |
| `(1,2,2)` | 基础局部时空窗口 |
| `(2,2,2)` | 增加时间范围的局部窗口 |
| `(3,3,3)` | 中等时空窗口 |
| `(5,3,5)` | 较大时空窗口 |

视频 token 被划分为大小为 `(3,5,4)` 的 tile，每个 tile 包含 60 个 token。对应的 tile 网格为：

```text
7 × 6 × 13 = 546 tiles
```

STA 策略对 50 个去噪步、30 层、12 个 head 进行配置，共包含 18,000 个 step-layer-head 决策点。原始 `mse=0.1` 策略中有 8,845 个 full head 决策。

### 3.2 STA 的作用

STA 为后续在线路由提供安全底座：

- 对敏感 head 保留 Full attention。
- 对局部 head 给出一个离线确定的最小上下文。
- 避免所有 head 都采用同一种固定窗口。
- 将在线决策范围限制在已经通过离线误差筛选的局部 head 上。

STA 的局限是策略固定。它不能根据当前 prompt、当前视频内容和当前去噪阶段调整局部连接。

---

## 四、TC-STA 算法设计

TC-STA 在 STA 的基础上增加在线时序对应。

### 4.1 小窗口 head 的动态路线

对于 STA 中标记为 `(1,2,2)` 或 `(2,2,2)` 的 head，当前 query tile 会考察前 2 个时间 tile，并在空间半径 1 内搜索候选对应位置。系统生成三种候选路线：

| 路线 | 内容 |
|---|---|
| T | 原时间窗口与 Top-4 时间锚点的并集 |
| H | 高度扩展窗口 `(1,4,2)` |
| W | 宽度扩展窗口 `(1,2,4)` |

TC-STA 使用池化 Q/K 计算每条路线覆盖的注意力质量，选择质量最高的路线。它比纯 STA 多了当前输入相关的时序对应关系，因此在运动物体和跨帧结构上通常具有更好的质量。

### 4.2 中大窗口 head 的固定锚点

对于 `(3,3,3)` 和 `(5,3,5)` head，保留 STA 的原始窗口，并从前 3 个时间 tile、空间半径 2 的候选中选择最多 8 个锚点。

候选锚点只有在以下条件下才会加入：

```text
candidate_score >= base_mean + 0.5 × base_std
```

在第 35 步之后、且层号不小于 25 时，关闭这类固定锚点，以减少后期细节阶段的错误跨帧连接。

### 4.3 TC-STA 的主要问题

TC-STA 的理论 QK 计算量下降，但在线池化、候选评分、top-k、索引和 BlockMask 构造会产生额外开销。因此不能只根据理论 QK 比例判断实际速度，必须使用目标 GPU 完整视频端到端计时。

---

## 五、提出的 Adaptive 多路 TC-STA

### 5.1 多路路线置信度

Adaptive 不固定使用 Top-1 路线，而是根据路线得分差决定路线数量。

定义最高和次高路线质量为 `g1`、`g2`，置信度为：

```text
c = (g1 - g2) / max(abs(g1), 1e-6)
```

默认前 35 个去噪步使用：

| 置信度 | 使用路线 |
|---|---|
| `c >= 0.35` | Top-1 |
| `0.15 <= c < 0.35` | Top-2 |
| `c < 0.15` | Top-3 |

第 35 步之后，采用更省计算的阈值：

| 置信度 | 使用路线 |
|---|---|
| `c >= 0.08` | Top-1 |
| `0.02 <= c < 0.08` | Top-2 |
| `c < 0.02` | Top-3 |

这样做的原因是：前期去噪更重视结构建立，使用保守阈值；后期主要进行细节修正，适当减少路线宽度可以降低开销，同时通过 Full head 和 STA 局部窗口保留主要上下文。

### 5.2 离线 full-head 筛选

Adaptive 使用 energy-safe 策略，将 200 个经过误差筛选的 full-head 点改写为 `(5,3,5)`。筛选条件为：

```text
16 条 prompt 上的 mean contribution <= 0.002
16 条 prompt 上的 P90 contribution <= 0.005
```

策略变化如下：

| 项目 | 原 STA | Adaptive energy-safe |
|---|---:|---:|
| full head 点数 | 8,845 | 8,645 |
| `(5,3,5)` 点数 | 2,269 | 2,469 |
| 改写点数 | — | 200 |

其他窗口数量保持不变，因此 Adaptive 的新增稀疏化范围受到限制。

### 5.3 Blackwell 专用实现优化

针对 RTX PRO 6000 Blackwell，Adaptive 入口还使用了以下实现优化：

- dense head 使用 Wan 官方 FlashAttention 路径。
- 模型在整个 denoising loop 中保持在 GPU，避免重复 `model.to(device)`。
- 路由池化使用 BF16 reduction，再转换为 FP32 计算 route score。
- local head 按数量分桶，减少 FlexAttention 的无效 head padding。
- 合并 Q/K tile pooling，避免固定和动态路由重复池化。
- 使用布尔 scatter 构造路线并集。
- 使用 Triton kernel 融合 QKV 打包和输出回写。
- Adaptive 的两个 CFG 分支共享路由结果。
- 路由缓存同时保存已构造的 BlockMask，第二个 CFG 分支直接复用。

其中，FlashAttention、BF16 pooling、循环外 `model.to` 和 CFG route reuse 只在 Adaptive 入口启用。Full、STA、TC-STA 的默认 backend 和 device handling 保持基线行为。

---

## 六、RTX PRO 6000 Blackwell 环境适配

本项目单独建立了 STA-Blackwell 环境，没有修改 UniVTAC 环境。

| 项目 | 当前配置 |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| Compute Capability | `(12,0)` |
| Python | STA-Blackwell 专用环境 |
| Python 路径 | `/home/wyq/miniconda3/envs/STA-Blackwell/bin/python` |
| PyTorch | `2.7.0+cu128` |
| Triton | `3.5.1` |
| CUDA wheel | 12.8 |

### 6.1 主要兼容问题

早期 PyTorch/Triton 组合在 FlexAttention 编译阶段出现：

```text
computeCapability not supported
```

随后发现 Blackwell 还涉及 PyTorch 2.7 与 Triton 3.5 的接口差异，包括 Triton launcher hook、`triton_key`、Inductor Triton 探测和属性描述器接口。

### 6.2 当前解决方案

项目在 STA 代码中加入了 Blackwell compatibility layer：

- 为 Triton compiler 补充 `triton_key`。
- 补充缺失的 launcher hook 属性。
- 清理 PyTorch 对 Triton 可用性的缓存探测。
- 修复 PyTorch 2.7 与 Triton 3.5 的属性描述器表示。
- 将 STA 的 TorchInductor 编译缓存与其他项目分离。
- 将编译线程限制在稳定配置，规避首次编译中的进程同步问题。

当前 RTX PRO 6000 已可以完成真实 Wan2.1-T2V-1.3B 50 步视频生成和四种算法对比。

---

## 七、最终四算法对比实验

### 7.1 实验条件

四种算法使用相同设置：

| 项目 | 设置 |
|---|---|
| 模型 | Wan2.1-T2V-1.3B |
| GPU | RTX PRO 6000 Blackwell |
| 分辨率 | 832×480 |
| 帧数 | 81 |
| 去噪步数 | 50 |
| CFG guidance | 6 |
| shift | 8 |
| seed | 1234 |
| prompt | `A 3D model of a 1800s victorian house.` |
| 质量参考 | Full 生成视频 |

端到端耗时包括模型加载、文本编码、50 步去噪、VAE 解码和视频写出。去噪耗时由 attention bridge 在模型进入 denoising loop 后单独记录。

### 7.2 最新结果

以下为当前保留的默认结果：

| 方法 | 去噪耗时/s | 端到端耗时/s | 相对 Full 节省 | RMSE↓ | PSNR/dB↑ | SSIM↑ | Temporal SSIM↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | — | 201.50 | 0.00% | 0 | 参考 | 参考 | 参考 |
| STA | 111.41 | 186.61 | 7.39% | 36.091 | 16.983 | 0.6685 | 0.9562 |
| TC-STA | 112.61 | 187.70 | 6.85% | 31.020 | 18.298 | 0.7208 | 0.9601 |
| Adaptive 多路 TC-STA | **108.40** | **185.39** | **8.00%** | **30.432** | **18.464** | **0.7234** | **0.9631** |

Adaptive 与 TC-STA 的差异：

- 端到端耗时减少约 2.31 秒。
- 去噪耗时减少约 4.21 秒。
- PSNR 提高约 0.17 dB。
- SSIM 提高约 0.0026。
- Temporal SSIM 提高约 0.0029。

### 7.3 指标解释

- **RMSE**：与 Full 视频逐像素比较的 8-bit 均方根误差，越低越好。
- **PSNR**：与 Full 视频的重建相似度，越高越好。
- **SSIM**：结构相似度，越高表示与 Full teacher 的空间结构越接近。
- **Temporal SSIM**：视频相邻帧的时序结构相似度，用于观察时间稳定性。

这些指标衡量的是压缩方法与 Full teacher 的一致性，不等同于人类主观质量，也不能代替 VBench、FVD 等通用生成质量指标。目前正式对比主要使用一条 Victorian prompt，因此不能据此宣称对所有 prompt 都具有相同收益。

---

## 八、优化过程与消融结论

### 8.1 已采用的优化

| 优化 | 结果 |
|---|---|
| FlashAttention dense head | Adaptive 去噪耗时下降，保留为默认 |
| 循环外 `model.to(device)` | 减少重复设备迁移，保留为默认 |
| BF16 route pooling | 池化微基准约从 0.377 ms 降至 0.158 ms，质量变化很小 |
| CFG route reuse | 第二 CFG 分支复用路由和 BlockMask，保留为默认 |
| late route threshold | 后 15 步使用 `0.08/0.02`，最终约 8% 端到端节省 |

### 8.2 已验证但没有采用的方案

| 方案 | 结论 |
|---|---|
| CFG batch=2 | RTX PRO 6000 上没有速度收益，去噪反而增加约 1.21 秒 |
| 全程低阈值 | 速度略快，但 SSIM 降到约 0.7230，质量不如分段阈值稳定 |
| 第 30 步开始低阈值 | 端到端约 184.79 秒，但 SSIM 降到约 0.7213，未采用 |
| 固定锚点从 8 降到 4 | 质量略好但实际端到端变慢，未采用 |
| 关闭 fixed-anchor gate | 去噪略快，端到端变慢，未采用 |
| route refresh interval=2 | 去噪有所下降，但出现额外编译和调度开销，端到端不稳定 |
| QKV 三线性层合并 | 独立 GEMM 微基准有收益，真实视频推理变慢，已撤回 |
| head bucket 大幅调整 | 单层收益约 0.68%，不足以抵消新增编译形状 |

### 8.3 当前性能瓶颈

当前 Adaptive 的理论有效 QK 比例已经约为 Full 的一半，但实际速度提升没有达到理论比例，主要原因是：

1. 路由池化和候选 QK 产生额外 kernel。
2. 动态路线需要构造 membership、union 和 BlockMask。
3. FlexAttention 为稳定编译形状仍有 padding。
4. CUDA kernel 调度和 Python/host 侧索引操作占据额外时间。
5. VAE、文本编码、模型加载和视频写出不属于 attention 加速范围。

因此当前从 Full 到 Adaptive 的端到端节省约为 8%，不能把理论 QK 减少比例直接表述为端到端加速比例。

---

## 九、代码结构与可复现产物

### 9.1 核心代码

| 文件 | 作用 |
|---|---|
| `correspondence_sta_experiment/code/correspondence_hybrid_flex.py` | 参考 TC-STA / Adaptive 注意力实现 |
| `correspondence_sta_experiment/code/correspondence_hybrid_flex_fast.py` | Blackwell production fast path |
| `correspondence_sta_experiment/code/correspondence_bridge.py` | 将算法接入 Wan self-attention |
| `correspondence_sta_experiment/code/run_correspondence_wan.py` | 运行包装器和参数解析 |
| `saswa.py` | tile pooling 和基础 STA 路由工具 |
| `saswa_flex.py` | FlexAttention BlockMask 和 Triton 兼容层 |
| `scripts/run_reproduction.sh` | Full、STA、TC-STA、Adaptive 统一入口 |
| `scripts/run_blackwell_comparison.sh` | Blackwell 四算法比较入口 |
| `adaptive_multiroute_experiment/strategy_energy_safe.json` | 推荐 Adaptive 策略 |

### 9.2 当前推荐运行命令

使用独立 STA-Blackwell 环境：

```bash
cd /home/wyq/STA
bash scripts/run_blackwell_comparison.sh
```

如果只运行推荐 Adaptive：

```bash
cd /home/wyq/STA
PYTHON_BIN=/home/wyq/miniconda3/envs/STA-Blackwell/bin/python \
bash scripts/run_reproduction.sh adaptive
```

默认输出包括：

- `adaptive.mp4`
- `adaptive.wall_seconds.txt`
- `adaptive.attention.json`
- `comparison_metrics.json`

### 9.3 当前保留结果

- `results/full_default_optimized_20261118/`
- `results/sta_default_optimized_20261118/`
- `results/tc_sta_default_optimized_20261118/`
- `results/adaptive_late_margin_schedule_20261118/`
- `results/compare_20261118_104744/`

---

## 十、正确性验证

当前代码已完成以下验证：

- Python 模块编译检查通过。
- shell 脚本语法检查通过。
- 21 项单元测试通过。
- 参考路径和 fast path 的 mask equivalence 检查通过。
- fast/reference mask 的最大绝对误差为 `0`。
- RTX PRO 6000 上已完成 50 步、81 帧真实视频生成。
- 四种算法使用相同 prompt、seed、采样步数和分辨率完成对比。

验证重点包括：

1. tile geometry 是否一致。
2. route union 是否发生漏连或错误扩窗。
3. padding token 是否被正确屏蔽。
4. Full head 是否仍然执行 dense attention。
5. CFG 两分支的路由缓存是否只在 Adaptive 生效。
6. Full、STA、TC-STA 是否保持冻结的基线行为。

---

## 十一、当前成果总结

截至当前阶段，项目已经完成：

1. 完成 Wan2.1-T2V-1.3B 的 STA 离线标定和策略加载。
2. 完成 TC-STA 置信度门控时序对应算法。
3. 完成 Adaptive Top-1/2/3 多路路线选择算法。
4. 完成 200 个低风险 full-head 点的 energy-safe 策略改写。
5. 完成 RTX PRO 6000 Blackwell 独立环境适配。
6. 解决 FlexAttention/Triton 在 compute capability 12.0 上的编译兼容问题。
7. 完成 FlashAttention、BF16 pooling、BlockMask cache 等 Adaptive 专用优化。
8. 完成 Full、STA、TC-STA、Adaptive 四算法统一对比。
9. 在当前测试设置下，Adaptive 达到约 8.00% 端到端耗时节省。
10. Adaptive 的 PSNR、SSIM 和 Temporal SSIM 均高于当前 TC-STA 结果。

当前最重要的阶段性结论是：

> Adaptive 多路 TC-STA 已经在 RTX PRO 6000 Blackwell 上完成可运行、可复现和可测量验证。相对于 Full，端到端耗时约减少 8%；相对于 TC-STA，Adaptive 在当前 prompt 上同时获得了更低耗时和更高的 Full-teacher 相似度。

该结论属于单 prompt 的阶段性结果，不能直接推广到所有视频内容。

---

## 十二、存在的问题与风险

### 12.1 泛化验证不足

目前完整的 RTX PRO 6000 四算法表主要基于 Victorian house prompt。已有历史实验包含多 prompt 结果，但当前还缺少在同一 Blackwell 环境、同一默认配置下的完整多 prompt 统计。

### 12.2 质量指标范围有限

当前主要使用 RMSE、PSNR、SSIM 和 Temporal SSIM。它们衡量与 Full teacher 的一致性，不能完整反映文本一致性、动作自然度、物体身份保持和视觉审美。

### 12.3 动态路由的额外开销

理论稀疏比例没有完全转化为端到端加速。后续还需要继续降低 mask 构造、route union 和 host-side indexing 的开销。

### 12.4 编译形状限制

RTX PRO 6000 当前使用稳定 shape 和 head bucket 策略。过多动态 shape 会触发重新编译，可能抵消局部注意力节省，甚至造成显存峰值上升。

---

## 十三、下一阶段计划

本项目已补充完成 8 条覆盖人物运动、多物体交互、镜头移动、动态纹理和静态建筑的 Blackwell 多提示词实验。每条提示词的四种方法使用相同 seed，耗时波动较大的舞蹈和动态海面样本完成了重复测量。详细的逐提示词结果、类别均值、重复耗时和质量表见 [八提示词补充实验报告](MIDTERM_8PROMPT_RESULTS_zh.md)。补充实验中 Adaptive 的平均端到端节省为 9.53%，平均 PSNR 和 SSIM 高于 TC-STA。

### 13.1 多 prompt 统计

在 Blackwell 上使用至少 8 条 prompt，覆盖以下场景：

- 大幅运动人物。
- 多物体交互。
- 镜头平移和旋转。
- 水面、烟雾、火焰等高频动态纹理。
- 静态建筑和低运动场景。

每个 prompt 使用相同 seed 和采样设置，报告均值、标准差、最差样本和失败样本。

### 13.2 进一步压缩路由开销

优先考虑：

1. 将 pooling、route score 和 membership union 合并为 Triton kernel。
2. 预计算固定 tile geometry 和静态路线索引。
3. 只对置信度接近阈值的 tile 执行完整三路线评分。
4. 针对低运动后期步骤使用更小的候选集合。
5. 研究 BlockMask 的跨 CFG、跨层复用边界，避免引入质量回退。
6. 进一步减少局部 head 的 padding，同时控制编译 shape 数量。

### 13.3 完善生成质量评估

继续补充：

- VBench 语义一致性。
- 动作和时序稳定性指标。
- FVD 或同类视频分布指标。
- 人工盲测。
- 失败案例和伪影分类统计。

### 13.4 论文和答辩材料

中期答辩建议重点展示：

1. Full、STA、TC-STA、Adaptive 的结构差异。
2. Adaptive 动态路线的示意图。
3. RTX PRO 6000 Blackwell 适配前后的编译错误和解决流程。
4. 四算法速度质量表。
5. Adaptive 的路由数量和后期阈值策略。
6. 质量保持与速度提升之间的消融实验。
7. 当前局限和下一阶段多 prompt 验证计划。

---

## 十四、答辩时可以直接使用的结论

本项目针对 Wan2.1-T2V-1.3B 视频生成中的 self-attention 计算开销，构建了从 STA、TC-STA 到 Adaptive 多路 TC-STA 的逐步改进方法。STA 通过离线 Full teacher 标定静态稀疏窗口，TC-STA 进一步利用池化 Q/K 进行时序对应和置信度门控，Adaptive 则根据每个 query tile 的路线置信度动态选择一到三条注意力路线。

项目已经完成 RTX PRO 6000 Blackwell 独立环境适配，解决了 PyTorch 2.7、Triton 3.5 与 FlexAttention 在 compute capability 12.0 上的编译兼容问题。当前在 832×480、81 帧、50 步的统一设置下，Full 端到端耗时为 201.50 秒，Adaptive 为 185.39 秒，节省约 8.00%；Adaptive 相对 TC-STA 的 PSNR、SSIM 和 Temporal SSIM 分别提高约 0.17 dB、0.0026 和 0.0029。

目前结果已经证明方法具备可运行性、可复现性和初步性能收益。下一阶段将重点完成多 prompt、多场景和 VBench 评估，并继续优化动态路由与 BlockMask 构造开销，争取在保持质量的情况下进一步接近 10% 端到端加速目标。

