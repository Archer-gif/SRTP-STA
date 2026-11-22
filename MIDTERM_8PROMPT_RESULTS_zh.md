# RTX PRO 6000 Blackwell 八提示词补充实验报告

更新时间：2026 年 11 月 22 日

实验目录：`/home/wyq/STA/results/midterm_20261122/`

本实验用于中期答辩前补充多场景结果，比较 Full、STA、TC-STA 和 Adaptive 多路 TC-STA 四种方法在不同视频内容上的速度和质量表现。

## 1. 实验设置

四种方法使用完全相同的模型、分辨率、采样参数和提示词。每条提示词的四种方法使用相同随机种子 `1234`。

| 项目 | 设置 |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| PyTorch | 2.7.0+cu128 |
| Triton | 3.5.1 |
| 模型 | Wan2.1-T2V-1.3B |
| 分辨率 | 832×480 |
| 视频帧数 | 81 |
| 去噪步数 | 50 |
| guidance scale | 6 |
| shift | 8 |
| seed | 1234 |
| 文本编码 | T5 CPU offload |
| 质量参考 | 同一提示词、同一 seed 的 Full 输出 |

端到端时间来自脚本的 `.wall_seconds.txt`，包括模型加载、文本编码、去噪、VAE 解码和视频写出。去噪时间来自三种稀疏方法的 `attention.json`，只覆盖 denoising loop。

## 2. 提示词覆盖范围

本轮共使用 8 条提示词，覆盖人物运动、多物体交互、镜头移动、动态纹理和静态建筑五类场景。

| 编号 | 类别 | 提示词主题 |
|---|---|---|
| 1 | 人物运动 | 舞台上的快速旋转舞蹈，裙摆和头发随动作运动 |
| 2 | 人物运动 | 骑自行车沿林荫城市街道快速行驶，镜头跟拍 |
| 3 | 多物体交互 | 厨师在繁忙厨房中翻炒蔬菜，刀具、碗、蒸汽和食材同时运动 |
| 4 | 多物体交互 | 户外市场中彩色灯笼上升，人群、摊位和旗帜同时出现 |
| 5 | 镜头移动 | 无人机向前穿过峡谷，经过岩壁、雾气和瀑布 |
| 6 | 镜头移动 | 镜头环绕雨夜街道上的红色汽车，拍摄霓虹灯倒影 |
| 7 | 动态纹理 | 暴风雨海面、撞击岩石的海浪、白色泡沫和雨水 |
| 8 | 静态建筑 | 金色时刻花园中的 1800 年代维多利亚式房屋 |

完整提示词保存在 [midterm_prompts_20261122.tsv](/home/wyq/STA/midterm_prompts_20261122.tsv:1)。

## 3. 第一轮与重复测量

第一轮完成了 8 条提示词的 32 个视频。根据第一轮端到端耗时，舞蹈样本的 Full 时间为 229.97 秒，明显高于其他样本。动态海面样本的 Adaptive 节省比例为 11.71%，也进行了重复测量。

以下两个样本各重复完整运行四种算法一次：

| 样本 | 首轮 Full/Adaptive | 重复 Full/Adaptive | 处理方式 |
|---|---:|---:|---|
| person_dancer | 229.97 / 188.57 s | 211.44 / 192.87 s | 对四种方法的耗时取两次平均 |
| dynamic_ocean | 212.40 / 187.53 s | 215.31 / 193.72 s | 对四种方法的耗时取两次平均 |

重复运行的质量指标与首轮完全一致，说明固定 prompt 和 seed 下生成结果是确定的。重复测量主要修正 GPU 调度、首次编译和系统状态造成的计时波动。最终汇总中的两条重复样本使用两次运行的平均耗时，其余样本使用首轮耗时。

## 4. 每条提示词的速度结果

表中的耗时是端到端时间，Adaptive 节省比例以同一提示词的 Full 时间为基准。

| 提示词 | 类别 | Full/s | STA/s | TC-STA/s | Adaptive/s | Adaptive 节省 |
|---|---|---:|---:|---:|---:|---:|
| person_dancer | 人物运动 | 220.70 | 196.42 | 195.70 | **190.72** | **13.59%** |
| person_cyclist | 人物运动 | 204.59 | 188.85 | 193.93 | **186.19** | **8.99%** |
| multi_objects_chef | 多物体交互 | 207.16 | 193.23 | 191.35 | **190.60** | **7.99%** |
| multi_objects_market | 多物体交互 | 203.65 | 192.77 | 193.81 | **189.56** | **6.92%** |
| camera_drone | 镜头移动 | 204.34 | 188.74 | 194.63 | **186.06** | **8.95%** |
| camera_orbit | 镜头移动 | 206.48 | 192.11 | 194.31 | **189.25** | **8.34%** |
| dynamic_ocean | 动态纹理 | 213.86 | 193.39 | 192.20 | **190.63** | **10.86%** |
| static_architecture | 静态建筑 | 206.99 | 188.95 | 191.63 | **185.06** | **10.59%** |

各样本的 Adaptive 节省范围为 6.92%–13.59%，平均为 **9.53%**，总体标准差约 1.95 个百分点。Adaptive 在 8 条提示词上都比对应 Full 更快。

按场景类别计算的 Adaptive 平均节省如下：

| 类别 | 样本数 | Adaptive 平均节省 |
|---|---:|---:|
| 人物运动 | 2 | 11.29% |
| 多物体交互 | 2 | 7.46% |
| 镜头移动 | 2 | 8.65% |
| 动态纹理 | 1 | 10.86% |
| 静态建筑 | 1 | 10.59% |

## 5. 每条提示词的质量结果

质量指标均以同一提示词的 Full 视频为参考。RMSE 越低越好，PSNR、SSIM 和 Temporal SSIM 越高越好。

### 5.1 PSNR

| 提示词 | STA/dB | TC-STA/dB | Adaptive/dB | Adaptive 相对 TC-STA |
|---|---:|---:|---:|---:|
| person_dancer | 14.720 | 16.671 | **17.250** | +0.579 |
| person_cyclist | 11.054 | 12.098 | **12.429** | +0.331 |
| multi_objects_chef | 13.554 | 16.003 | **16.051** | +0.049 |
| multi_objects_market | 9.834 | 10.228 | **10.235** | +0.006 |
| camera_drone | 20.228 | 21.337 | **21.569** | +0.232 |
| camera_orbit | 12.228 | 12.897 | **13.180** | +0.283 |
| dynamic_ocean | 16.796 | 17.304 | **17.427** | +0.124 |
| static_architecture | 16.055 | 16.779 | **16.811** | +0.032 |
| **平均** | **14.309** | **15.415** | **15.619** | **+0.205** |

### 5.2 SSIM

| 提示词 | STA | TC-STA | Adaptive | Adaptive 相对 TC-STA |
|---|---:|---:|---:|---:|
| person_dancer | 0.6538 | 0.7163 | **0.7394** | +0.0231 |
| person_cyclist | 0.3867 | 0.4393 | **0.4507** | +0.0114 |
| multi_objects_chef | 0.5481 | 0.6381 | **0.6457** | +0.0076 |
| multi_objects_market | 0.3282 | 0.3401 | **0.3451** | +0.0050 |
| camera_drone | 0.6001 | 0.6231 | **0.6321** | +0.0089 |
| camera_orbit | 0.3976 | 0.4105 | **0.4262** | +0.0157 |
| dynamic_ocean | 0.6190 | **0.6461** | 0.6444 | -0.0017 |
| static_architecture | 0.5399 | **0.5835** | 0.5788 | -0.0047 |
| **平均** | **0.5092** | **0.5496** | **0.5578** | **+0.0082** |

### 5.3 Temporal SSIM

| 提示词 | STA | TC-STA | Adaptive | Adaptive 相对 TC-STA |
|---|---:|---:|---:|---:|
| person_dancer | 0.8297 | **0.8438** | 0.8418 | -0.0020 |
| person_cyclist | 0.5773 | **0.5274** | 0.5162 | -0.0111 |
| multi_objects_chef | 0.8742 | 0.8863 | **0.8872** | +0.0008 |
| multi_objects_market | **0.8023** | 0.7987 | 0.7929 | -0.0058 |
| camera_drone | 0.8035 | 0.7908 | **0.7910** | +0.0002 |
| camera_orbit | 0.7248 | **0.7296** | 0.7212 | -0.0084 |
| dynamic_ocean | 0.8634 | 0.8791 | **0.8799** | +0.0007 |
| static_architecture | 0.9458 | 0.9415 | **0.9490** | +0.0075 |
| **平均** | **0.8026** | **0.7996** | **0.7974** | **-0.0022** |

Adaptive 的平均 PSNR 和 SSIM 高于 TC-STA。Temporal SSIM 平均值略低于 TC-STA，主要受人物骑行、市场灯笼和镜头环绕样本影响。Temporal SSIM 衡量相邻帧结构相似度，较高数值也可能对应运动幅度较小，因此需要结合视频画面和动作指标判断。

## 6. 八条提示词的平均结果

重复样本的耗时使用两次运行的平均值，质量使用确定性的首轮视频指标。

| 方法 | 平均去噪耗时/s | 平均端到端耗时/s | 平均相对 Full 节省 | 平均 RMSE | 平均 PSNR/dB | 平均 SSIM | 平均 Temporal SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | — | 208.47 | 0.00% | 参考 | 参考 | 参考 | 参考 |
| STA | 112.30 | 191.81 | 7.96% | 52.285 | 14.309 | 0.5092 | 0.8026 |
| TC-STA | 114.34 | 193.45 | 7.15% | 46.382 | 15.415 | 0.5496 | 0.7996 |
| Adaptive 多路 TC-STA | **108.83** | **188.51** | **9.53%** | **45.367** | **15.619** | **0.5578** | **0.7974** |

Adaptive 相对 TC-STA 的平均变化如下：

- 平均端到端耗时减少约 4.94 秒。
- 平均去噪耗时减少约 5.51 秒。
- 平均 PSNR 提高约 0.205 dB。
- 平均 SSIM 提高约 0.0082。
- 平均 Temporal SSIM 低约 0.0022。

Adaptive 在这 8 条提示词上的平均端到端节省为 9.53%，接近 10% 目标。由于样本数量仍然有限，答辩中应报告均值和单样本范围，不宜只引用最高的 13.59% 样本。

## 7. 结果分析

### 7.1 人物运动

舞蹈和骑行样本中，Adaptive 相对 TC-STA 的 PSNR 分别提高 0.579 dB 和 0.331 dB，SSIM 分别提高 0.0231 和 0.0114。人物运动中的局部时序对应能够帮助路线选择，但 Temporal SSIM 没有同步提高，说明结构相似度提升与动作连续性指标之间存在差异。

### 7.2 多物体交互

厨房和市场样本中，Adaptive 相对 TC-STA 的 SSIM 分别提高 0.0076 和 0.0050。多物体交互的平均速度节省为 7.46%，低于其他类别，说明复杂场景中的路由评分和稀疏 mask 开销仍然较明显。

### 7.3 镜头移动

峡谷无人机和雨夜汽车样本中，Adaptive 平均节省 8.65%，PSNR 均高于 TC-STA。镜头环绕样本的绝对质量指标较低，说明长距离视角变化仍是当前方法需要继续验证的场景。

### 7.4 动态纹理与静态建筑

动态海面中 Adaptive 的 PSNR 高于 TC-STA，SSIM 低约 0.0017。静态建筑中 Adaptive 比 TC-STA 快约 6.57 秒，Temporal SSIM 提高约 0.0075，但空间 SSIM 低约 0.0047。静态场景的结果说明速度收益稳定，但不同质量指标可能出现轻微方向差异。

## 8. 重复测量结果

| 样本 | 方法 | 首轮耗时/s | 重复耗时/s | 平均耗时/s | 变化 |
|---|---|---:|---:|---:|---:|
| person_dancer | Full | 229.97 | 211.44 | 220.70 | -18.53 |
| person_dancer | STA | 198.43 | 194.40 | 196.42 | -4.03 |
| person_dancer | TC-STA | 195.66 | 195.74 | 195.70 | +0.08 |
| person_dancer | Adaptive | 188.57 | 192.87 | 190.72 | +4.30 |
| dynamic_ocean | Full | 212.40 | 215.31 | 213.86 | +2.91 |
| dynamic_ocean | STA | 193.21 | 193.57 | 193.39 | +0.36 |
| dynamic_ocean | TC-STA | 193.40 | 191.00 | 192.20 | -2.40 |
| dynamic_ocean | Adaptive | 187.53 | 193.72 | 190.63 | +6.19 |

重复结果表明 Full 的人物舞蹈样本和 Adaptive 的动态海面样本受运行状态影响较大。对两次结果取平均后，整体均值比只使用第一轮结果更稳定。

## 9. 生成文件与复现实验

提示词清单：

- [midterm_prompts_20261122.tsv](/home/wyq/STA/midterm_prompts_20261122.tsv:1)

批量运行脚本：

- [run_midterm_8prompt_blackwell.sh](/home/wyq/STA/scripts/run_midterm_8prompt_blackwell.sh:1)

汇总脚本：

- [summarize_midterm_8prompt.py](/home/wyq/STA/scripts/summarize_midterm_8prompt.py:1)

原始汇总：

- [midterm_summary_with_repeats.json](/home/wyq/STA/results/midterm_20261122/midterm_summary_with_repeats.json:1)
- [midterm_summary_with_repeats.csv](/home/wyq/STA/results/midterm_20261122/midterm_summary_with_repeats.csv:1)

每条提示词的结果目录位于：

```text
results/midterm_20261122/person_dancer/
results/midterm_20261122/person_cyclist/
results/midterm_20261122/multi_objects_chef/
results/midterm_20261122/multi_objects_market/
results/midterm_20261122/camera_drone/
results/midterm_20261122/camera_orbit/
results/midterm_20261122/dynamic_ocean/
results/midterm_20261122/static_architecture/
```

每个目录包含四种方法的视频、`.wall_seconds.txt`、稀疏方法的 `attention.json`、`comparison_metrics.json` 和实验配置。

重新运行全部第一轮样本：

```bash
cd /home/wyq/STA
bash scripts/run_midterm_8prompt_blackwell.sh
```

如果需要指定结果目录：

```bash
bash scripts/run_midterm_8prompt_blackwell.sh \
  /home/wyq/STA/midterm_prompts_20261122.tsv \
  /home/wyq/STA/results/midterm_20261122_rerun
```

## 10. 中期答辩可使用的结论

在 RTX PRO 6000 Blackwell 上，项目使用 8 条覆盖人物运动、多物体交互、镜头移动、动态纹理和静态建筑的提示词，完成了 32 个第一轮视频，并对两个耗时波动较大的样本进行了完整重复测量。所有方法使用相同的 Wan2.1-T2V-1.3B、分辨率、采样参数和随机种子。

经过重复测量平均后，STA、TC-STA 和 Adaptive 的平均端到端耗时分别为 191.81 秒、193.45 秒和 188.51 秒，Full 为 208.47 秒。相对 Full，三种方法平均节省 7.96%、7.15% 和 9.53%。Adaptive 的平均 PSNR 为 15.619 dB，平均 SSIM 为 0.5578，均高于 TC-STA 的 15.415 dB 和 0.5496。

Adaptive 在 8 条提示词上的速度收益范围为 6.92%–13.59%，质量表现随场景变化。人物运动、镜头移动和动态纹理中，Adaptive 的 PSNR 多数高于 TC-STA。市场灯笼、雨夜汽车和静态建筑样本中，Temporal SSIM 或 SSIM 存在轻微下降，说明后续仍需增加提示词数量和补充 VBench 等感知质量指标。

本轮实验将项目从单一 Victorian prompt 的初步结论扩展到五类场景，并给出了平均性能、单样本范围和重复计时结果。当前 Adaptive 的平均端到端节省已经接近 10% 目标，下一步继续扩大 prompt 数量并分析失败样本，有助于建立更稳定的泛化结论。

