# RTX 4080 STA 快速路径基准

日期：2026-11-09

## 结论

**口径更正：**下表最初报告的 **11.90% 至 12.22%** 只覆盖有局部头的调用，排除了策略中 525 次全密集调用，因此不能作为整个策略的加速结果。将这 525 次调用纳入 1,500 个层步频次后，在后续优化前测得两轮分别为 8.08% 和 8.65%，尚未达到 10% 总体门槛。当前代码又加入全密集直通和局部路由 QKV 零拷贝视图；需用 `TRAIN_TEST_4080.md` 的全量基准命令重新测量后再判断是否达标。

以下数字用于保留最初的局部头子集实验记录，不代表当前代码的总体成绩。掩码与输出等价测试覆盖的是注意力调用；它不等于端到端视频生成提速，也不是 VBench 或视觉质量评测。当前没有本地 Wan 权重，无法验证真实视频的端到端效果。

## 环境与基准

- GPU：NVIDIA GeForce RTX 4080 Laptop GPU，12 GB
- 环境：WSL Ubuntu 24.04，Python 3.12，PyTorch 2.13.0+cu129，Triton 3.7.1
- 输入：合成 BF16 Q/K/V，形状 `[1, 32760, 12, 128]`；token grid `(21, 30, 52)`；特征维度 1536
- 策略：`sta_calibration_50/strategies/sta_strategy_mse_0p02.json`，相同的 adaptive route 配置
- 计时：每种头数组合先预热 4 次，再做 20 次交替顺序 CUDA-event 配对；按策略中每种组合出现频率加权
- 快速路径：按频率优化的局部头 bucket `(2, 4, 6, 9, 12)`、路由集合并，以及 Triton 融合 QKV 打包和输出散射

## 结果

| 配对运行（仅非零局部头子集） | Reference 加权中位延迟 | 快速路径加权中位延迟 | 子集提速 | 掩码一致 | 最大输出绝对误差 |
| --- | ---: | ---: | ---: | --- | ---: |
| 1 | 107.802 ms | 94.624 ms | 12.22% | 是，9/9 | 0 |
| 2 | 110.976 ms | 97.773 ms | 11.90% | 是，9/9 | 0 |

提速计算为 `1 - fast/reference`。单独测量时，融合打包/散射约带来 1.6% 的增益；该结果仅属于局部头子集。单项增益不能与整体结果重复相加。

## 复现

从仓库根目录在 WSL 中运行：

```bash
wsl -d Ubuntu-24.04 -- env \
  CPATH=/home/wsh1qi/.local/python-dev/usr/include:/home/wsh1qi/.local/python-dev/usr/include/python3.12 \
  PYTHONPATH=/mnt/c/Users/11570/Desktop/SRTP-STA-main \
  /home/wsh1qi/.venvs/srtpsta-gpu/bin/python \
  /mnt/c/Users/11570/Desktop/SRTP-STA-main/correspondence_sta_experiment/code/benchmark_reference_vs_fast_4080.py \
  --strategy /mnt/c/Users/11570/Desktop/SRTP-STA-main/sta_calibration_50/strategies/sta_strategy_mse_0p02.json \
  --warmup 4 --repeats 20
```

快速路径的融合算子与非融合 PyTorch pack/unpack 路径已逐头数组合比对，掩码和 BF16 输出完全相同。无 Triton 的环境会回退到非融合路径。

## 质量与性能边界

本次加速不改变路由决策、注意力可见集合或 attention 数学，因此对于相同输入的注意力输出与 reference 完全一致。这可以排除该实现优化引入的额外近似误差，但不能替代扩散过程误差传播、真实视频观感或 VBench 质量回归。获得 Wan 权重后，应在固定提示词、seed、步数和分辨率下测量端到端生成时间，并对输出视频执行相同质量评测，再据此报告最终提速和质量差异。
