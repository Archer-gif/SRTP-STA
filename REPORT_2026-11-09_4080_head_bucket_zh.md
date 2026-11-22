# RTX 4080 头分桶内核实验

日期：2026-11-09

## 目的

针对 TC-STA 快速路径在 FlexAttention 中为局部头补齐到固定桶位的开销，依据校准策略中各局部头数量的出现频率选择分桶。该改动只改变 FlexAttention 的头维度填充，不改变路由、可见 key 集合或注意力计算规则。

## 环境与方法

- GPU：NVIDIA GeForce RTX 4080 Laptop GPU，12 GB
- 环境：WSL Ubuntu 24.04，Python 3.12，PyTorch 2.13.0+cu129
- 策略：`sta_calibration_50/strategies/sta_strategy_mse_0p02.json`，50 步 × 30 层
- 合成 QKV：`[1, 32760, 12, 128]`，BF16；token grid 为 `(21, 30, 52)`；features 为 1536 维
- 对照：原 `(4, 8, 12)` 与优化 `(2, 4, 6, 9, 12)`；末尾 12 为兼容兜底
- 每种局部头数先做 4 次预热，再以交替顺序进行 20 组配对 CUDA-event 测量；加权时延按策略中该头数的频率统计

本机无 Wan 权重，因此这里是完整 Wan token 几何上的合成注意力基准，不包含模型加载、去噪循环、视频生成或 VBench 质量评估。

## 结果

策略的局部头数量频率为：0 头 525 层步、1 头 99、2 头 186、3 头 109、4 头 123、5 头 149、6 头 146、7 头 105、8 头 34、9 头 24，共 1,500 个层步。

| 指标 | 原分桶 `(4,8,12)` | 优化分桶 `(2,4,6,9,12)` |
| --- | ---: | ---: |
| 加权填充头槽 | 1,694 | 601 |
| 相对有效局部头槽的填充 | 41.0% | 14.5% |

两轮配对运行的频率加权稳态延迟如下：

| 运行 | 原分桶 | 优化分桶 | 延迟变化 |
| --- | ---: | ---: | ---: |
| 1 | 100.37 ms | 98.58 ms | 快 1.79% |
| 2 | 108.28 ms | 106.97 ms | 快 1.21% |
| 两轮平均变化 |  |  | 快约 1.50% |

两轮中 9 种非零局部头数的掩码集合均相同，基线与优化输出最大绝对误差均为 0。另在参考实现上检查了 step 12、layer 0：掩码相同，输出最大绝对误差为 0。

## 复现

在 WSL 中从仓库目录运行。`CPATH` 指向用户目录下提取的 Python 3.12 开发头文件，供 Triton 编译使用：

```bash
CPATH=/home/wsh1qi/.local/python-dev/usr/include:/home/wsh1qi/.local/python-dev/usr/include/python3.12 \
PYTHONPATH=/mnt/c/Users/11570/Desktop/SRTP-STA-main \
/home/wsh1qi/.venvs/srtpsta-gpu/bin/python \
correspondence_sta_experiment/code/benchmark_head_buckets.py \
--strategy sta_calibration_50/strategies/sta_strategy_mse_0p02.json \
--max-buckets 4 --warmup 4 --repeats 20
```

这个小幅延迟收益只适用于本次快速注意力路径与测试环境，不能外推为完整视频生成加速或画质结论。后续获得 Wan 权重后，仍需进行真实模型端到端计时和视频质量回归。
