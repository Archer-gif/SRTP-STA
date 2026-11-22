# 三基线对比实验（Full / STA / TC-STA）

STA-Blackwell 环境、Wan2.1 源码和 `Wan2.1-T2V-1.3B` 模型已经准备好后，不需要激活 conda，也不需要手动设置任何环境变量。

## 1. 运行完整对比实验

只执行下面两行：

```bash
cd /home/wyq/STA
bash scripts/run_blackwell_comparison.sh
```

脚本会自动完成：

1. 使用 `/home/wyq/miniconda3/envs/STA-Blackwell/bin/python`。
2. 从所有 RTX PRO 6000 中自动选择当前空闲显存最多的一张卡。
3. 自动设置 STA 的 `PYTHONPATH` 和 TorchInductor 缓存目录。
4. 按相同 prompt、seed、模型和参数依次运行 Full、STA、TC-STA；Adaptive 作为扩展方案一并生成，单独分析。
5. 自动计算生成质量和耗时对比。

脚本启动时会先检查 `diffusers`、`accelerate`、`easydict`、`ftfy`、`dashscope`、`flash_attn` 和 Triton 版本；检查失败会在正式生成前直接报告缺少的库。

默认实验参数是：

```text
Prompt: A 3D model of a 1800s victorian house.
Seed: 1234
Resolution: 832*480
Frames: 81
Denoising steps: 50
CFG: 6
```

## 2. 自定义 prompt、seed 或输出目录（可选）

不需要设置环境变量，直接把参数写在命令后面：

```bash
# 参数顺序：prompt seed output_dir
bash scripts/run_blackwell_comparison.sh \
  'A futuristic city at sunset, cinematic camera movement.' \
  2026 \
  /home/wyq/STA/results/futuristic_city
```

## 3. 查看结果

实验结束后，脚本会打印结果目录。默认目录类似：

```text
/home/wyq/STA/results/compare_20261112_153000
```

结果文件如下：

```text
full.mp4                    Full 生成视频
sta.mp4                     STA 生成视频
tc_sta.mp4                  TC-STA 生成视频
adaptive.mp4                Adaptive 生成视频

full.wall_seconds.txt       Full 端到端耗时
sta.wall_seconds.txt        STA 端到端耗时
tc_sta.wall_seconds.txt     TC-STA 端到端耗时
adaptive.wall_seconds.txt   Adaptive 端到端耗时

comparison_metrics.json     生成质量和耗时汇总
experiment_config.txt       本次实验的 GPU、seed 和路径记录
*.attention.json             STA 路径的 attention 统计
*.log                        每种算法的运行日志
```

查看汇总结果：

```bash
cat /home/wyq/STA/results/compare_日期_时间/comparison_metrics.json
```

其中：

```text
rmse_8bit       与 Full 的像素误差，越低越好
psnr_db         与 Full 的 PSNR，越高越好
ssim_to_full    与 Full 的 SSIM，越高越好
temporal_ssim   相邻帧稳定性
wall_seconds    端到端耗时
denoise_seconds 去除模型加载后的去噪耗时
```

## 4. 重要说明

- Full、STA、TC-STA 是基线三组；Adaptive 是扩展方案。四者由同一脚本连续运行，使用相同的 prompt、seed、模型、分辨率和 GPU。
- 首次运行会编译 Triton kernel，可能需要几分钟；后续运行会复用 `/tmp/sta-blackwell-inductor` 缓存。
- 运行期间不要让其他任务占满 GPU 显存。脚本要求自动选中的 GPU 至少有 20 GiB 空闲显存。
- Adaptive 默认启用 `REUSE_CFG_ROUTES=1`；第二个 CFG 分支复用已构造的 `BlockMask`，可减少路由和 mask 构造开销。Full、STA、TC-STA 不读取此开关。
- 只有 Adaptive 扩展路径启用 FlashAttention dense head 和 BF16 route pooling；Full、STA、TC-STA 保持基线 backend。
- 如果中途失败，先查看结果目录内对应的 `.log` 文件，再重新执行同一条命令即可。

## 5. 已验证的性能开关

CFG batch 合并可以按需测试，但当前 RTX PRO 6000 实测没有加速，因此默认关闭：

```bash
CFG_BATCHED=1 bash scripts/run_reproduction.sh adaptive
```

它把每个去噪步的 conditional/unconditional 两次模型调用合并为一次 batch=2 调用；如果要保持与默认路径相同的速度和数值行为，不要设置这个变量。

Adaptive 还可以测试关闭 fixed-anchor gate：

```bash
DISABLE_FIXED_GATE=1 bash scripts/run_reproduction.sh adaptive
```

该选项只用于 Adaptive 质量/路由开销消融，默认仍使用 `fixed_gate_sigma=0.5`。

