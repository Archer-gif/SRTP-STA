# RTX 4080 训练与测试命令

本文的“训练”指用 Wan2.1-T2V-1.3B 教师输出校准 STA 注意力策略，不会重新训练 Wan 模型权重。当前机器尚无 Wan 权重；先运行无需权重的内核测试，真实校准和视频生成要等模型文件下载完成。

## 1. 初始化 WSL 环境

在 WSL Ubuntu 24.04 终端执行。下面路径按当前工作区和已验证的 GPU 虚拟环境填写；若 WSL 用户目录不同，请改 `PYTHON_BIN` 与 `CPATH`。

```bash
set -euo pipefail
cd /mnt/c/Users/11570/Desktop/SRTP-STA-main
source /home/wsh1qi/.venvs/srtpsta-gpu/bin/activate

export ROOT="$PWD"
export WAN_REPO="$ROOT/Wan2.1"
export CKPT_DIR="$ROOT/models/Wan2.1-T2V-1.3B"
export PYTHON_BIN=/home/wsh1qi/.venvs/srtpsta-gpu/bin/python
export OUT_DIR="$ROOT/results/4080"
export CPATH=/home/wsh1qi/.local/python-dev/usr/include:/home/wsh1qi/.local/python-dev/usr/include/python3.12
export PYTHONPATH="$ROOT:$ROOT/correspondence_sta_experiment/code:$WAN_REPO"
mkdir -p "$OUT_DIR"

nvidia-smi
"$PYTHON_BIN" -c 'import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CUDA unavailable"); assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()'
```

本地基准环境为 PyTorch `2.13.0+cu129`、Triton `3.7.1`。不要为了安装 Wan 依赖而无意中覆盖这套可用的 PyTorch/CUDA 组合；如环境不同，先单独确认 PyTorch、CUDA、Triton 与 GPU 驱动兼容。

### WSL 内存要求

Wan T2V-1.3B 的 T5 BF16 checkpoint 约 11.36 GB，加载时还需要 Python、模型结构和临时张量占用。当前这台机器的 Windows 物理内存约 15.2 GB，而原 `.wslconfig` 只给 WSL `memory=8GB`、`swap=8GB`；上一次校准在 swap 用尽后被 Linux OOM killer 终止，日志停在 `Creating WanT2V pipeline`。在 Windows 用户目录 `%USERPROFILE%\.wslconfig` 中调整为：

```ini
[wsl2]
memory=10GB
swap=24GB
processors=16
```

保存后，在 PowerShell 执行 `wsl --shutdown`，再重新打开 Ubuntu。该命令会关闭所有 WSL 发行版，先保存其他 WSL 工作。10 GB 内存上限加大 swap 是这台 16 GB 主机的折中设置；模型加载可能因换页很慢，运行时关闭占内存较多的 Windows 程序，并确保系统盘有足够空间容纳 swap 文件。

## 2. 先跑无需模型的 GPU 测试

这些检查使用合成 Q/K/V，验证优化内核的掩码、输出和延迟，不生成视频，也不需要 Wan 权重。

```bash
cd "$ROOT"
"$PYTHON_BIN" -m unittest test_head_bucket_optimizer -v

"$PYTHON_BIN" correspondence_sta_experiment/code/test_fast_path_equivalence.py \
  --strategy sta_calibration_50/strategies/sta_strategy_mse_0p02.json \
  --steps 12 --layers 0 --repeats 1

"$PYTHON_BIN" correspondence_sta_experiment/code/benchmark_reference_vs_fast_4080.py \
  --strategy sta_calibration_50/strategies/sta_strategy_mse_0p02.json \
  --warmup 4 --repeats 20 --head-buckets 2 4 6 9 12
```

最后一条会覆盖策略中 0 至 9 个局部头的全部 1,500 个层步频次，并同时报告加权延迟、掩码一致性和最大输出误差。验收标准是 `frequency_weighted_speedup_percent >= 10`、`all_masks_equal: true`、`max_output_abs_error: 0.0`。这个指标是注意力调用微基准，不等于端到端视频生成提速。benchmark 只使用最多 8 种 FlexAttention 形状；不要把 `--head-buckets` 扩成每个头数一档，否则可能触发 PyTorch 重编译上限和未编译的高内存回退。

之前报告的 11.90%–12.22% 只统计含局部头的调用，不能代表全部策略层步。补入 0 局部头后、进一步的 QKV 零拷贝视图优化前，两轮全量值为 8.08% 和 8.65%；因此请以当前代码重新运行上面的基准作为门槛判断，不要把局部子集结果当成总体提速。

## 3. 准备 Wan 源码和权重

Wan 源码目录已存在时不需要再次克隆。当前 WSL 配置的清华 PyPI 镜像不可达，但官方 PyPI 可访问；为这次安装用 `--index-url` 临时覆盖镜像设置。Hugging Face 官网在当前网络不可达，下面用可访问的第三方 HF 镜像下载模型。镜像不是官方来源；如果你的研究/机构要求只从官方站点下载，请改用获准的网络代理或另一台能访问 Hugging Face 的机器，并把完整模型目录放到 `$CKPT_DIR`。

```bash
set -euo pipefail
mkdir -p "$ROOT/models"
if [ ! -f "$WAN_REPO/generate.py" ]; then
  git clone https://github.com/Wan-Video/Wan2.1.git "$WAN_REPO"
fi

"$PYTHON_BIN" -m pip install -U --index-url https://pypi.org/simple huggingface_hub
export HF_ENDPOINT=https://hf-mirror.com
HF_CLI="$(dirname "$PYTHON_BIN")/hf"
"$HF_CLI" download Wan-AI/Wan2.1-T2V-1.3B --local-dir "$CKPT_DIR"
test -s "$CKPT_DIR/config.json"

# Install the Wan runtime dependencies without replacing the tested Torch build.
"$PYTHON_BIN" -m pip install --index-url https://download.pytorch.org/whl/cu129 \
  --no-deps torchvision==0.28.0
"$PYTHON_BIN" -m pip install --index-url https://pypi.org/simple \
  'numpy<2' opencv-python==4.11.0.86 'diffusers>=0.31' \
  'transformers>=4.49,<5' 'tokenizers>=0.20.3' 'accelerate>=1.1.1' \
  tqdm imageio easydict ftfy dashscope imageio-ffmpeg einops

export PYTHONPATH="$ROOT:$ROOT/correspondence_sta_experiment/code:$WAN_REPO"
export WAN_REPO CKPT_DIR
"$PYTHON_BIN" scripts/check_environment.py
"$PYTHON_BIN" -c 'import torch, torchvision, diffusers, transformers, wan; print(torch.__version__); print("Wan imports OK")'
```

`hf: command not found` 是因为前面的安装失败；上面通过 `$PYTHON_BIN` 所在虚拟环境的完整路径调用 `hf`，不依赖 shell 的 `PATH`。Wan 的 `requirements.txt` 还要求其他 Python 包；上面的安装命令补齐 T2V 运行时依赖，并用与当前 `torch 2.13.0+cu129` 对应的 `torchvision 0.28.0+cu129`，不安装可选的 `flash_attn`（Wan 会回退到 PyTorch SDPA）。`set -euo pipefail` 会让任一步下载/安装失败时立即停止，不再继续执行检查。 

## 4. 校准 STA 策略

先用一个 prompt 验证模型、路径和流程；这份单 prompt 策略只用于冒烟检查，不作为最终质量结论。

```bash
"$PYTHON_BIN" run_sta_calibration.py \
  --prompts "$ROOT/sta_calibration_prompts.txt" \
  --out-dir "$OUT_DIR/calibration_smoke" \
  --wan-repo "$WAN_REPO" \
  --checkpoint "$CKPT_DIR" \
  --python "$PYTHON_BIN" \
  --bridge "$ROOT/run_wan13b_saswa.py" \
  --steps 50 --keep-full-steps 12 --max-relative-mse 0.02 \
  --limit 1 --execute
```

确认冒烟运行完成后，用完整校准 prompt 集生成正式策略。该步骤会运行多次 Wan 生成，耗时明显长于下面的单视频测试。

```bash
"$PYTHON_BIN" run_sta_calibration.py \
  --prompts "$ROOT/sta_calibration_prompts.txt" \
  --out-dir "$OUT_DIR/calibration_mse002" \
  --wan-repo "$WAN_REPO" \
  --checkpoint "$CKPT_DIR" \
  --python "$PYTHON_BIN" \
  --bridge "$ROOT/run_wan13b_saswa.py" \
  --steps 50 --keep-full-steps 12 --max-relative-mse 0.02 \
  --execute
```

校准输出策略为 `$OUT_DIR/calibration_mse002/sta_wan13b_strategy.json`。`0.02` 是校准中 attention 输出的相对 MSE 约束，不是视频主观质量保证。若暂时不重做校准，可用仓库现有的 50 步 `sta_strategy_mse_0p02.json` 先测试。

## 5. 生成 Full 对照和快速路径视频

先设定两次运行共用的提示词、seed 和策略。默认使用已有的 MSE 0.02 策略；完成上面的完整校准后，可把 `STRATEGY` 改为新生成的策略路径。

```bash
export STRATEGY="$ROOT/sta_calibration_50/strategies/sta_strategy_mse_0p02.json"
export PROMPT='A red car drives down a wet city street at night as the camera follows alongside.'
export SEED=1234
mkdir -p "$OUT_DIR"
```

生成 Full attention 对照：

```bash
cd "$WAN_REPO"
/usr/bin/time -f '%e' -o "$OUT_DIR/full.wall_seconds.txt" \
  "$PYTHON_BIN" -u generate.py \
  --task t2v-1.3B --size '832*480' --frame_num 81 \
  --sample_steps 50 --sample_guide_scale 6 --sample_shift 8 \
  --base_seed "$SEED" --offload_model True --t5_cpu \
  --ckpt_dir "$CKPT_DIR" --prompt "$PROMPT" \
  --save_file "$OUT_DIR/full.mp4" \
  > "$OUT_DIR/full.log" 2>&1
```

用同一输入运行 STA 快速路径：

```bash
cd "$ROOT"
/usr/bin/time -f '%e' -o "$OUT_DIR/sta.wall_seconds.txt" \
  "$PYTHON_BIN" -u correspondence_sta_experiment/code/run_correspondence_wan.py \
  --wan-repo "$WAN_REPO" --sta-strategy "$STRATEGY" \
  --attention-metrics-out "$OUT_DIR/sta.attention.json" \
  --sample_steps 50 --dynamic-anchor-count 4 \
  --dynamic-temporal-lags 2 --dynamic-radius 1 \
  --fixed-anchor-count 8 --fixed-temporal-lags 3 --fixed-radius 2 \
  --fixed-gate-sigma 0.5 --late-guard-step 35 --late-guard-layer 25 \
  --route-policy adaptive --route-margin-high 0.35 --route-margin-low 0.15 \
  --production-optimized --fast-path \
  --task t2v-1.3B --size '832*480' --frame_num 81 \
  --sample_guide_scale 6 --sample_shift 8 \
  --base_seed "$SEED" --offload_model True --t5_cpu \
  --ckpt_dir "$CKPT_DIR" --prompt "$PROMPT" \
  --save_file "$OUT_DIR/sta.mp4" \
  > "$OUT_DIR/sta.log" 2>&1
```

第一次快速路径运行会编译 FlexAttention/Triton kernel，建议把首次耗时单独记录。随后 Full 和快速路径各跑同样的固定 seed，比较正式计时；不要同时启动两个生成任务，以免争用 12 GB 显存。

## 6. 对比质量和耗时

完成 Full 与快速路径视频后：

```bash
cd "$ROOT"
"$PYTHON_BIN" scripts/compare_outputs.py \
  --result-dir "$OUT_DIR" \
  --out "$OUT_DIR/comparison_metrics.json"
cat "$OUT_DIR/comparison_metrics.json"
cat "$OUT_DIR/full.wall_seconds.txt"
cat "$OUT_DIR/sta.wall_seconds.txt"
```

`comparison_metrics.json` 中的 RMSE、PSNR、SSIM 是相对同 seed Full 视频的像素质量指标；同时人工检查快速运动、遮挡、细节和时序稳定性。视频质量与注意力内核输出等价是两项不同检查，应分别记录。每次比较都固定模型版本、提示词、seed、分辨率、帧数和采样步数。
