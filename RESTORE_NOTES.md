# 服务器文件本地还原说明

**还原日期**：2026-11-02
**原服务器**：`srtp` = `117.50.190.113:23`（root，A800-80GB 容器）
**还原位置**：`/Users/wsh1qi/Documents/srtp/wan_srtp_restored/`

---

## 1. 服务器状态

2026-11-02 复查：

| 检查 | 结果 |
|---|---|
| `ping 117.50.190.113` | 2 包全丢 |
| `nc -z 117.50.190.113 23` | Operation timed out |
| `nc -z 117.50.190.113 22` | Operation timed out |
| `ssh srtp` | 连接超时 |

容器已经销毁，`/root/wan_srtp` 无法再访问。因此本目录**不是从服务器拉取的**，
而是从本机留存的镜像（`/Users/wsh1qi/Documents/srtp/mirror`，2026-10-24 首次同步 + 之后陆续回传的文件）整理并校验而来。

---

## 2. 已经还原的内容

| 类别 | 内容 | 说明 |
|---|---|---|
| 实验代码 | `correspondence_sta_experiment/code/` 全部 | 含 `correspondence_hybrid_flex.py`、`correspondence_hybrid_flex_fast.py`、`correspondence_bridge.py`、`run_correspondence_wan.py`、`test_fast_path_equivalence.py`、`analyze_benchmark.py` |
| 分析工具 | `adaptive_multiroute_experiment/*.py` | `build_stepped_strategy.py`、`build_robust_strategy.py`、`analyze_variants.py`、`analyze_caps.py`、`analyze_seeds.py`、`analyze_multi_prompt_tcsta.py`、`analyze_all_configs.py`、`profile_fast_path.py`、`make_pareto.py` 等 |
| **策略文件** | `sta_calibration_50/strategies/*.json`（6 个）+ `sta_strategy_sweep.csv` | **最重要的存活产物**：0.02/0.05/0.1/0.15/0.2/0.5 六档阈值的完整 mask 表 |
| 复现脚本 | `adaptive_multiroute_experiment/scripts/*.sh`（12 个）+ `run_clean_default.sh` | 其中 8 个是按会话记录**重写**的，非原文件（见第 5 节） |
| 报告 | `FINAL_REPORT_zh.md` + `REPORT_2026-10-24_continuation_zh.md` + `REPORT_2026-10-25_rootcause_zh.md` + `REPORT_2026-10-25_localpath_zh.md` | 四份完整报告（结论、证据链、负结果、复现命令） |
| 图片 | 11 张 PNG | 四路对比、11 组配置矩阵、误差热图、质量-耗时前沿、双 seed 抽帧对比 |
| 实验指标 | 部分 `*.attention.json` / `multi_prompt_metrics.{json,csv}` | 第一轮（四路对比）与部分消融的原始指标 |

规模：**379 个文件，61.4 MB**。清单见 `MANIFEST.csv`（含 sha256，可用于后续校验）。

---

## 3. 丢失且无法从本地恢复的内容

| 丢失项 | 原位置 | 影响 | 能否重建 |
|---|---|---|---|
| **16 条标定 prompt 的原始 CSV**（约 111 MB） | `/root/wan_srtp/sta_calibration_50/prompt_*.csv` | 无法再生成**新阈值**的策略（现有 6 档不受影响） | 只能重跑标定（需 GPU） |
| **所有生成的 mp4** | 各 `benchmark_*/` 目录 | 无法复查画面、无法重算 RMSE/PSNR/SSIM | 需重跑生成 |
| 第 2–4 轮结果目录 | `benchmark_cap/`、`benchmark_seeds/`、`benchmark_final/`、`benchmark_clean_default/`、`benchmark_control/`、`benchmark_ablation/` | 只剩报告里的数字，没有原始产物 | 用 `scripts/` 里的脚本重跑 |
| `Wan2.1/`（官方代码，22 MB） | `/root/wan_srtp/Wan2.1` | 无法直接推理 | `git clone` 官方仓库 |
| `flash-attention/`（973 MB） | `/root/wan_srtp/flash-attention` | — | 按需重装 |
| `VBench/` + `vbench_env/`（8.1 GB） | 同上 | 感知指标评测不可用 | 重建 conda 环境 |
| 模型权重 | `/model/HuggingFace/Wan-AI/Wan2.1-T2V-1.3B` | 无法推理 | 从 HuggingFace 重新下载 |
| `evaluation*`、`results`、`tmp` 等历史目录 | `/root/wan_srtp/` | 早期实验产物 | 不可恢复 |

> 说明：首次同步（2026-10-24）时按体积排除了 `*.mp4`、`Wan2.1`、`flash-attention`、`VBench`、`vbench_env`、
> `evaluation*`、`results`、`tmp`、`sta_calibration_50/prompt_*`，所以这些从一开始就没有本地副本。

---

## 4. 完整性校验

对本目录做了三项检查：

| 检查 | 数量 | 结果 |
|---|---:|---|
| `python -m py_compile` | 74 个 `.py` | 全部通过 |
| `json.load` | 77 个 `.json` | 76 通过；`hybrid_probe_step12.json` 为 0 字节（服务器上原本就是空的探测输出） |
| `bash -n` | 26 个 `.sh` | 全部通过 |

`MANIFEST.csv` 记录了每个文件的字节数与 sha256，可用于迁移后比对。

---

## 5. 需要你注意的两点

1. **`scripts/` 里 8 个脚本是重写的**，不是服务器原文件（原文件只存在于容器 `/tmp` 与
   `/root/wan_srtp/adaptive_multiroute_experiment/scripts/`，已随容器销毁）。重写依据是本次会话里
   实际执行过的命令，参数与路径一致，但**没有经过原样回归**。它们是：
   `run_variant.sh`、`run_variant2.sh`、`run_custom.sh`、`run_timing.sh`、`run_clean_two.sh`、
   `run_nooffload.sh`、`run_cap_sweep.sh`、`run_allfull.sh`。
   另外 4 个（`run_seed.sh`、`run_seed_anchors.sh`、`run_seed_noanchor.sh`、`run_full_seed.sh`）
   是会话中直接写在本机再上传的，属于原文件。
2. **策略 JSON 是标定结果的唯一载体**。原始 CSV 已丢，所以"再换一个阈值"这件事在重跑标定之前做不了。
   好在报告里推荐的 `mse_0p02`、以及用于对照的 0.05/0.1/0.15/0.2/0.5 都在，够复现所有已发表的数字。

---

## 6. 在新服务器上重建的步骤

```bash
# 0) 环境
conda create -n py312 python=3.12 -y && conda activate py312
pip install torch==2.13.0 torchvision --index-url https://download.pytorch.org/whl/cu132
# 官方仓库与权重
git clone https://github.com/Wan-Video/Wan2.1 /root/wan_srtp/Wan2.1
# 权重放 /model/HuggingFace/Wan-AI/Wan2.1-T2V-1.3B

# 1) 放入本目录内容
rsync -a wan_srtp_restored/ /root/wan_srtp/

# 2) 校验
cd /root/wan_srtp && sha256sum -c <(awk -F, 'NR>1{print $3"  "$1}' MANIFEST.csv)

# 3) 冒烟：快路径等价性（0 失败、max_abs_error=0.0 才算通过）
cd /root/wan_srtp
PYTHONPATH=$PWD:$PWD/correspondence_sta_experiment/code \
python correspondence_sta_experiment/code/test_fast_path_equivalence.py \
  --strategy sta_calibration_50/strategies/sta_strategy_mse_0p02.json \
  --steps 23 40 49 --layers 0 6 23 28 --repeats 5

# 4) 重跑推荐配置（三条 prompt）
bash adaptive_multiroute_experiment/run_clean_default.sh
ANCHORS=speed bash adaptive_multiroute_experiment/run_clean_default.sh

# 5) 重跑对照矩阵与前沿图
bash adaptive_multiroute_experiment/scripts/run_cap_sweep.sh
bash adaptive_multiroute_experiment/scripts/run_timing.sh
python adaptive_multiroute_experiment/analyze_variants.py
python adaptive_multiroute_experiment/make_pareto.py

# 6) 若要新阈值，必须先重跑标定（原始 CSV 已丢）
python run_sta_calibration.py --prompts sta_calibration_prompts.txt \
  --out-dir sta_calibration_50 --steps 50 --keep-full-steps 12 --execute
```

---

## 7. 先看什么

1. `FINAL_REPORT_zh.md` —— 一页结论、证据链、可用配置、负结果清单。
2. `sta_calibration_50/strategies/sta_strategy_mse_0p02.json` —— 推荐配置的 mask 表（标定结果本体）。
3. `adaptive_multiroute_experiment/benchmark_seeds_5678_sheet.png` / `pareto.png` —— 最直观的两张图。
4. `correspondence_sta_experiment/code/correspondence_hybrid_flex_fast.py` —— 与参考实现逐位一致的快路径。
