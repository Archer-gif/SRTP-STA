# STA Blackwell 优化记录（2026-11-18）

本轮只修改 `/home/wyq/STA`，没有修改 UniVTAC 环境。Full、STA、TC-STA 作为基线冻结；本轮只优化提出的 **Adaptive 多路 TC-STA**。

## Adaptive 专用改动

- Adaptive 才启用 Wan 官方 FlashAttention dense head 路径；Full、STA、TC-STA 保持原 dense backend。
- Adaptive 才跳过每个 denoising step 重复的 `model.to(device)`；基线保留原 Wan device handling。
- Adaptive 路由池化改为 BF16 reduction，再转 FP32 做 route score，减少 Blackwell 上的 pooling kernel 开销。基线和参考路径仍使用 FP32 accumulation。
- `CFG_BATCHED`、`DISABLE_FIXED_GATE` 保留为 Adaptive 消融开关；`REUSE_CFG_ROUTES`
  默认开启。路由缓存现在同时保存 `BlockMask`，避免第二个 CFG 分支重复构造。
- Adaptive 默认在第 35 步后使用较低的多路置信阈值（`0.08/0.02`），前 35
  步保持 `0.35/0.15`，减少后期路由宽度并控制画质变化。

## Adaptive 实测

固定 RTX PRO 6000 Blackwell、832×480、81 帧、50 步、seed=1234、同一 Victorian prompt：

| Adaptive 版本 | 去噪秒数 | runner 秒数 | 端到端秒数 |
|---|---:|---:|---:|
| 原 Adaptive | 113.70 | 188.54 | 193.85 |
| Flash dense + 循环外移 `model.to` | 112.62 | 184.97 | 190.64 |
| 当前 Adaptive + BF16 pooling | **111.72** | **181.61** | **186.79** |

相对原 Adaptive，当前版本去噪减少约 1.98 秒（1.74%），端到端减少约 7.06 秒（3.64%）。相对 Full 的视频指标为 RMSE 30.54、PSNR 18.43 dB、SSIM 0.7244、Temporal SSIM 0.9638；与 FP32 pooling 版本相比，PSNR 变化约 0.03 dB，SSIM 变化约 0.0004。

BF16 pooling 会改变少量 route mask，但完整视频质量变化很小；它只在 Adaptive 入口启用。

## 已验证但未默认启用的 Adaptive 选项

- CFG batch=2：没有速度收益，去噪反而增加约 1.21 秒。
- CFG route reuse：增加 host-side cache 开销。
- 关闭 fixed-anchor gate：去噪略快，但端到端变慢，质量变化很小。
- QKV 三线性层合并：独立 GEMM 微基准有收益，但真实去噪变慢，已撤回。

## 验证

- `python -m unittest -q test_pooled_routing.py test_wan_saswa_integration.py test_wan_hybrid_flex.py`：13 tests passed。
- fast/reference mask equivalence smoke：`max_abs_error=0`、`masks_equal=true`。
- 当前 Adaptive 50-step 视频：`model_calls=100`、`attention_calls=3000`。
