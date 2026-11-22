# Motion-aligned online expansion: experiment summary

## Scope

- Model: Wan2.1-T2V-1.3B on one NVIDIA A800-SXM4-80GB.
- Frozen baseline: progressive 10/8/7/25 schedule in the repository root.
- New late stage: per-head, per-query selection among nine translated temporal
  tubes and the two original spatial expansions.
- The selected final window remains about eight tiles.  Only the local coarse
  candidate union grows, from the progressive three-way union to at most 28
  tiles.
- The root progressive implementation was not edited.

## Low-cost gates

Real activations were sampled from a full-attention trajectory for a lateral
car-motion prompt.  Three layers were checked at steps 25 and 40.

| Probe | Progressive mean relative MSE | Online motion+spatial | Relative change | Combined oracle | Oracle change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Step 25 | 0.25803 | 0.25616 | -0.72% | 0.23964 | -7.13% |
| Step 40 | 0.21051 | 0.20973 | -0.37% | 0.19792 | -5.98% |

Pure motion tubes were worse than progressive.  Adding them to the progressive
candidate set produced only a sub-1% online improvement.  Even a teacher-error
oracle remained far below the predefined 15% improvement gate.

## One paired generation

Prompt: `A 3D model of a 1800s victorian house.`; seed 1234; 50 steps; 81
frames; 832x480; guidance 6; shift 8.

| Metric | Progressive | Motion+spatial |
| --- | ---: | ---: |
| Final QK / full | 22.6318% | 22.6327% |
| Candidate tile comparisons | 124,578,000 | 275,184,000 |
| Denoising time | 127 s | 124 s |
| Stable late-stage time | 1.93 s/step | 1.96 s/step |
| RMSE to full, 8-bit | 73.599 | 73.420 |
| PSNR to full | 10.793 dB | 10.815 dB |
| SSIM to full | 0.3069 | 0.3100 |
| Adjacent-frame SSIM | 0.8502 | 0.8539 |

The three-second denoising difference includes compilation variation and is
not a speedup: the stable late stage is about 1.5% slower.  Both sparse videos
show essentially the same severe block fragmentation, structural corruption,
and color instability.  The numerical quality change is measurable but not
visually meaningful.

## Decision

Do not continue this motion-aligned branch as the main SRTP method.  Preserve
it as a negative result/ablation.  Continue from the quality-protected
progressive/STA direction: retain more full-attention heads or larger windows
first, then seek modest speed improvements inside the quality-safe region.
