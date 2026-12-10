# Transformer 中间层计算的可替代性边界研究：基于跨层 Activation Replacement Probe 的可靠性分析

## 摘要

Transformer 中间层计算是否可以被安全替代，是理解模型内部冗余、动态计算和推理压缩的重要问题。已有工作多从真实加速系统角度出发，例如 early exit、layer pruning、speculative decoding 或 layer skipping，而本文关注一个更基础的问题：在显式输出风险预算下，哪些中间层 hidden state 可以被预测性替代，替代风险如何随层位置、跳跃距离和 token 属性变化？

本文将跨层 hidden-state prediction 形式化为一种受控的 activation replacement probe。给定 source layer 的 hidden state，轻量 predictor 预测 target layer hidden state，并将预测结果接回原 GPT-2 后续层，观察 next-token cross entropy、perplexity 和输出稳定性变化。本文不主张该机制已经构成可直接部署的 token-level 加速系统，而是将其作为测量 Transformer 中间层可替代性边界的分析工具。

实验基于 GPT-2 small 和 WikiText-103 展开。首先，linear layer-pair sweep 表明可替代性强烈依赖 layer position 和 skip distance：distance=1 的替换整体较安全，distance=2 明显变难，而 distance=3/4 出现显著退化。其次，在 validation-calibrated CE budget 下，learned risk gate 稳定优于 random selection，但仍显著低于 calibrated oracle frontier，说明可替代 token 大量存在，而当前轻量风险模型只能恢复其中一部分。进一步的 risk decile、token bucket 和 failure predictor ablation 分析表明，replacement failure 不能仅由 hidden-state deviation 解释；输出不确定性、token 类型和 token 频率提供了更强解释力。本文最终提出一种以可靠性边界为中心的分析框架，为理解 Transformer 中间层计算冗余和未来动态计算机制提供实验依据。

## 1. 引言

Transformer 语言模型的推理成本主要来自逐层堆叠的 self-attention 和 feed-forward computation。随着模型层数和参数规模增长，一个自然的问题是：所有中间层计算是否都同等必要？如果部分中间层状态可以被预测、近似或替代，那么这种可替代性在什么条件下成立，又会在哪些 token 上失败？

已有研究已经从多个方向尝试减少 Transformer 推理开销。例如，early exit 方法允许简单 token 或简单样本提前退出；layer pruning 直接删除部分层；self-speculative decoding 和 draft-model 方法通过预测候选 token 加速解码；部分 layer skipping 方法尝试在推理时跳过特定层段。[TODO: cite LayerSkip, SkipDecode, LLM-Streamline, EAGLE]

这些工作大多关心一个工程问题：

> 如何让模型推理更快？

本文关注的问题略有不同：

> 在显式输出风险预算下，Transformer 中间层 hidden state 有多少可以被安全替代？

这个问题不直接等价于部署型加速。尤其在 token-level replacement 场景下，真实 mixed execution 会涉及动态 token mask、GPU kernel efficiency、KV cache 和 batching 等复杂工程问题。因此，本文不将当前方法表述为一个完整推理加速系统，而是将跨层 hidden-state prediction 作为一种受控干预 probe，用于测量和分析中间层计算的可替代性边界。

本文的核心贡献包括：

1. 将 cross-layer hidden-state replacement 形式化为显式风险预算下的 reliability frontier estimation 问题。
2. 通过 linear layer-pair sweep 系统分析可替代性如何随 layer position 和 skip distance 变化。
3. 引入 validation-calibrated frontier，对 learned gate、random selection 和 calibrated oracle 进行公平比较。
4. 通过 risk decile、token bucket 和 failure predictor ablation 分析 replacement failure 的机制。
5. 证明 hidden-state deviation 本身不足以解释最终输出风险，输出不确定性和 token-level properties 更具解释力。

## 2. 相关工作

### 2.1 Early Exit 与动态深度计算

Early exit 方法通过在中间层添加预测头，使部分样本或 token 在较浅层提前输出，从而减少后续计算。[TODO: cite] 这类方法与本文都关注不同层之间的输出稳定性，但目标不同。Early exit 直接使用中间层输出，而本文研究的是用 source-layer hidden state 预测 target-layer hidden state，并观察替代后对最终输出的影响。

### 2.2 Layer Pruning 与 Layer Skipping

Layer pruning 和 layer skipping 试图删除或跳过部分 Transformer 层，从而降低推理成本。[TODO: cite LLM-Streamline, LayerSkip] 这类方法通常需要重新训练或蒸馏模型，并以实际加速为目标。本文的 activation replacement probe 不直接声明加速效果，而是将 layer replacement 作为测量工具，分析哪些层段更容易被替代。

### 2.3 Speculative Decoding 与 Feature Prediction

Speculative decoding 通过 draft model 生成候选 token，再由 target model 验证。[TODO: cite] EAGLE 等工作进一步利用 feature-level prediction 生成草稿。[TODO: cite EAGLE] 本文同样使用 hidden-state prediction，但不生成 draft token，也不进行 accept/reject decoding；本文关注的是 hidden-state replacement 对原模型 next-token distribution 的影响。

### 2.4 Logit Lens 与中间层表征分析

Logit Lens 和 Tuned Lens 分析模型中间层如何逐步形成最终 token prediction。[TODO: cite] 本文与这类分析工作类似，都关注中间层表征与最终输出之间的关系。但本文采用显式干预：将预测 hidden state 接回模型后续层，以观察输出风险，而不只是读取中间层表示。

## 3. 问题定义

设一个 Transformer language model 包含层序列：

```text
h_0, h_1, ..., h_L
```

其中 `h_i` 表示第 `i` 层后的 hidden state。给定 source layer `s` 和 target layer `t`，其中 `t > s`，本文训练一个轻量 predictor：

```text
\hat{h}_t = P_{s->t}(h_s)
```

然后将 `\hat{h}_t` 替代原模型真实计算得到的 `h_t`，并从第 `t` 层之后继续运行原模型：

```text
logits_skip = M_{t:L}(\hat{h}_t)
```

与完整路径：

```text
logits_full = M_{0:L}(input)
```

相比，replacement 的风险定义为逐 token cross entropy 增量：

```text
CE_delta = CE_skip - CE_full
```

其中：

```text
CE_full = -log p_full(x_{i+1} | x_{\le i})
CE_skip = -log p_skip(x_{i+1} | x_{\le i})
```

若 `CE_delta > 0`，说明替代后模型对真实 next token 的概率下降；若 `CE_delta < 0`，则替代路径在该 token 上反而给出了更低 CE。

本文主要关注在 CE budget `epsilon` 下，最大可接受替代比例：

```text
mean(CE_delta * accept_mask) <= epsilon
```

其中 `accept_mask` 表示哪些 token 被视为可以替代。

## 4. 方法

### 4.1 Cross-layer Activation Replacement Probe

本文使用三类 predictor：

1. `linear predictor`：线性残差映射，用于低成本 layer-pair sweep。
2. `FFN predictor`：token-wise feed-forward residual predictor。
3. `tiny transformer predictor`：轻量 causal transformer predictor，用于捕捉局部上下文依赖。

训练目标是 hidden-state reconstruction，主要优化预测 hidden state 与真实 target hidden state 之间的差异。训练完成后，不直接以 hidden MSE 作为最终结论，而是将预测 hidden state 接回 GPT-2 后续层，计算真实输出层面的 CE / PPL / top1 change。

### 4.2 Fixed-skip Evaluation

Fixed-skip evaluation 表示所有 token 都采用 replacement path。它回答：

> 如果某个层段被整体替代，输出质量会下降多少？

对应指标包括：

```text
fixed_skip_ce_delta
fixed_skip_ppl_delta
fixed_skip_top1_change_rate
```

该实验用于衡量某个 layer pair 的整体可替代性。

### 4.3 Validation-calibrated Risk Gate

对于 token-level reliability frontier，本文训练 risk gate 预测每个 token 的替代风险。CE-risk gate 的训练目标为：

```text
target_risk = max(0, CE_skip - CE_full)
```

在评估时，本文不在 test set 上调阈值，而是在 calibration split 上选择 threshold `tau`：

```text
accept token if pred_risk <= tau
```

选择规则为：

```text
在 calibration split 上满足 CE_delta <= epsilon 的前提下，使 skip_rate 最大
```

然后将该 `tau` 固定到 test split，报告 test skip rate、CE delta、PPL delta 和 top1 change。

### 4.4 Random / Learned / Oracle Frontier

为了判断 learned gate 是否真正有效，本文比较三条 frontier：

```text
random:
  使用随机分数排序 token。

learned:
  使用 learned risk gate 的 pred_risk 排序 token。

oracle_calibrated:
  使用 calibration split 上真实 CE_delta 排序 token，并将阈值固定到 test split。
```

需要强调的是，本文使用的是 calibrated oracle，而不是直接在 test set 上选择最优 token。这样 oracle 与 learned gate 使用相同的 validation-calibrated evaluation protocol。

### 4.5 Failure Mechanism Analysis

为了理解 replacement failure 的来源，本文进一步分析以下 token-level features：

```text
hidden features:
  hidden norm, predicted hidden norm, diff norm, relative diff, cosine

output uncertainty:
  full CE, entropy, top1 margin

token properties:
  position, token frequency, token type

layer information:
  source layer, target layer, skip distance
```

本文使用 bucket analysis 和 lightweight failure predictor ablation 来分析哪些特征最能解释 `CE_delta > 0` 或 `CE_delta > 0.05`。

## 5. 实验设置

### 5.1 模型与数据

实验使用 GPT-2 small 作为 base model，数据集为 WikiText-103。训练、校准和测试使用预先划分的 train / validation / test 文本文件。

每个 token-level evaluation 使用：

```text
max_eval_batches = 50
num_eval_tokens = 25,400 per setting
```

在 full pooled analysis 中：

```text
12 settings × 25,400 tokens = 304,800 tokens
```

### 5.2 Layer Pairs

主要层段包括：

```text
h2->h4
h4->h6
h6->h8
h8->h10
```

此外，layer-pair sweep 额外包含：

```text
distance=1:
  h1->h2, h3->h4, h5->h6, h7->h8, h9->h10

distance=3/4:
  h2->h5, h4->h8, h6->h10
```

### 5.3 指标

主要指标包括：

```text
CE delta:
  replacement 后 next-token CE 的平均增量。

PPL delta:
  replacement 后 perplexity 的增量。

top1 change rate:
  full logits 与 skip logits 的 top1 token 是否发生变化。

skip rate:
  在风险预算下被接受替代的 token 比例。

AUC:
  failure predictor 区分 risky token 与 safe token 的排序能力。
```

对于 frontier 主结果，本文使用 test-token bootstrap resampling 估计 95% confidence interval。

## 6. 实验结果

### 6.1 Layer-pair Sweep：可替代性随层段和距离系统变化

Linear layer-pair sweep 表明，可替代性不是随机分布的，而是强烈依赖 skip distance 和 layer position。

Distance=1 的替换整体较安全：

```text
h1->h2   CE_delta 0.001
h3->h4   CE_delta 0.040
h5->h6   CE_delta 0.038
h7->h8   CE_delta 0.036
h9->h10  CE_delta 0.067
```

Distance=2 明显变难，但中间层更稳：

```text
h2->h4   CE_delta 0.161
h4->h6   CE_delta 0.120
h6->h8   CE_delta 0.112
h8->h10  CE_delta 0.160
```

Distance=3/4 出现显著恶化：

```text
h2->h5   CE_delta 0.604
h4->h8   CE_delta 0.452
h6->h10  CE_delta 0.522
```

这说明固定选择 `h2->h4, h4->h6, h6->h8, h8->h10` 并非完全任意；其中 `h4->h6` 和 `h6->h8` 是 distance=2 中较稳的代表层段。

### 6.2 Learned Gate 优于 Random，但距离 Oracle 仍远

在 `epsilon=0.05` 下，`h6->h8` 的 frontier 结果如下：

```text
linear:
  random 37.6%
  learned 56.4%
  oracle 96.7%

ffn:
  random 40.6%
  learned 59.4%
  oracle 96.7%

tiny_transformer:
  random 47.1%
  learned 64.5%
  oracle 97.7%
```

这表明 learned gate 并不是随机选择 token，而是恢复了相当一部分可替代 token。然而，与 calibrated oracle 相比仍有较大差距，说明当前轻量风险模型尚未充分捕捉所有可替代性结构。

### 6.3 Risk Decile 表明 Gate 具有排序意义

将 test tokens 按 learned `pred_risk` 分成 10 个 decile 后，大多数设置中真实 `mean CE_delta` 随 decile 增大而上升。平均 Spearman 相关约为：

```text
decile vs CE_delta: 0.901
```

这说明 gate 的风险分数具有较好的 ranking / discrimination ability。需要注意的是，这不等价于严格数值校准；也就是说，`pred_risk = 0.05` 不必然意味着真实平均 `CE_delta` 正好等于 0.05。

### 6.4 Token Type 与 Frequency 揭示失败结构

Token type 风险差异明显：

```text
alphabetic   mean CE_delta +0.182
other        mean CE_delta +0.162
numeric      mean CE_delta +0.047
punctuation  mean CE_delta -0.120
whitespace   mean CE_delta -0.274
```

低频 token 更容易受 replacement 伤害：

```text
rare      mean CE_delta +0.294
medium    mean CE_delta +0.249
frequent  mean CE_delta +0.087
```

这说明 replacement risk 与 token 的 lexical/content 属性有关。字母类和低频 token 更可能承载具体语义信息，因此对 hidden-state replacement 更敏感；标点和空白 token 则相对安全。

### 6.5 Hidden Error 单独不足以解释 Failure

Failure predictor ablation 使用 validation tokens 训练轻量 logistic classifier，并在 test tokens 上评估 AUC。对于 pooled setting 和目标 `CE_delta > 0`，结果为：

```text
hidden_only             AUC 0.535
gate_score_only         AUC 0.536
uncertainty_only        AUC 0.651
token_props_only        AUC 0.591
uncertainty_plus_token  AUC 0.710
all_no_gate             AUC 0.711
all_with_gate           AUC 0.711
```

这表明 hidden-state deviation 单独解释力很弱，接近随机；输出不确定性和 token properties 提供了显著更强的解释力。进一步地，`all_with_gate` 相比 `all_no_gate` 提升很小，说明当前 gate score 中的信息大部分已被 uncertainty 和 token-level properties 解释。

## 7. 讨论

### 7.1 为什么中间层更适合替代？

Layer-pair sweep 显示，distance=2 中 `h4->h6` 和 `h6->h8` 比早层和晚层更稳。一个可能解释是：早层仍在建立局部 lexical/syntactic 表征，晚层更接近输出决策边界，而中间层具有一定表征冗余，允许轻量 predictor 近似部分状态变换。

### 7.2 为什么 Oracle Frontier 很高？

Calibrated oracle 在许多设置下可以接受超过 90% token，说明从输出风险角度看，大量 token 的 replacement 并不会显著伤害 CE。这并不意味着这些 token 可以被真实系统免费跳过，而是说明可替代性在 counterfactual metric space 中真实存在。

### 7.3 为什么 Learned Gate 仍低于 Oracle？

Learned gate 使用有限特征和轻量模型预测风险，无法完全恢复真实 `CE_delta` 排序。Failure predictor ablation 进一步表明，失败风险不仅由 hidden difference 决定，还和 token-level output sensitivity、token type 和 frequency 有关。因此 learned-oracle gap 反映了当前 cheap risk predictor 对复杂输出风险结构的建模不足。

### 7.4 CE 是否足够？

CE 是本文的主风险预算，因为它是 token-level、连续、稳定且直接对应 language modeling objective 的指标。但 CE 并不完全等价于真实生成质量。本文因此同时报告 PPL delta、top1 change rate，并分析 output stability。未来工作可以进一步引入 KL divergence、top-k overlap、下游任务 accuracy 和真实 generation evaluation。

## 8. 局限性

本文存在以下局限：

1. 当前 token-level gate evaluation 是 metric-level counterfactual selection，不是真实 token-sparse mixed execution engine。
2. CE/PPL 是 teacher-forcing 指标，不完全代表自由生成质量。
3. 实验主要基于 GPT-2 small 和 WikiText-103，模型和数据规模有限。
4. Predictor 和 risk gate 的计算开销尚未纳入真实系统级 speedup 分析。
5. Calibrated oracle 仍然依赖真实 CE_delta，因此只是分析上限，不是可部署策略。
6. 当前 risk gate 与 oracle 仍有明显 gap，说明风险建模仍不充分。

## 9. 结论

本文将 cross-layer hidden-state prediction 作为 activation replacement probe，用于研究 Transformer 中间层计算在显式输出风险预算下的可替代性边界。实验表明，可替代性受到 layer position、skip distance 和 token-level properties 的系统影响。Validation-calibrated learned gates 能显著优于 random selection，但仍低于 calibrated oracle frontier。进一步分析显示，replacement failure 不能由 hidden-state error 单独解释；输出不确定性、token 类型和 token 频率提供了更强的机制解释。

总体而言，本文不声称提出了完整的推理加速系统，而是提供了一套可靠性边界测量框架，帮助回答：

> 在什么层段、哪些 token、何种风险预算下，Transformer 中间层 hidden state 可以被安全替代？

这一视角可以为未来动态计算、层跳跃、KV cache 压缩和 token-level routing 方法提供实验基础。

## 附录：当前主要实验产物

### Paper-ready Tables

```text
outputs/paper_tables/table1_layer_pair_sweep.csv
outputs/paper_tables/table2_frontier_epsilon005.csv
outputs/paper_tables/table3_risk_decile_monotonicity.csv
outputs/paper_tables/table4_token_type_risk.csv
outputs/paper_tables/table5_token_frequency_risk.csv
outputs/paper_tables/table6_token_quantile_contrast.csv
outputs/paper_tables/table7_failure_predictor_ablation.csv
```

### Paper-ready Figures

```text
outputs/paper_figures/fig1_layer_pair_sweep_heatmap.png
outputs/paper_figures/fig2_frontier_with_bootstrap_ci.png
outputs/paper_figures/fig2b_h6_to_h8_frontier_with_ci.png
outputs/paper_figures/fig3_risk_decile_calibration.png
outputs/paper_figures/fig4_token_bucket_mechanism.png
outputs/paper_figures/fig4b_token_frequency_risk.png
outputs/paper_figures/fig4c_feature_correlation_heatmap.png
outputs/paper_figures/fig5_failure_predictor_ablation.png
outputs/paper_figures/fig5b_failure_auc_heatmap.png
```
