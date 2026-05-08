# 论文答辩预测问答 / Thesis Defense Predicted Q&A

> 基于模型架构 `Transformer_V2_regressive` 的学术性问题整理
> Based on the `Transformer_V2_regressive` model architecture

---

## 模型架构速览 / Model Architecture Overview

| 项目 / Item | 细节 / Detail |
|---|---|
| 核心架构 | PyTorch `nn.Transformer` (encoder-decoder) |
| 推理模式 | Auto-regressive (free-running) |
| 训练模式 | 支持 teacher forcing + scheduled switching |
| 位置编码 | Time2Vec (learnable periodic + linear) |
| 输入结构 | `x_traj` (future unknown) + `x_additional` (future known covariates) |
| 预测任务 | 二分类 (在家/不在家 presence prediction) |
| 损失函数 | BCEWithLogitsLoss (可选 combined loss) |
| Mask 策略 | Custom step-based causal mask |
| 窗口大小 | 16 天历史 → 预测 1 天 |
| Transformer 参数 | hidden_dim=64, heads=4, layers=4, ff_dim=512 |

---

## 第一部分：Encoder-Decoder 架构 / Part 1: Encoder-Decoder Architecture

---

### Q1: 为什么选择 Encoder-Decoder Transformer 而不是 Decoder-Only 架构？
### Q1: Why did you choose an Encoder-Decoder Transformer instead of a Decoder-Only architecture?

**中文回答：**

选择 Encoder-Decoder 架构主要基于以下原因：

1. **任务性质匹配**：我们的任务本质上是 sequence-to-sequence（序列到序列）预测——给定 16 天的历史序列作为上下文（encoder input），预测未来 1 天的在家状态（decoder output）。这天然适配 encoder-decoder 范式。

2. **双向注意力优势**：Encoder 对历史序列执行**双向 self-attention**（没有 causal mask 限制），可以充分捕捉历史上下文中任意两个时间点之间的依赖关系。例如，周一和周五的出行模式可以互相参照。而 decoder-only 架构中，历史序列只能做单向 attention，丧失了这种双向建模能力。

3. **Cross-attention 机制**：Decoder 通过 cross-attention 有选择性地关注 encoder 中最相关的历史信息，实现了条件生成。这种"选择性关注历史"的能力是 decoder-only 通过简单拼接历史和目标序列所难以达到的。

4. **信息分离**：Encoder 和 decoder 天然分离了"理解历史"和"生成预测"两个阶段，使模型的职责更清晰。

**English Answer:**

The Encoder-Decoder architecture was chosen for the following reasons:

1. **Task alignment**: Our task is inherently sequence-to-sequence — given a 16-day historical sequence as context (encoder input), we predict the next day's presence status (decoder output). This naturally fits the encoder-decoder paradigm.

2. **Bidirectional attention advantage**: The encoder performs **bidirectional self-attention** over the historical sequence (without causal masking), fully capturing dependencies between any two time points. For example, Monday and Friday patterns can mutually inform each other. A decoder-only architecture would restrict historical context to unidirectional attention, losing this capability.

3. **Cross-attention mechanism**: The decoder selectively attends to the most relevant historical information via cross-attention, enabling conditional generation. This selective historical focus is difficult to achieve when simply concatenating history and target in a decoder-only setup.

4. **Information separation**: The encoder and decoder naturally separate the stages of "understanding history" and "generating predictions", resulting in clearer functional roles.

---

### Q2: Encoder 和 Decoder 各自的输入是什么？信息是如何流动的？
### Q2: What are the inputs to the Encoder and Decoder respectively? How does information flow?

**中文回答：**

信息流如下：

1. **原始输入处理**：
   - `x_traj`（future unknown 特征）和 `x_additional`（future known 协变量）首先通过 Time2Vec 编码，融合为统一表示
   - 编码后的序列被 flatten 为 `[batch, day × timeslot, feature]` 格式

2. **Encoder 输入（past/src）**：
   - 历史窗口的编码序列，不包含最后一个 `prediction_step` 长度的部分
   - 具体来说：`past = x[..., :-prediction_step, :]`
   - 这包含了 15 天（约 390 个 timeslot）的完整历史信息

3. **Decoder 输入（last_step_output/tgt）**：
   - 初始值为输入序列的最后一个 `prediction_step`（即第 16 天的数据）
   - 在 auto-regressive 模式下，每一步迭代后，decoder 输入更新为上一步 transformer 的输出
   - 即：`last_step_output = step_output`

4. **Transformer 内部**：
   - Encoder self-attention: `past` 内部的双向注意力
   - Decoder self-attention: `last_step_output` 内部的注意力
   - Cross-attention: decoder 对 encoder 输出的注意力
   - 输出 `step_output` 维度为 `[batch, prediction_step, hidden_dim*2]`

5. **分类头**：
   - Transformer 输出 → 线性层 `fc` → logits（维度为1）
   - 通过 sigmoid 得到概率 → 阈值 0.5 二分类

**English Answer:**

The information flow is as follows:

1. **Raw input processing**:
   - `x_traj` (future unknown features) and `x_additional` (future known covariates) are first encoded via Time2Vec and fused into a unified representation
   - The encoded sequence is flattened to `[batch, day × timeslot, feature]` format

2. **Encoder input (past/src)**:
   - The encoded historical window, excluding the last `prediction_step` portion
   - Specifically: `past = x[..., :-prediction_step, :]`
   - This contains roughly 15 days (~390 timeslots) of complete historical information

3. **Decoder input (last_step_output/tgt)**:
   - Initially set to the last `prediction_step` of the input sequence (i.e., the 16th day's data)
   - In auto-regressive mode, after each iteration, the decoder input is updated to the previous step's transformer output
   - i.e., `last_step_output = step_output`

4. **Inside the Transformer**:
   - Encoder self-attention: bidirectional attention within `past`
   - Decoder self-attention: attention within `last_step_output`
   - Cross-attention: decoder attends to encoder outputs
   - Output `step_output` has shape `[batch, prediction_step, hidden_dim*2]`

5. **Classification head**:
   - Transformer output → linear layer `fc` → logits (dim=1)
   - Sigmoid to get probability → binary classification at threshold 0.5

---

### Q3: 你的 Encoder 使用了什么 attention mask？为什么？
### Q3: What attention mask does your Encoder use? Why?

**中文回答：**

Encoder 使用的是**自定义 step-based causal mask**（`use_mask="custom step"`），而非标准的逐 token causal mask 或完全双向 attention。

具体设计：
- Mask 以 `prediction_step` 为粒度进行分块
- 同一 step（即同一天）内的所有 timeslot 可以**互相 attend**
- 较晚 step 的 timeslot 可以看到所有之前 step 的信息
- 但不能看到未来 step 的信息

这样设计的原因：
1. **比逐 timeslot causal mask 更宽松**：同一天内的上午和下午可以互相参考（因为同一天的数据在输入时已知）
2. **比完全双向更保守**：保持了日与日之间的时间因果性
3. **平衡信息利用与因果性**：允许模型在已知信息范围内做最大程度的交互

**English Answer:**

The encoder uses a **custom step-based causal mask** (`use_mask="custom step"`), rather than standard token-level causal masking or fully bidirectional attention.

Specific design:
- The mask is blocked at the granularity of `prediction_step`
- All timeslots within the same step (i.e., same day) can **mutually attend** to each other
- Later steps can attend to all previous steps
- But cannot see future steps

Rationale:
1. **More permissive than token-level causal mask**: Morning and afternoon within the same day can reference each other (since same-day data is already available as input)
2. **More conservative than fully bidirectional**: Maintains temporal causality between days
3. **Balances information utilization with causality**: Allows maximum interaction within the scope of available information

---

### Q4: 你的 Encoder-Decoder 与经典 NMT Transformer 有什么区别？
### Q4: How does your Encoder-Decoder differ from the classic NMT Transformer?

**中文回答：**

主要区别在于：

| 方面 | 经典 NMT Transformer | 本模型 |
|------|---------------------|--------|
| 输入类型 | 离散 token embedding | 连续值特征向量（经 Time2Vec 编码） |
| Decoder 输入 | 目标语言的 token embedding | 时间序列的连续隐藏表示 |
| 输出层 | Softmax over vocabulary | Sigmoid 二分类（每个 timeslot） |
| 位置编码 | 固定 sinusoidal PE | 可学习的 Time2Vec |
| Auto-regressive 反馈 | 离散 token 的 embedding | 连续的 transformer hidden state |
| 任务性质 | 生成可变长度文本 | 固定长度的时间序列分类 |

本模型更接近于时间序列预测领域的 Transformer 变体（如 Informer、Temporal Fusion Transformer），而非 NLP 领域的序列生成模型。核心区别在于我们操作的是**连续空间**而非离散空间。

**English Answer:**

Key differences:

| Aspect | Classic NMT Transformer | This Model |
|--------|------------------------|------------|
| Input type | Discrete token embeddings | Continuous feature vectors (Time2Vec encoded) |
| Decoder input | Target language token embeddings | Continuous hidden representations of time series |
| Output layer | Softmax over vocabulary | Sigmoid binary classification (per timeslot) |
| Positional encoding | Fixed sinusoidal PE | Learnable Time2Vec |
| AR feedback | Embedding of discrete tokens | Continuous transformer hidden states |
| Task nature | Variable-length text generation | Fixed-length time series classification |

This model is more akin to time series Transformer variants (e.g., Informer, Temporal Fusion Transformer) than NLP sequence generation models. The core difference is that we operate in **continuous space** rather than discrete space.

---

### Q5: 与 Informer / Autoformer / PatchTST 等时间序列 Transformer 有什么区别？
### Q5: How does your model differ from Informer / Autoformer / PatchTST?

**中文回答：**

| 模型 | 架构类型 | Attention 机制 | 预测方式 |
|------|---------|---------------|---------|
| **Informer** | Encoder-only (+ generative decoder) | ProbSparse attention（降低复杂度） | Direct multi-step |
| **Autoformer** | Encoder-Decoder | Auto-correlation（频域分解） | Decomposition-based |
| **PatchTST** | Encoder-only | 标准 self-attention + patching | Direct multi-step |
| **本模型** | 完整 Encoder-Decoder | 标准 multi-head attention + custom mask | Auto-regressive decoding |

本模型的核心差异：
1. **保留了完整的 autoregressive 解码**：其他模型多采用 direct/one-shot 预测，我们保留了逐步生成的能力
2. **使用标准 Transformer 架构**：没有对 attention 机制做特殊改造（如 ProbSparse），保持了通用性和可解释性
3. **分类任务而非回归**：上述模型主要做连续值预测，我们的最终输出是二分类

**English Answer:**

| Model | Architecture | Attention Mechanism | Prediction Approach |
|-------|-------------|--------------------|--------------------|
| **Informer** | Encoder-only (+ generative decoder) | ProbSparse attention (reduced complexity) | Direct multi-step |
| **Autoformer** | Encoder-Decoder | Auto-correlation (frequency decomposition) | Decomposition-based |
| **PatchTST** | Encoder-only | Standard self-attention + patching | Direct multi-step |
| **Ours** | Full Encoder-Decoder | Standard multi-head attention + custom mask | Auto-regressive decoding |

Key differences of our model:
1. **Retains full autoregressive decoding**: Other models mostly adopt direct/one-shot prediction; we preserve step-by-step generation capability
2. **Uses standard Transformer architecture**: No special modifications to the attention mechanism (e.g., ProbSparse), maintaining generality and interpretability
3. **Classification task rather than regression**: The above models mainly perform continuous value forecasting; our final output is binary classification

---

## 第二部分：Autoregressive 机制 / Part 2: Autoregressive Mechanism

---

### Q6: 你的 Auto-regressive 推理具体是怎么工作的？
### Q6: How does your Auto-regressive inference work in detail?

**中文回答：**

Auto-regressive 推理过程如下（以 `prediction_total_length=1` 天，`prediction_step_length=(0, 26)` 即 26 个 timeslot 为例）：

**初始化阶段：**
- `past`（encoder 输入）= 历史序列中除最后 26 个 timeslot 以外的部分
- `last_step_output`（decoder 输入）= 历史序列的最后 26 个 timeslot

**迭代阶段：**
每一步循环中：
1. 将 `past` 作为 encoder input，`last_step_output` 作为 decoder input，送入 `nn.Transformer`
2. 获得 `step_output`，维度为 `[batch, 26, hidden_dim*2]`
3. 更新：
   - `past = concat(past, last_step_output)` → encoder 上下文逐步扩展
   - `last_step_output = step_output` → 上一步的输出成为下一步的 decoder 输入

**当前配置下**（horizon=1 天，step=26 timeslots）：
- `prediction_horizon = 1 × 26 = 26`
- `prediction_step = 0 × 26 + 26 = 26`
- 循环次数 = ceil(26/26) = **1 次**

因此在当前配置下，autoregressive 循环只执行一步。

**最终输出：**
- `step_output` → 线性分类头 → logits → sigmoid → 二分类

**English Answer:**

The auto-regressive inference process works as follows (using `prediction_total_length=1` day, `prediction_step_length=(0, 26)` i.e., 26 timeslots):

**Initialization:**
- `past` (encoder input) = historical sequence excluding the last 26 timeslots
- `last_step_output` (decoder input) = last 26 timeslots of the historical sequence

**Iteration:**
In each loop iteration:
1. Feed `past` as encoder input and `last_step_output` as decoder input to `nn.Transformer`
2. Obtain `step_output` with shape `[batch, 26, hidden_dim*2]`
3. Update:
   - `past = concat(past, last_step_output)` → encoder context expands progressively
   - `last_step_output = step_output` → previous output becomes next decoder input

**Under current configuration** (horizon=1 day, step=26 timeslots):
- `prediction_horizon = 1 × 26 = 26`
- `prediction_step = 0 × 26 + 26 = 26`
- Loop iterations = ceil(26/26) = **1 time**

Therefore, under the current configuration, the autoregressive loop executes only once.

**Final output:**
- `step_output` → linear classification head → logits → sigmoid → binary classification

---

### Q7: Auto-regressive 反馈的是什么？为什么不是分类结果？
### Q7: What is fed back in the auto-regressive loop? Why not the classification result?

**中文回答：**

Auto-regressive 反馈的是 **transformer 的隐藏层输出**（维度为 `hidden_dim * 2 = 128`），而不是最终的二分类结果（0 或 1）。

原因如下：

1. **信息保留**：如果反馈二分类结果，信息量会从 128 维急剧降到 1 维，大量有价值的时空编码信息将丢失。Transformer 的隐藏输出不仅包含分类所需的信息，还编码了模型对时空模式的丰富理解。

2. **连续空间的优势**：我们的任务本质上是时间序列预测，每个 timeslot 的特征是连续值。在连续空间中做 autoregressive 反馈（而非离散空间），可以传递更细粒度的信息，这在时间序列领域是更常见的做法。

3. **梯度传播**：反馈连续的隐藏表示使得梯度可以直接通过 autoregressive 链传播，有利于端到端训练。如果反馈离散的分类结果，梯度传播会被截断。

4. **与分类头的解耦**：分类头（`fc` 层）只负责最终的二分类决策，不应参与中间的时间序列延续过程。Transformer 的核心任务是"延续时间序列"，最终分类是一个额外步骤。

**English Answer:**

The auto-regressive loop feeds back the **transformer's hidden state output** (dimension `hidden_dim * 2 = 128`), not the final binary classification result (0 or 1).

Reasons:

1. **Information preservation**: Feeding back binary results would collapse information from 128 dimensions to 1 dimension, losing valuable spatiotemporal encoding. The transformer's hidden output encodes not just classification-relevant information but also rich spatiotemporal pattern understanding.

2. **Continuous space advantage**: Our task is fundamentally time series prediction, with continuous features per timeslot. Autoregressive feedback in continuous space (rather than discrete) conveys finer-grained information — a more common practice in time series domains.

3. **Gradient propagation**: Feeding back continuous hidden representations allows gradients to propagate directly through the autoregressive chain, benefiting end-to-end training. Discrete classification feedback would sever gradient flow.

4. **Decoupling from classification head**: The classification head (`fc` layer) is only responsible for the final binary decision and should not participate in the intermediate time series continuation process. The transformer's core task is "continuing the time series"; final classification is an additional step.

---

### Q8: Teacher Forcing 和 Auto-regressive 训练的 Exposure Bias 问题你怎么处理？
### Q8: How do you address the Exposure Bias issue between Teacher Forcing and Auto-regressive training?

**中文回答：**

**什么是 Exposure Bias：**
Teacher forcing 训练时，decoder 的输入是 ground truth（真实值），但推理时只能使用模型自己的预测。这种训练与推理之间的分布不匹配（distribution mismatch）叫做 exposure bias，会导致推理时误差逐步累积。

**本模型的处理方式：**

模型设计了 **Scheduled Switching** 机制来缓解这个问题：
- `training_mode` 参数支持 `"regressive"`（teacher forcing）和 `"auto-regressive"` 两种模式
- `change_to_auto_regression` 参数控制切换时机：设为 0~1 之间的值时，在训练进度达到该百分比后，自动从 teacher forcing 切换到 auto-regressive 模式

**策略的好处：**
1. **前期 teacher forcing**：加速收敛，让模型快速学到基本的序列模式
2. **后期 auto-regressive**：让模型适应推理时的分布，减少 exposure bias
3. **渐进式过渡**：避免直接使用 auto-regressive 训练导致的不稳定

**当前实际配置：**
在我们的消融实验中，`training_mode="auto-regressive"` 且 `change_to_auto_regression=-1`（不切换），意味着全程使用 auto-regressive 训练。这是因为当前 `prediction_total_length=1`（只预测一步），exposure bias 的影响极小。

**English Answer:**

**What is Exposure Bias:**
During teacher forcing training, the decoder input is ground truth, but during inference only the model's own predictions are available. This distribution mismatch between training and inference is called exposure bias, leading to error accumulation during inference.

**Our approach:**

The model implements a **Scheduled Switching** mechanism:
- The `training_mode` parameter supports `"regressive"` (teacher forcing) and `"auto-regressive"` modes
- The `change_to_auto_regression` parameter controls the switch timing: when set to a value between 0 and 1, the model automatically switches from teacher forcing to auto-regressive after that percentage of training is completed

**Benefits of this strategy:**
1. **Early teacher forcing**: Accelerates convergence, helping the model quickly learn basic sequence patterns
2. **Late auto-regressive**: Adapts the model to the inference distribution, reducing exposure bias
3. **Gradual transition**: Avoids instability from direct auto-regressive training

**Current configuration:**
In our ablation experiments, `training_mode="auto-regressive"` with `change_to_auto_regression=-1` (no switching), meaning fully auto-regressive training throughout. This is because with `prediction_total_length=1` (single-step prediction), the impact of exposure bias is minimal.

---

### Q9: 如果 Autoregressive 只跑一步，那它和 Non-autoregressive / Direct 预测有什么区别？
### Q9: If the autoregressive loop runs only once, how does it differ from non-autoregressive / direct prediction?

**中文回答：**

这是一个很好的观察。确实，当 `prediction_total_length=1` 且一步就能覆盖全部 prediction horizon 时：

**从输出结果来看**：auto-regressive 和 single-shot 预测是等价的，因为没有发生反馈迭代。

**但架构上仍然不同**：

1. **Encoder-Decoder 分离**：模型仍然是 encoder-decoder 结构。即使只有一步，decoder 依然通过 cross-attention 有选择性地关注 encoder 的历史编码，而非像 encoder-only 模型那样直接在整个序列上做 attention 再取最后的输出。

2. **Decoder 的角色**：Decoder 的输入是历史序列的最后一个 step（第16天），它在 cross-attend 历史上下文的同时，为"预测区域"生成表示。这与直接用 encoder 最后一层输出做投影是不同的计算路径。

3. **可扩展性设计**：架构保留了扩展到多步预测（horizon > 1）的能力。当需要预测 3 天或 7 天时，autoregressive 机制可以自然扩展，无需改变模型架构。

4. **不同的归纳偏置（inductive bias）**：encoder-decoder + autoregressive 的组合引入了"逐步生成"的归纳偏置，即使只有一步，模型的参数化方式和梯度流动也不同于纯 encoder-only + 直接投影。

**English Answer:**

This is an astute observation. Indeed, when `prediction_total_length=1` and a single step covers the entire prediction horizon:

**In terms of output**: auto-regressive and single-shot prediction are equivalent, as no feedback iteration occurs.

**But architecturally they still differ**:

1. **Encoder-Decoder separation**: The model remains an encoder-decoder structure. Even with one step, the decoder selectively attends to the encoder's historical encoding via cross-attention, unlike encoder-only models that perform attention over the entire sequence and project the final outputs.

2. **Decoder's role**: The decoder input is the last step of the historical sequence (day 16), and it generates representations for the "prediction zone" while cross-attending to historical context. This is a different computational path from directly projecting the encoder's last-layer output.

3. **Extensibility by design**: The architecture preserves the ability to extend to multi-step prediction (horizon > 1). When predicting 3 or 7 days ahead, the autoregressive mechanism naturally extends without architecture changes.

4. **Different inductive bias**: The encoder-decoder + autoregressive combination introduces a "step-by-step generation" inductive bias. Even with one step, the model's parameterization and gradient flow differ from pure encoder-only + direct projection.

---

### Q10: prediction_step_length 和 prediction_total_length 的关系是什么？
### Q10: What is the relationship between prediction_step_length and prediction_total_length?

**中文回答：**

这两个参数共同控制了 autoregressive 预测的粒度：

- **`prediction_total_length`**（默认 1）：需要预测的**总天数**
- **`prediction_step_length`**（默认 `(0, 26)`）：每次 autoregressive 步骤预测的长度，格式为 `(天数, timeslot数)`

**计算关系：**
```
prediction_horizon = prediction_total_length × timeslots_per_day
prediction_step = prediction_step_length[0] × timeslots_per_day + prediction_step_length[1]
autoregressive_iterations = ceil(prediction_horizon / prediction_step)
```

**当前配置（horizon=1 天）：**
- `prediction_horizon = 1 × 26 = 26` timeslots
- `prediction_step = 0 × 26 + 26 = 26` timeslots
- `iterations = ceil(26/26) = 1`

**假设扩展到 horizon=3 天：**
- `prediction_horizon = 3 × 26 = 78` timeslots
- `prediction_step = 26` timeslots
- `iterations = ceil(78/26) = 3`
- 此时 autoregressive 循环执行 3 次，每次预测 1 天，前一天的输出反馈为下一天的 decoder 输入

**English Answer:**

These two parameters jointly control the granularity of autoregressive prediction:

- **`prediction_total_length`** (default 1): Total number of **days** to predict
- **`prediction_step_length`** (default `(0, 26)`): Length per autoregressive step, in format `(days, timeslots)`

**Calculation:**
```
prediction_horizon = prediction_total_length × timeslots_per_day
prediction_step = prediction_step_length[0] × timeslots_per_day + prediction_step_length[1]
autoregressive_iterations = ceil(prediction_horizon / prediction_step)
```

**Current configuration (horizon=1 day):**
- `prediction_horizon = 1 × 26 = 26` timeslots
- `prediction_step = 0 × 26 + 26 = 26` timeslots
- `iterations = ceil(26/26) = 1`

**If extended to horizon=3 days:**
- `prediction_horizon = 3 × 26 = 78` timeslots
- `prediction_step = 26` timeslots
- `iterations = ceil(78/26) = 3`
- The autoregressive loop would then execute 3 times, predicting 1 day each, with each day's output fed back as the next day's decoder input

---

### Q11: 为什么 validation_step 强制使用 auto-regressive 而训练时可以用 teacher forcing？
### Q11: Why does validation_step force auto-regressive mode while training can use teacher forcing?

**中文回答：**

这是一个重要的设计原则：

**验证必须模拟真实推理条件**：
- 在实际部署中，模型没有 ground truth 可用，必须依赖自己的预测
- 因此验证时**必须**使用 auto-regressive 模式，才能真实反映模型的推理性能
- 如果验证也用 teacher forcing，验证指标会虚高，无法反映真实的泛化能力

**训练可以灵活选择**：
- Teacher forcing 在训练早期可以加速收敛（ground truth 提供了正确的"引导信号"）
- Auto-regressive 训练更接近推理时的分布，有助于减少 exposure bias
- 两者各有优劣，因此设计了 scheduled switching 机制

这遵循了机器学习的基本原则：**训练策略可以是启发式的，但评估必须反映真实场景。**

**English Answer:**

This is an important design principle:

**Validation must simulate real inference conditions**:
- In actual deployment, the model has no ground truth available and must rely on its own predictions
- Therefore, validation **must** use auto-regressive mode to truthfully reflect inference performance
- If validation also used teacher forcing, metrics would be inflated and fail to reflect true generalization

**Training can be flexible**:
- Teacher forcing accelerates convergence in early training (ground truth provides correct "guidance signals")
- Auto-regressive training better matches the inference distribution, reducing exposure bias
- Each has trade-offs, hence the scheduled switching mechanism

This follows the fundamental ML principle: **training strategies can be heuristic, but evaluation must reflect real-world scenarios.**

---

## 第三部分：Time2Vec 与位置编码 / Part 3: Time2Vec and Positional Encoding

---

### Q12: Time2Vec 和标准 sinusoidal positional encoding 有什么区别？
### Q12: How does Time2Vec differ from standard sinusoidal positional encoding?

**中文回答：**

| 方面 | 标准 Sinusoidal PE | Time2Vec |
|------|-------------------|----------|
| 可学习性 | 不可学习，固定公式 | 完全可学习（线性层参数） |
| 输入 | 位置索引（0, 1, 2, ...） | 原始特征值（距离、经纬度等） |
| 组成 | sin + cos 的固定频率组合 | 线性项 + sin(学习频率) |
| 性质 | 纯位置编码 | 特征编码器 + 位置编码的混合 |
| 适应性 | 对所有任务相同 | 自适应学习数据中的周期性模式 |

**Time2Vec 的公式为：**
```
T2V(x) = [Linear(x), sin(Periodic(x))]
       = [Wx + b, sin(W'x + b')]
```

**关键区别**：
1. **Time2Vec 直接作用于特征值**，而非位置索引。这意味着它不仅编码了"这是序列中的第几个位置"，还编码了"这个位置的特征值是什么"
2. **可学习的频率**：sin 部分的频率和相位由网络学习，可以自动发现数据中的周期性模式（如日周期、周周期）
3. **线性项捕捉趋势**：线性部分可以捕捉非周期性的趋势变化

**English Answer:**

| Aspect | Standard Sinusoidal PE | Time2Vec |
|--------|----------------------|----------|
| Learnability | Non-learnable, fixed formula | Fully learnable (linear layer parameters) |
| Input | Position indices (0, 1, 2, ...) | Raw feature values (distance, GPS, etc.) |
| Composition | sin + cos at fixed frequencies | Linear term + sin(learned frequencies) |
| Nature | Pure positional encoding | Hybrid feature encoder + positional encoding |
| Adaptability | Same for all tasks | Adaptively learns periodic patterns in data |

**Time2Vec formula:**
```
T2V(x) = [Linear(x), sin(Periodic(x))]
       = [Wx + b, sin(W'x + b')]
```

**Key differences:**
1. **Time2Vec operates on feature values**, not position indices. It encodes not only "which position in the sequence" but also "what the feature values are at this position"
2. **Learnable frequencies**: The sin component's frequencies and phases are learned by the network, automatically discovering periodic patterns (e.g., daily, weekly cycles)
3. **Linear term captures trends**: The linear component captures non-periodic trend changes

---

### Q13: 消融实验中 Time2Vec 的提升很小（+0.81% / -0.19%），如何解释？
### Q13: Time2Vec shows minimal improvement in ablation (+0.81% / -0.19%). How do you explain this?

**中文回答：**

Time2Vec 的边际提升较小，可以从以下几个角度解释：

1. **空间特征已经主导**：消融实验表明，空间特征（distance + GPS）的贡献远大于时间特征。Distance 单独带来 +22~27% 的提升，而 Time2Vec 在已有丰富特征的基础上，边际贡献自然递减。

2. **信息冗余**：`x_additional` 中已经包含了丰富的时间信息（weekday one-hot、holiday、timeslot），这些显式时间特征可能已经覆盖了 Time2Vec 能学到的大部分周期性模式。Time2Vec 的增量主要在于对 `x_traj` 特征的非线性周期分解。

3. **数据集差异**：在 65_3_filtered 数据集上 Time2Vec 有 +0.81% 的提升，但在 discrete_bert_v2 上几乎没有提升（-0.19%）。这可能表明 Time2Vec 的效果**依赖于数据的周期性结构**——如果数据本身的周期性已被其他特征充分捕捉，Time2Vec 的额外价值有限。

4. **仍值得保留**：虽然边际提升小，但 Time2Vec 没有带来性能下降，且在 F1-Score 上一致有小幅正贡献。在计算开销可忽略的情况下，保留它是合理的。

**English Answer:**

The marginal improvement of Time2Vec is small, explained from several perspectives:

1. **Spatial features already dominate**: Ablation experiments show spatial features (distance + GPS) contribute far more than temporal features. Distance alone brings +22~27% improvement; Time2Vec's marginal contribution naturally diminishes on top of already rich features.

2. **Information redundancy**: `x_additional` already contains rich temporal information (weekday one-hot, holiday, timeslot). These explicit temporal features likely cover most periodic patterns Time2Vec could learn. Time2Vec's increment mainly lies in nonlinear periodic decomposition of `x_traj` features.

3. **Dataset dependency**: Time2Vec shows +0.81% on 65_3_filtered but virtually no improvement (-0.19%) on discrete_bert_v2. This suggests Time2Vec's effectiveness **depends on the data's periodic structure** — when periodicity is already captured by other features, its additional value is limited.

4. **Still worth retaining**: Despite small marginal gains, Time2Vec causes no performance degradation and consistently shows small positive F1-Score contributions. With negligible computational overhead, retaining it is justified.

---

### Q14: 如果不用 Time2Vec，你用的是什么替代？input_projection 的作用是什么？
### Q14: What alternative do you use without Time2Vec? What does input_projection do?

**中文回答：**

当 `positional_encoding=None`（如 Exp 0, 1, 2 以及 Exp 5 中不使用 Time2Vec 时）：

1. **特征拼接**：`x_traj` 和 `x_additional` 在最后一个维度上直接拼接（`torch.cat`）
2. **线性投影**：使用 `input_projection`（一个线性层）将拼接后的特征投影到 `hidden_dim * 2` 维度

```python
x = torch.cat((input1, input2), dim=-1)
x = self.input_projection(x)  # 投影到固定维度
```

这样做的原因：
- Transformer 要求输入维度 **必须能被 head 数整除**（`hidden_dim * 2 = 128`，被 4 个 head 整除为 32）
- 不同实验的特征数量不同（取决于开关了哪些特征），投影层确保输入维度一致
- 线性投影本质上是一个简单的特征融合，不包含任何周期性建模能力

**English Answer:**

When `positional_encoding=None` (e.g., Exp 0, 1, 2, and Exp 5 without Time2Vec):

1. **Feature concatenation**: `x_traj` and `x_additional` are directly concatenated along the last dimension (`torch.cat`)
2. **Linear projection**: `input_projection` (a linear layer) projects the concatenated features to `hidden_dim * 2` dimensions

```python
x = torch.cat((input1, input2), dim=-1)
x = self.input_projection(x)
```

Rationale:
- Transformer requires input dimension **divisible by the number of heads** (`hidden_dim * 2 = 128`, divisible by 4 heads = 32)
- Different experiments have varying feature counts (depending on which features are enabled); the projection layer ensures consistent input dimensions
- Linear projection is essentially simple feature fusion without any periodic modeling capability

---

## 第四部分：消融实验设计 / Part 4: Ablation Study Design

---

### Q15: 你的消融实验设计遵循什么原则？为什么要分四个部分？
### Q15: What principles guide your ablation study design? Why four parts?

**中文回答：**

消融实验分为四个部分，遵循"**从弱到强，先加后减**"的原则：

**Part 1 — 增量构建（Exp 0→3）**：从最弱的 temporal baseline 开始，逐步添加 distance → GPS → Time2Vec，观察**每个组件的边际贡献**。这回答了"每个特征增加了多少价值？"

**Part 2 — 成组消融（Exp 4, 5）**：从完整模型出发，分别移除整个空间组（distance+GPS）和整个时间组（weekday+holiday+timeslot+Time2Vec），回答"**空间 vs 时间，哪类信息更关键？**"

**Part 3 — 单特征消融（Exp 6, 7）**：从完整模型出发，分别移除 distance 和 GPS，回答"**最关键的单一特征是什么？**"避免与 Part 2 冗余。

**Part 4 — Momentum 模块（Exp 8, 9）**：单独放置，不混入主线。Momentum 是一个增强模块，其效果是 PR trade-off（Recall↑ Precision↓），而非一致性提升。

**设计理由**：
- 增量构建证明"每加一个都有用"
- 成组消融证明"空间主导"
- 单特征消融避免冗余，锁定最关键特征
- Momentum 独立分析，防止干扰主线结论

**English Answer:**

The ablation study is divided into four parts, following the principle of "**weak to strong, add then remove**":

**Part 1 — Incremental Build-up (Exp 0→3)**: Starting from the weakest temporal baseline, progressively adding distance → GPS → Time2Vec, observing **each component's marginal contribution**. This answers "how much value does each feature add?"

**Part 2 — Group Ablation (Exp 4, 5)**: Starting from the full model, removing the entire spatial group (distance+GPS) and entire temporal group (weekday+holiday+timeslot+Time2Vec) respectively. This answers "**spatial vs temporal — which category is more critical?**"

**Part 3 — Single-feature Ablation (Exp 6, 7)**: Starting from the full model, removing distance and GPS individually. This answers "**which single feature is most critical?**" while avoiding redundancy with Part 2.

**Part 4 — Momentum Module (Exp 8, 9)**: Placed separately, not mixed into the main line. Momentum is an enhancement module whose effect is a PR trade-off (Recall↑ Precision↓), not consistent improvement.

**Design rationale**:
- Incremental build-up proves "each addition is useful"
- Group ablation proves "spatial dominates"
- Single-feature ablation avoids redundancy, pinpointing the most critical feature
- Momentum analyzed independently to prevent interference with main conclusions

---

### Q16: 空间特征为什么如此主导？移除空间组后准确率下降约 25%，如何解释？
### Q16: Why do spatial features dominate so heavily? How do you explain the ~25% accuracy drop when removing the spatial group?

**中文回答：**

移除空间组后（Exp 4），准确率从 ~80% 降到 ~54%（接近随机猜测），这说明：

1. **"在家"本质上是一个空间概念**：一个人是否"在家"由其物理位置决定。Distance to home 直接量化了这个概念——距离越近，在家概率越高。这是一个极强的先验信号。

2. **Distance 是最直接的特征**：加入 distance 后（Exp 0→1），准确率跳升 22-27%，这是所有特征中最大的单步提升。Distance 几乎可以作为在家状态的**近似代理变量（proxy）**。

3. **时间特征只能捕捉统计规律**：weekday、holiday、timeslot 只能告诉模型"这个时间段在家的概率更高"，但无法提供当天的实际位置信息。

4. **Full − Temporal（Exp 5）只下降 ~1.5-1.9%**：反过来验证了，即使移除所有时间特征，只要有空间信息，模型性能几乎不受影响。

**结论**：对于 presence prediction 任务，空间特征是**充分且近乎必要**的，时间特征是有益但非关键的补充。

**English Answer:**

After removing the spatial group (Exp 4), accuracy drops from ~80% to ~54% (near random guessing), indicating:

1. **"Being at home" is inherently a spatial concept**: Whether someone is "at home" is determined by physical location. Distance to home directly quantifies this — closer distance means higher probability of being home. This is an extremely strong prior signal.

2. **Distance is the most direct feature**: Adding distance (Exp 0→1) yields a 22-27% accuracy jump — the largest single-step improvement among all features. Distance serves as an almost direct **proxy variable** for home presence.

3. **Temporal features only capture statistical patterns**: Weekday, holiday, and timeslot can only tell the model "presence probability is higher during this time period," but cannot provide actual location information for the specific day.

4. **Full − Temporal (Exp 5) drops only ~1.5-1.9%**: Conversely validates that even without any temporal features, as long as spatial information is available, model performance is barely affected.

**Conclusion**: For presence prediction, spatial features are **sufficient and nearly necessary**, while temporal features are beneficial but non-critical supplements.

---

### Q17: Distance 和 GPS 的关系是什么？两者是否冗余？
### Q17: What is the relationship between Distance and GPS? Are they redundant?

**中文回答：**

从消融结果来看：
- Full − Distance (Exp 6): -1.75% / -1.87%
- Full − GPS (Exp 7): -2.75% / -0.61%

两者都有独立贡献，但贡献程度不同，且不完全冗余：

1. **Distance 是一维聚合信号**：distance_to_home 是一个标量，将二维位置信息压缩为"到家多远"。信息损失但信噪比高。

2. **GPS 是二维原始信号**：经度和纬度保留了完整的位置信息，可以区分"在公司"和"在超市"（即使两者离家距离相同）。但信噪比可能更低，需要更多数据来学习有效模式。

3. **互补而非冗余**：
   - Distance 提供粗粒度的"远/近"信号（对在家判断最直接）
   - GPS 提供细粒度的"在哪里"信号（可以学到特定地点的模式）
   - 两者结合使模型既有强基线信号，又有细节区分能力

4. **数据集差异**：GPS 在 65_3_filtered 上贡献更大（-2.75%），在 discrete_bert_v2 上较小（-0.61%），可能与数据中的位置多样性有关。

**English Answer:**

From ablation results:
- Full − Distance (Exp 6): -1.75% / -1.87%
- Full − GPS (Exp 7): -2.75% / -0.61%

Both make independent contributions but to different degrees, and are not fully redundant:

1. **Distance is a 1D aggregated signal**: distance_to_home is a scalar that compresses 2D location into "how far from home." Information loss occurs but signal-to-noise ratio is high.

2. **GPS is a 2D raw signal**: Longitude and latitude preserve complete location information, distinguishing "at work" vs "at supermarket" (even if both are equidistant from home). But SNR may be lower, requiring more data to learn effective patterns.

3. **Complementary, not redundant**:
   - Distance provides coarse "near/far" signal (most direct for home presence)
   - GPS provides fine-grained "where exactly" signal (can learn location-specific patterns)
   - Together, the model has both a strong baseline signal and detail differentiation

4. **Dataset-dependent**: GPS contributes more on 65_3_filtered (-2.75%) than discrete_bert_v2 (-0.61%), possibly related to location diversity in the data.

---

### Q18: Momentum 为什么导致 PR trade-off？为什么不是一致性提升？
### Q18: Why does Momentum cause a PR trade-off? Why not consistent improvement?

**中文回答：**

Momentum（动量）特征定义为相邻时间槽之间 distance 的变化率：`momentum[t] = distance[t] - distance[t-1]`

**PR trade-off 的原因：**

1. **Momentum 增强了"正在回家"的信号**：当 momentum 为负（距离在减小），模型更倾向于预测"即将在家"，这提高了 Recall（减少漏判）。

2. **但也增加了误判**：距离减小不一定意味着回家（可能只是在附近移动），这增加了 False Positive，降低了 Precision。

3. **信息噪声**：momentum 基于归一化距离的差分计算，数值很小，用 `tanh(x * 100)` 放大。这种放大操作可能引入噪声，使模型对微小距离变化过度敏感。

4. **在 65_3_filtered 上 Acc 下降 -1.31%**：说明噪声影响 > 信号增益
5. **在 discrete_bert_v2 上 Acc 上升 +0.31%**：说明数据中 momentum 的信号更清晰

因此，momentum 被设计为可选的增强模块，而非默认配置。

**English Answer:**

Momentum feature is defined as the rate of change of distance between adjacent timeslots: `momentum[t] = distance[t] - distance[t-1]`

**Reasons for PR trade-off:**

1. **Momentum amplifies the "coming home" signal**: When momentum is negative (distance decreasing), the model is more inclined to predict "will be at home soon," improving Recall (fewer missed detections).

2. **But also increases false positives**: Decreasing distance doesn't necessarily mean going home (could be moving nearby), increasing False Positives and reducing Precision.

3. **Information noise**: Momentum is computed from normalized distance differences — very small values amplified by `tanh(x * 100)`. This amplification may introduce noise, making the model oversensitive to minor distance fluctuations.

4. **On 65_3_filtered, Acc drops -1.31%**: Noise impact > signal gain
5. **On discrete_bert_v2, Acc rises +0.31%**: Momentum signal is clearer in this data

Therefore, momentum is designed as an optional enhancement module rather than a default configuration.

---

## 第五部分：损失函数与训练策略 / Part 5: Loss Function and Training Strategy

---

### Q19: 为什么用 BCEWithLogitsLoss 而不是 CrossEntropyLoss？
### Q19: Why BCEWithLogitsLoss instead of CrossEntropyLoss?

**中文回答：**

1. **任务是多标签二分类**：每个 timeslot 独立预测在家/不在家，不是 timeslot 之间的多类分类。BCEWithLogitsLoss 适用于每个输出单元独立的二分类。

2. **数值稳定性**：BCEWithLogitsLoss 内部将 sigmoid 和 BCE loss 合并计算，比先 sigmoid 再 BCE 更数值稳定（避免 log(0) 的问题）。

3. **支持 pos_weight**：可以通过 `pos_weight` 参数调整正负样本的权重，处理类别不平衡问题。当前数据中正负样本比例接近 1:1（约 48635:39921），但在某些用户子集中可能不平衡。

4. **输出维度为 1**：模型最终线性层输出维度为 1（单个 logit），自然匹配 BCEWithLogitsLoss。如果用 CrossEntropyLoss，需要输出 2 维（两个类的 logit），增加参数量但无额外收益。

**English Answer:**

1. **Task is multi-label binary classification**: Each timeslot independently predicts home/not-home, not multi-class classification across timeslots. BCEWithLogitsLoss is appropriate for per-unit independent binary classification.

2. **Numerical stability**: BCEWithLogitsLoss internally combines sigmoid and BCE loss computation, more numerically stable than separate sigmoid → BCE (avoids log(0) issues).

3. **pos_weight support**: The `pos_weight` parameter adjusts positive/negative sample weights for class imbalance. Current data has near 1:1 ratio (~48635:39921), but certain user subsets may be imbalanced.

4. **Output dimension is 1**: The model's final linear layer outputs dimension 1 (single logit), naturally matching BCEWithLogitsLoss. CrossEntropyLoss would require output dimension 2 (logits for two classes), increasing parameters with no additional benefit.

---

### Q20: Combined Loss 是什么？为什么要同时优化分类损失和时间序列损失？
### Q20: What is Combined Loss? Why optimize both classification loss and time series loss?

**中文回答：**

模型支持可选的 combined loss 机制（通过 `use_combined_loss` 参数控制）：

**组成：**
- **主损失**：BCEWithLogitsLoss — 最终二分类的交叉熵损失
- **辅助损失**：MSELoss — transformer 输出与编码后的目标序列之间的时间序列重建损失
- **总损失**：`total_loss = BCE_loss + secondary_loss_weight × MSE_loss`

**设计动机：**
1. **多任务学习**：Transformer 的核心任务是"延续时间序列"，辅助损失直接监督这个中间过程，确保 transformer 输出的质量
2. **正则化效果**：辅助损失防止 transformer 输出退化为仅服务于最终分类的"快捷表示"，迫使它保留时空信息
3. **更好的表示学习**：通过同时优化时间序列延续和分类，模型学到更丰富的中间表示

**当前配置**：在消融实验中 `use_combined_loss=False`，仅使用 BCE 分类损失。

**English Answer:**

The model supports an optional combined loss mechanism (controlled by `use_combined_loss`):

**Composition:**
- **Primary loss**: BCEWithLogitsLoss — cross-entropy for final binary classification
- **Auxiliary loss**: MSELoss — time series reconstruction loss between transformer output and encoded target sequence
- **Total loss**: `total_loss = BCE_loss + secondary_loss_weight × MSE_loss`

**Design motivation:**
1. **Multi-task learning**: The transformer's core task is "continuing the time series"; the auxiliary loss directly supervises this intermediate process, ensuring transformer output quality
2. **Regularization effect**: Auxiliary loss prevents transformer output from degenerating into "shortcut representations" serving only final classification, forcing it to preserve spatiotemporal information
3. **Better representation learning**: By jointly optimizing time series continuation and classification, the model learns richer intermediate representations

**Current configuration**: In ablation experiments, `use_combined_loss=False`, using only BCE classification loss.

---

### Q21: 学习率调度策略是什么？为什么选择 OneCycleLR？
### Q21: What is the learning rate scheduling strategy? Why OneCycleLR?

**中文回答：**

模型使用 **OneCycleLR** 学习率调度器（通过 `model_util.configure_optimizers` 配置），核心参数：

- `LR_scheduler_max = 0.00009`：学习率峰值
- `LR_scheduler_min = 0.000000175`：最小学习率
- `LR_scheduler_convergence = 0.000016`：收敛阶段学习率
- `LR_increase_phase_percentage = 0.05`：warmup 阶段占总训练时间的 5%

**选择 OneCycleLR 的原因：**
1. **Transformer 对学习率敏感**："Attention Is All You Need" 论文中提出了 warmup + decay 的策略，OneCycleLR 是其一种实现
2. **Super-convergence**：OneCycleLR 通过先升后降的学习率，可以在更少的 epoch 内达到更好的性能
3. **适配短训练**：消融实验仅 10 个 epoch，OneCycleLR 的 warmup → peak → decay 曲线在短训练中表现良好

**English Answer:**

The model uses **OneCycleLR** learning rate scheduler (configured via `model_util.configure_optimizers`), with key parameters:

- `LR_scheduler_max = 0.00009`: Peak learning rate
- `LR_scheduler_min = 0.000000175`: Minimum learning rate
- `LR_scheduler_convergence = 0.000016`: Convergence phase learning rate
- `LR_increase_phase_percentage = 0.05`: Warmup phase = 5% of total training

**Why OneCycleLR:**
1. **Transformers are LR-sensitive**: "Attention Is All You Need" proposed warmup + decay strategy; OneCycleLR is one implementation
2. **Super-convergence**: The rise-then-fall LR profile achieves better performance in fewer epochs
3. **Suits short training**: Ablation experiments use only 10 epochs; OneCycleLR's warmup → peak → decay curve works well for short training

---

## 第六部分：数据处理与特征工程 / Part 6: Data Processing and Feature Engineering

---

### Q22: x_traj 和 x_additional 的划分依据是什么？为什么这样划分？
### Q22: What is the basis for dividing x_traj and x_additional? Why this division?

**中文回答：**

划分依据是特征在**时间维度上的可知性**：

- **`x_traj`（future unknown / 未来未知）**：[longitude, latitude, distance_to_home, minute, momentum]
  - 这些特征在预测时间点上是**未知的**——我们不知道用户明天的经纬度和到家距离
  - 它们反映的是用户的**实际行为状态**

- **`x_additional`（future known / 未来已知）**：[is_holiday(2维), weekday(7维), timeslot(1维)]
  - 这些特征在预测时间点上是**已知的**——我们知道明天是周几、是否假日、每个时间槽
  - 它们反映的是**日历/环境上下文**

**这种划分的意义：**
1. 在编码阶段，Time2Vec 对 `x_traj` 和 `x_additional` 分别编码后相加，实现了不同性质特征的专门处理
2. 理论上，`x_additional` 可以为 decoder 提供未来时间点的上下文信息（虽然当前实现中 decoder 也使用编码后的整体表示）

**English Answer:**

The division is based on feature **temporal availability**:

- **`x_traj` (future unknown)**: [longitude, latitude, distance_to_home, minute, momentum]
  - These features are **unknown** at prediction time — we don't know the user's GPS or distance tomorrow
  - They reflect the user's **actual behavioral state**

- **`x_additional` (future known)**: [is_holiday(2-dim), weekday(7-dim), timeslot(1-dim)]
  - These features are **known** at prediction time — we know tomorrow's weekday, holiday status, each timeslot
  - They reflect **calendar/environmental context**

**Significance of this division:**
1. During encoding, Time2Vec encodes `x_traj` and `x_additional` separately before summing, enabling specialized processing of different feature types
2. Theoretically, `x_additional` can provide future time point context for the decoder (though current implementation uses the combined encoded representation for the decoder as well)

---

### Q23: Intraday Momentum 的计算方式为什么要"只在天内计算，不跨天"？
### Q23: Why is Intraday Momentum computed "within each day only, not across days"?

**中文回答：**

跨天计算 momentum 会引入语义错误：

1. **时间不连续**：一天的最后一个 timeslot（如 23:00）到第二天的第一个 timeslot（如 06:00），中间有大约 7 小时的空白。计算这两个时间点之间的距离差分没有物理意义。

2. **模式断裂**：用户可能在 23:00 还在外面，06:00 已经回到家。跨天 momentum 会产生巨大的负值（距离骤降），但这不代表一个连续的"回家运动"过程，而只是一个时间断点。

3. **归一化问题**：跨天差分的数值范围和天内差分差异很大，混合计算会导致特征分布不均匀。

**因此：**
- 每天第一个 timeslot 的 momentum 设为 0（没有前一时间点可参考）
- 只在 `[t-1, t]`（同一天内的连续时间槽）之间计算差分

**English Answer:**

Cross-day momentum computation introduces semantic errors:

1. **Temporal discontinuity**: The last timeslot of one day (e.g., 23:00) to the first timeslot of the next day (e.g., 06:00) has a ~7-hour gap. Computing distance differences between these points has no physical meaning.

2. **Pattern breakage**: A user might be outside at 23:00 and home at 06:00. Cross-day momentum would show a huge negative spike (distance drop), but this doesn't represent a continuous "going home" movement — just a temporal discontinuity.

3. **Normalization issues**: Cross-day differences have vastly different value ranges compared to intra-day differences, causing uneven feature distributions.

**Therefore:**
- The first timeslot of each day has momentum = 0 (no preceding reference point)
- Differences are only computed between `[t-1, t]` (consecutive timeslots within the same day)

---

## 第七部分：评估方法与实验设置 / Part 7: Evaluation Method and Experimental Setup

---

### Q24: 为什么用滑动窗口评估而不是简单的 train/test split 评估？
### Q24: Why sliding window evaluation instead of simple train/test split evaluation?

**中文回答：**

评估采用滑动窗口方式（`window_size=16`, `window_offset_step=1`），原因是：

1. **最大化评估样本量**：对于每个用户，可以从不同偏移位置创建多个评估窗口，增加统计显著性。

2. **评估鲁棒性**：不同起始位置的窗口可能包含不同的时间模式（工作日 vs 周末、假期 vs 非假期）。滑动窗口确保模型在所有可能的上下文下都被评估。

3. **模拟实际使用场景**：在实际部署中，模型会在不同时间点被调用进行预测。滑动窗口模拟了这种连续预测的场景。

4. **避免选择偏差**：固定的 test split 可能恰好包含（或排除）某些特殊时段（如连续假期），导致评估结果有偏差。

**English Answer:**

Evaluation uses a sliding window approach (`window_size=16`, `window_offset_step=1`) because:

1. **Maximize evaluation samples**: For each user, multiple evaluation windows from different offset positions increase statistical significance.

2. **Robustness assessment**: Windows starting at different positions may cover different temporal patterns (weekdays vs weekends, holidays vs non-holidays). Sliding windows ensure the model is evaluated across all possible contexts.

3. **Simulates real deployment**: In production, the model would be called at various time points for prediction. Sliding windows simulate this continuous prediction scenario.

4. **Avoids selection bias**: Fixed test splits might coincidentally include (or exclude) special periods (e.g., consecutive holidays), biasing evaluation results.

---

### Q25: 为什么使用多随机种子（multi-seed）评估？
### Q25: Why use multi-seed evaluation?

**中文回答：**

使用多随机种子（默认支持 seeds=[2, 42, 123]）评估，报告 mean ± std，原因是：

1. **减少随机性影响**：深度学习训练结果受随机初始化、数据打乱顺序等随机因素影响。单次运行的结果可能不具代表性。

2. **统计可靠性**：报告 mean ± std 可以让读者判断结果的**可靠性和可重复性**。如果 std 很大，说明模型对初始化敏感。

3. **学术规范**：论文中报告多 seed 的平均性能和方差是学术界的标准做法，增加结论的可信度。

4. **对比的公平性**：消融实验需要比较不同配置的性能差异。多 seed 可以确保观察到的差异是**系统性的**（由特征变化引起），而非随机波动。

**English Answer:**

Multi-seed evaluation (supporting seeds=[2, 42, 123]) with mean ± std reporting:

1. **Reduces randomness effects**: Deep learning results are affected by random initialization, data shuffling order, etc. Single-run results may not be representative.

2. **Statistical reliability**: Reporting mean ± std lets readers judge result **reliability and reproducibility**. Large std indicates sensitivity to initialization.

3. **Academic standards**: Reporting multi-seed average performance and variance is standard practice in academia, increasing conclusion credibility.

4. **Fair comparison**: Ablation experiments compare performance differences between configurations. Multi-seed ensures observed differences are **systematic** (caused by feature changes) rather than random fluctuation.

---

### Q26: 你的数据划分策略是什么？如何避免数据泄露？
### Q26: What is your data splitting strategy? How do you prevent data leakage?

**中文回答：**

1. **按时间顺序划分**：使用前 80% 的天数作为训练集，后 20% 作为验证集（`split=20`）。这是时间序列的标准做法——不能用未来的数据训练来预测过去。

2. **Per-user 划分**：每个用户独立划分训练/验证集，确保每个用户的时间连续性。

3. **无数据泄露保证**：
   - 训练窗口只包含验证期之前的数据
   - 评估时的滑动窗口只在验证集范围内移动
   - 特征计算（如 momentum）只在天内进行，不跨越训练/验证边界

4. **序列构建**：`sequence_size=16` 天的窗口 + `stride_size=1` 天的步幅，构建训练样本。窗口内最后 `prediction_total_length` 天作为预测目标。

**English Answer:**

1. **Chronological split**: First 80% of days for training, last 20% for validation (`split=20`). Standard practice for time series — cannot train on future data to predict the past.

2. **Per-user split**: Each user's train/validation sets are independently divided, ensuring temporal continuity per user.

3. **Data leakage prevention**:
   - Training windows contain only data before the validation period
   - Evaluation sliding windows operate only within the validation set range
   - Feature computation (e.g., momentum) is intra-day only, never crossing train/validation boundaries

4. **Sequence construction**: Windows of `sequence_size=16` days + `stride_size=1` day step, building training samples. The last `prediction_total_length` days within each window serve as prediction targets.

---

## 第八部分：整体设计与学术价值 / Part 8: Overall Design and Academic Value

---

### Q27: 你的模型相比简单的 baseline（如 LSTM、MLP）有什么优势？
### Q27: What advantages does your model have over simple baselines (e.g., LSTM, MLP)?

**中文回答：**

1. **长程依赖建模**：Transformer 的 self-attention 可以直接建模任意两个时间点之间的依赖，不受 LSTM 的序列瓶颈限制。16 天窗口中，第 1 天和第 16 天可以直接交互。

2. **并行计算**：Transformer 的训练可以高度并行化，不需要像 LSTM 那样按时间步顺序计算。

3. **Cross-attention 机制**：Encoder-decoder 的 cross-attention 使预测过程可以有选择性地关注历史中最相关的部分，而非像 LSTM 那样将所有历史压缩为一个固定大小的隐藏状态。

4. **灵活的预测长度**：通过 autoregressive 机制，模型可以灵活调整预测 horizon，而 MLP 的输出维度是固定的。

5. **Time2Vec 编码**：可学习的周期性编码比 LSTM 的隐式时间建模更显式和可解释。

**English Answer:**

1. **Long-range dependency modeling**: Transformer's self-attention directly models dependencies between any two time points without LSTM's sequential bottleneck. Day 1 and day 16 in a 16-day window can directly interact.

2. **Parallel computation**: Transformer training is highly parallelizable, unlike LSTM's sequential time-step computation.

3. **Cross-attention mechanism**: Encoder-decoder cross-attention enables selective focus on the most relevant historical parts for prediction, rather than compressing all history into a fixed-size hidden state like LSTM.

4. **Flexible prediction length**: Through the autoregressive mechanism, the model can flexibly adjust prediction horizon, while MLP output dimensions are fixed.

5. **Time2Vec encoding**: Learnable periodic encoding is more explicit and interpretable than LSTM's implicit temporal modeling.

---

### Q28: 你的研究的主要贡献是什么？
### Q28: What are the main contributions of your research?

**中文回答：**

1. **系统性的特征重要性分析**：通过四阶段消融实验，系统证明了在 presence prediction 任务中空间特征（特别是 distance to home）的主导地位，这为该领域的特征工程提供了实证指导。

2. **Encoder-Decoder Transformer 应用于 presence prediction**：将完整的 encoder-decoder Transformer 架构（含 autoregressive 解码和 Time2Vec 编码）应用于老年人在家状态预测，验证了该架构在此任务上的有效性。

3. **多数据集交叉验证**：在两个不同的数据集上进行对比实验，增强了结论的泛化性和可信度。

4. **Momentum 的 PR trade-off 分析**：揭示了运动特征在 presence prediction 中并非一致性提升，而是引入了 Precision-Recall 的权衡，为实际应用中的特征选择提供了参考。

**English Answer:**

1. **Systematic feature importance analysis**: Through a four-stage ablation study, we systematically demonstrate the dominance of spatial features (especially distance to home) in presence prediction, providing empirical guidance for feature engineering in this domain.

2. **Encoder-Decoder Transformer for presence prediction**: Applying a full encoder-decoder Transformer architecture (with autoregressive decoding and Time2Vec encoding) to elderly home presence prediction, validating its effectiveness for this task.

3. **Multi-dataset cross-validation**: Comparative experiments on two different datasets enhance the generalizability and credibility of conclusions.

4. **Momentum PR trade-off analysis**: Revealing that motion features do not consistently improve presence prediction but introduce a Precision-Recall trade-off, providing practical guidance for feature selection in real applications.

---

### Q29: 你的模型有什么局限性？未来改进方向是什么？
### Q29: What are your model's limitations? What are future improvement directions?

**中文回答：**

**局限性：**

1. **单步预测**：当前 `prediction_total_length=1`，autoregressive 机制未被充分利用。更长的 horizon 才能真正展示 autoregressive 的价值和挑战。

2. **缺乏 Decoder-Only 对比**：没有与 GPT 风格的 decoder-only Transformer 进行实验对比，无法定量证明 encoder-decoder 的优越性。

3. **数据规模有限**：54 个用户的数据量对 Transformer 来说相对较小，可能无法充分发挥其在大规模数据上的优势。

4. **无 Scheduled Sampling 对比**：只实现了硬切换的 scheduled switching，没有实现更精细的 scheduled sampling（随机混合 teacher forcing 和 auto-regressive）。

**未来改进方向：**
1. 扩展到多天预测（horizon=3, 7），充分测试 autoregressive 的误差累积特性
2. 添加 decoder-only 和 encoder-only 的对比基线
3. 引入 attention visualization，分析模型关注的时间模式
4. 探索 Scheduled Sampling 和 Curriculum Learning 策略
5. 在更大规模的数据集上验证

**English Answer:**

**Limitations:**

1. **Single-step prediction**: Current `prediction_total_length=1` means the autoregressive mechanism is not fully utilized. Longer horizons would truly demonstrate AR's value and challenges.

2. **No Decoder-Only comparison**: No experimental comparison with GPT-style decoder-only Transformer, unable to quantitatively prove encoder-decoder superiority.

3. **Limited data scale**: 54 users is relatively small for Transformers, potentially unable to fully leverage their advantages on large-scale data.

4. **No Scheduled Sampling comparison**: Only hard-switch scheduled switching is implemented, without finer-grained scheduled sampling (stochastic mixing of teacher forcing and auto-regressive).

**Future improvement directions:**
1. Extend to multi-day prediction (horizon=3, 7) to fully test autoregressive error accumulation
2. Add decoder-only and encoder-only comparison baselines
3. Introduce attention visualization to analyze temporal patterns the model focuses on
4. Explore Scheduled Sampling and Curriculum Learning strategies
5. Validate on larger-scale datasets

---

### Q30: 为什么选择 0.5 作为分类阈值？是否尝试过其他阈值？
### Q30: Why choose 0.5 as the classification threshold? Have you tried other thresholds?

**中文回答：**

0.5 是二分类的**标准默认阈值**，基于以下考虑：

1. **对称决策**：0.5 意味着"当模型认为在家的概率超过 50% 时判定为在家"，这是最无偏的决策边界。

2. **数据接近平衡**：我们的数据中正负样本比例接近 1:1（如 48635:39921），不需要通过调整阈值来补偿类别不平衡。

3. **可解释性**：0.5 阈值直观且易于解释。

**进一步分析**：
- 评估中保存了每个样本的概率值（`y_prob`），可以事后绘制 ROC 曲线和 PR 曲线，分析不同阈值下的表现
- 如果实际应用对 Recall 或 Precision 有特殊要求（如老年人安全监护更关注 Recall），可以调整阈值进行优化
- Momentum 模块的 PR trade-off 分析也暗示了阈值调整的潜在价值

**English Answer:**

0.5 is the **standard default threshold** for binary classification, based on:

1. **Symmetric decision**: 0.5 means "classify as home when model estimates >50% probability," the most unbiased decision boundary.

2. **Near-balanced data**: Our data has near 1:1 positive-negative ratio (e.g., 48635:39921), no need to adjust threshold for class imbalance.

3. **Interpretability**: 0.5 threshold is intuitive and easy to explain.

**Further analysis**:
- Evaluation saves per-sample probabilities (`y_prob`), enabling post-hoc ROC and PR curve analysis at different thresholds
- If real applications have specific Recall or Precision requirements (e.g., elderly safety monitoring prioritizes Recall), the threshold can be tuned
- The Momentum module's PR trade-off analysis also hints at the potential value of threshold tuning

---

## 附录：快速参考卡 / Appendix: Quick Reference Card

### 关键数值（务必记住）

| 指标 | 数值 |
|------|------|
| Full Model Accuracy | ~80.2% (DS1) / ~80.8% (DS2) |
| Temporal Baseline Accuracy | ~55.5% (DS1) / ~52.5% (DS2) |
| Distance 单独贡献 | +22.5% (DS1) / +27.1% (DS2) |
| GPS 边际贡献 | +1.4% (both) |
| Time2Vec 边际贡献 | +0.8% (DS1) / -0.2% (DS2) |
| 移除空间组的影响 | -25.7% (DS1) / -27.3% (DS2) |
| 移除时间组的影响 | -1.5% (DS1) / -1.9% (DS2) |
| 总样本量 | ~81K (DS1) / ~89K (DS2) |
| 用户数 | 54 users |
| 窗口大小 | 16 days |
| Transformer 层数 | 4 (encoder) + 4 (decoder) |
| Hidden dim | 64 (→ 128 after Time2Vec) |
| Attention heads | 4 |

### 一句话总结

> **"We propose an encoder-decoder Transformer with Time2Vec encoding and autoregressive decoding for elderly home presence prediction. Our systematic ablation study demonstrates that spatial features — particularly distance to home — are the dominant predictor, contributing over 22% accuracy improvement, while temporal features provide complementary but non-critical enhancement."**

> **"我们提出了一个基于 encoder-decoder Transformer + Time2Vec 编码 + 自回归解码的老年人在家状态预测模型。系统性消融实验证明，空间特征（特别是到家距离）是主导预测因子，贡献超过 22% 的准确率提升，而时间特征提供了有益但非关键的补充。"**
