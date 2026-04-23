# Dual-Style Mixing Analysis for InST

## 1. Problem Statement

在固定内容图、风格强度、采样步数、随机种子都相同的情况下，以下两种输入在当前实现中可能产生明显不同结果：

- modern(0.3) + vangogh(0.7)
- vangogh(0.7) + modern(0.3)

直观上这两者看起来只是顺序互换，权重保持一致，结果似乎应当接近甚至一致。但在当前实现里，这两个条件并不等价。

---

## 2. Root Cause (Why Order Matters Now)

当前实现的双风格流程包含三层融合：

1. 风格图像融合（用于 conditioning）
2. 风格 latent 融合（用于 AdaIN 与初始化）
3. 文本或 token 条件（由 embedding_manager 当前加载的风格向量决定）

关键不对称点在第 3 层：

- 系统只加载第一个风格对应的 embedding（即 style_name）
- 第二个风格主要通过图像/latent 路径参与，而不是同等级 embedding 条件

这意味着：

- modern(0.3) + vangogh(0.7)：conditioning 语义锚点偏 modern
- vangogh(0.7) + modern(0.3)：conditioning 语义锚点偏 vangogh

所以即使权重互补且 seed 相同，条件分布仍不同，输出自然不同。

---

## 3. Theoretical View

### 3.1 Symmetric parts

图像融合与 latent 融合通常写成：

$$
I_{mix} = w_1 I_1 + w_2 I_2, \quad w_1 + w_2 = 1
$$

$$
z_{mix} = w_1 z_1 + w_2 z_2, \quad w_1 + w_2 = 1
$$

若仅看这两步，交换风格与权重后是可交换的（commutative）。

### 3.2 Asymmetric part

conditioning 使用的学习向量来自当前激活 embedding：

$$
c = f(\text{prompt}, E_{active}, I_{mix})
$$

其中 $E_{active}$ 在当前实现里只等于“第一个风格”的 embedding，而不是 $E_1, E_2$ 的加权组合。

因此两次输入对应不同的 $E_{active}$，所以 $c$ 不同。

### 3.3 Nonlinear amplification

扩散采样与 U-Net 去噪链路是强非线性映射。即使输入条件差异看起来很小，也会被逐步放大：

$$
x_{t-1} = \mathcal{D}_\theta(x_t, c, t)
$$

因此顺序差异最终会显著体现到视觉结果。

---

## 4. Why Fixed Seed Does Not Force Same Output

固定 seed 的意义是：

- 在相同条件下可复现（same condition -> same output）

它不保证：

- 在不同条件下得到相同输出（different condition -> same output）

当前两个顺序输入对应的条件向量不相同，因此 seed 相同也不会让结果强制一致。

---

## 5. Symmetric Solution Options

## 5.1 Option A: Canonical Ordering (Engineering Symmetry)

思路：在进入推理前，将风格对标准化，例如按风格名排序，并同步重排权重。

例如：

- 输入 vangogh(0.7)+modern(0.3)
- 规范化为 modern(0.3)+vangogh(0.7)

这样两种输入会进入完全一致的内部分支。

优点：

- 实现简单
- 兼容现有代码结构
- 可快速保证顺序不敏感

缺点：

- 本质上是输入标准化，不是完整的语义级双 embedding 融合
- 仍然只有一个 active embedding 在 conditioning 中起主导作用

## 5.2 Option B: True Dual-Embedding Mixing (Model Symmetry)

思路：同时加载两套 embedding，并在 conditioning 侧做显式加权融合：

$$
E_{mix} = w_1 E_1 + w_2 E_2
$$

然后用 $E_{mix}$ 参与 prompt token 对应的条件构建。

优点：

- 从机制上更对称
- 与图像/latent 融合保持一致的加权逻辑
- 解释性更强，理论上更合理

缺点：

- 需要修改 embedding manager 或 conditioning 组装逻辑
- 工程复杂度高，需验证数值稳定性与风格可控性

## 5.3 Option C: Dual-Branch Conditioning + Weighted Combine

思路：分别计算两条条件分支 $c_1, c_2$，再融合：

$$
c_{mix} = w_1 c_1 + w_2 c_2
$$

优点：

- 不一定需要改 token 内部表示
- 可以在现有接口上做增量改造

缺点：

- 仍需确认 model.get_learned_conditioning 接口与形状兼容
- 计算开销增大

---

## 6. Comparison: Current vs Symmetric Designs

| 维度 | 当前方案（非对称） | 对称方案（推荐方向） |
|---|---|---|
| 顺序敏感性 | 高（A+B 与 B+A 可能不同） | 低或无（可做到一致） |
| embedding 使用方式 | 仅主风格 embedding 主导 | 双 embedding 融合或双分支融合 |
| 实现复杂度 | 低 | 中到高 |
| 可解释性 | 中（图像/latent 对称，语义不对称） | 高（全链路一致融合） |
| 可控性 | 中 | 高（参数含义更统一） |
| 兼容现有代码 | 好 | 需要改造 |

---

## 7. Recommended Path for Final Report

建议在 final report 中给出分层结论：

1. 现象结论
- 双风格结果对顺序敏感，是当前实现的预期行为，而非随机 bug。

2. 机制结论
- 图像与 latent 融合是对称的；embedding conditioning 当前是非对称的。
- 非线性扩散过程会放大这一条件差异。

3. 工程建议
- 短期采用 Option A（标准化排序）快速实现顺序一致。
- 中长期采用 Option B 或 Option C 实现真正的对称语义融合。

4. 实验建议
- 用固定 seed、固定参数对比 A+B 与 B+A 的 CLIP score、LPIPS、风格分类器分数。
- 报告均值与方差，证明顺序敏感性被消除或显著降低。

---

## 8. One-Sentence Summary for Report

在当前 InST 双风格实现中，顺序差异主要来自 embedding conditioning 的非对称加载机制，而非噪声随机性；若要实现严格顺序无关，应将风格融合从图像/latent层扩展到 embedding 条件层并采用统一融合策略。
