# InST 多风格评估报告（2026-04-07）

## 数据来源
- 评估结果文件: evaluation/results_20260407_171445.csv
- 样本总数: 50 张
- 评估指标: CLIP Content Similarity, CLIP Style Similarity, LPIPS, SSIM, PSNR, CLIP Text Similarity

## 指标含义与解读

### 1. CLIP Content Similarity（clip_content_sim）
- 含义: 生成图与内容图在语义空间的相似度，衡量内容是否保留。
- 方向: 越高越好。
- 关注点: 主体结构、场景语义是否仍与原图一致。

### 2. CLIP Style Similarity（clip_style_sim）
- 含义: 生成图与目标风格图的语义/视觉风格接近程度。
- 方向: 越高越好。
- 关注点: 颜色倾向、笔触风格、艺术语义是否贴近目标风格。

### 3. LPIPS（lpips）
- 含义: 感知差异指标（深度特征空间距离），更接近人眼感知差异。
- 方向: 越低越好。
- 关注点: 过强风格导致的内容失真会使 LPIPS 变高。

### 4. SSIM（ssim）
- 含义: 结构相似度，衡量亮度/对比度/结构一致性。
- 方向: 越高越好。
- 关注点: 轮廓和局部结构是否被破坏。

### 5. PSNR（psnr）
- 含义: 像素级保真度（信噪比）。
- 方向: 越高越好。
- 关注点: 像素误差大小，通常与“还原内容”强相关。

### 6. CLIP Text Similarity（clip_text_sim）
- 含义: 生成图与文本提示的语义一致程度。
- 方向: 越高越好。
- 备注: Picasso/ink 这类风格在当前配置里部分样本为空，是因为对应 style_mapping 文本提示未配置，不影响其他指标比较。

---

## 评价方法（用于选“最优参数”）

为避免单一指标偏置，本报告使用“综合评分”进行最优筛选：
- 正向指标归一化后求均值: clip_content_sim, clip_style_sim, ssim, psnr
- 逆向指标归一化后求均值: lpips（取反）
- 得到综合分 `composite_score`，用于按图片/按风格类别选择最优配置。

> 说明: 该综合分适用于“通用平衡场景”；如果你更重“风格强度”或“内容保真”，可使用单指标优先策略。

---

## 全局最优样本

- 最优图片: `lh3_longhair_str0.60_steps50_seed50_20260406_184001.png`
- 风格占比: `longhair:1.00`
- 强度: `0.60`
- 步数: `50`
- 种子: `50`
- 综合评分: `0.7313`

---

## 按图片（内容图）分析最优参数

| 内容图 | 最优图片 | 最优风格占比 | 最优强度 | 最优步数 | 最优种子 | 综合评分 |
|---|---|---|---:|---:|---:|---:|
| i1.jpg | i1_ink_str0.40_steps50_seed42_20260406_031913.png | ink:1.00 | 0.40 | 50 | 42 | 0.7057 |
| lh1.jpg | lh1_longhair_str0.60_steps50_seed50_20260406_182840.png | longhair:1.00 | 0.60 | 50 | 50 | 0.5844 |
| lh2.jpg | lh2_longhair_str0.60_steps50_seed50_20260406_183424.png | longhair:1.00 | 0.60 | 50 | 50 | 0.7284 |
| lh3.jpg | lh3_longhair_str0.60_steps50_seed50_20260406_184001.png | longhair:1.00 | 0.60 | 50 | 50 | 0.7313 |
| lh4.jpg | lh4_longhair_str0.60_steps50_seed50_20260406_184602.png | longhair:1.00 | 0.60 | 50 | 50 | 0.7276 |
| m1.jpg | m1_modern_str0.60_steps50_seed50_20260406_184513.png | modern:1.00 | 0.60 | 50 | 50 | 0.3720 |
| m2.jpg | m2_modern_str0.60_steps50_seed50_20260406_184808.png | modern:1.00 | 0.60 | 50 | 50 | 0.4563 |
| m3.jpg | m3_modern(0.30)_vangogh(0.70)_str0.50_steps50_seed50_20260406_185957.png | modern:0.30 + vangogh:0.70 | 0.50 | 50 | 50 | 0.6398 |
| m4.jpg | m4_modern_str0.60_steps50_seed50_20260406_185442.png | modern:1.00 | 0.60 | 50 | 50 | 0.6465 |
| w1.jpeg | w1_woman_str0.70_steps50_seed50_20260406_185229.png | woman:1.00 | 0.70 | 50 | 50 | 0.7180 |
| w2.jpeg | w2_woman_str0.60_steps50_seed50_20260406_185806.png | woman:1.00 | 0.60 | 50 | 50 | 0.4097 |
| w3.jpg | w3_woman_str0.60_steps50_seed50_20260406_190442.png | woman:1.00 | 0.60 | 50 | 50 | 0.3878 |
| w4.jpg | w4_woman_str0.60_steps50_seed50_20260406_191752.png | woman:1.00 | 0.60 | 50 | 50 | 0.4914 |

### 图片维度结论
- `m3` 是唯一存在大量混合风格实验的内容图。
- 除 `i1` 与 `w1` 外，大部分内容图最优解集中在 `strength=0.60, steps=50, seed=50`。
- `i1` 更偏保真，最优强度落在 `0.40`。
- `w1` 更吃风格效果，最优强度为 `0.70`。

---

## 按风格种类分析最优参数

> 这里“风格种类”按 style_image 聚合（ink / longhair / modern / vangogh / woman / Picasso）。

| 风格种类 | 最优图片 | 最优风格占比 | 最优强度 | 最优步数 | 最优种子 | 综合评分 |
|---|---|---|---:|---:|---:|---:|
| ink.jpg | i1_ink_str0.40_steps50_seed42_20260406_031913.png | ink:1.00 | 0.40 | 50 | 42 | 0.7057 |
| longhair.jpg | lh3_longhair_str0.60_steps50_seed50_20260406_184001.png | longhair:1.00 | 0.60 | 50 | 50 | 0.7313 |
| modern.jpg | m4_modern_str0.60_steps50_seed50_20260406_185442.png | modern:1.00 | 0.60 | 50 | 50 | 0.6465 |
| vangogh.jpg | m3_vangogh_str0.50_steps50_seed42_20260406_193405.png | vangogh:1.00 | 0.50 | 50 | 42 | 0.4700 |
| woman.png | w1_woman_str0.70_steps50_seed50_20260406_185229.png | woman:1.00 | 0.70 | 50 | 50 | 0.7180 |
| Picasso.jpg | w4_Picasso_str0.70_steps50_seed42_20260407_165156.png | Picasso:1.00 | 0.70 | 50 | 42 | 0.4810 |

### 风格维度结论
- `longhair` 与 `woman` 风格总体表现最好。
- `vangogh` 与 `Picasso` 在当前内容/参数设置下综合分偏低，建议后续针对这两类风格单独调参。

---

## m3 混合风格专项：最优风格占比

对 `m3.jpg` 的混合实验按“风格占比”求平均综合分，排名如下（高 -> 低）：

1. `modern:0.40 + vangogh:0.60`
2. `modern:0.50 + vangogh:0.50`
3. `modern:1.00`
4. `modern:0.30 + vangogh:0.70`
5. `vangogh:0.30 + modern:0.70`
6. `vangogh:1.00`
7. `vangogh:0.50 + modern:0.50`
8. `vangogh:0.60 + modern:0.40`
9. `vangogh:0.40 + modern:0.60`
10. `vangogh:0.70 + modern:0.30`

### 解读
- 对 `m3` 来说，“以 `modern` 为主导”的混合更稳。
- 最优区间落在 `modern 0.4~0.5 + vangogh 0.6~0.5`。
- 当 `vangogh` 主导占比过高（>=0.6）时，综合分明显下降。

---

## 参数分布建议（基于 Top 20% 样本）

Top 20% 样本参数分布：
- 强度: `0.4 (2次), 0.5 (3次), 0.6 (4次), 0.7 (1次)`
- 步数: `50 (10次)`
- 种子: `42 (3次), 50 (7次)`

### 推荐默认配置
- 步数: `50`（当前数据中稳定有效）
- 种子: `50`（命中高分样本更多）
- 强度:
  - 保内容优先: `0.4~0.5`
  - 风格优先: `0.6~0.7`
  - 综合平衡默认: `0.6`

---

## 可执行调参建议

1. `m3` 混合风格继续围绕 `modern:0.4~0.5` 主导区间细化（步长 0.05）。
2. 对 `vangogh` 和 `Picasso` 单独做强度网格：`0.45, 0.50, 0.55, 0.60`，固定 `steps=50`，种子先用 `50`。
3. 若强调风格一致性，可提升强度；若强调人物/结构保真，优先降强度并参考 LPIPS + SSIM。
4. 下一轮建议补齐 `clip_text_sim` 的风格映射（如 `ink`, `Picasso`），让文本一致性可直接参与优化。

---

## 附件
- 原始评估结果: evaluation/results_20260407_171445.csv
- 本次解析中间表: evaluation/_analysis_temp.csv
