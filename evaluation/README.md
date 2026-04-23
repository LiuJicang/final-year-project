# 🎯 风格迁移效果评估工具使用指南

## 📚 评估指标说明

本工具提供 **6 种评估指标**，从不同维度评估风格迁移效果：

### 1. **CLIP Content Similarity (内容保持度)**
- **范围**: 0-1，越高越好
- **含义**: 生成图像与原始内容图像的语义相似度
- **评判**: > 0.8 优秀，0.6-0.8 良好，< 0.6 需要改进
- **用途**: 确保风格迁移后保留了原始内容的主要特征

### 2. **CLIP Style Similarity (风格匹配度)**
- **范围**: 0-1，越高越好
- **含义**: 生成图像与目标风格图像的视觉风格相似度
- **评判**: > 0.7 优秀，0.5-0.7 良好，< 0.5 需要改进
- **用途**: 衡量风格迁移的强度和准确性

### 3. **CLIP Text Similarity (文本语义匹配)**
- **范围**: 0-1，越高越好
- **含义**: 生成图像与风格描述文本的语义相似度
- **评判**: > 0.25 优秀，0.20-0.25 良好，< 0.20 需要改进
- **用途**: 验证生成图像是否符合预期的风格描述

### 4. **LPIPS (感知相似度)**
- **范围**: 0-1，越低越好
- **含义**: 基于深度学习的感知距离，衡量人眼感知的差异
- **评判**: < 0.3 优秀，0.3-0.5 良好，> 0.5 差异较大
- **用途**: 比传统指标更符合人类视觉感知

### 5. **SSIM (结构相似度)**
- **范围**: 0-1，越高越好
- **含义**: 从亮度、对比度、结构三方面衡量图像相似度
- **评判**: > 0.9 优秀，0.7-0.9 良好，< 0.7 差异较大
- **用途**: 评估内容结构是否保持完整

### 6. **PSNR (峰值信噪比)**
- **范围**: 0-∞ dB，越高越好
- **含义**: 基于像素级别的图像质量评估
- **评判**: > 30 dB 优秀，20-30 dB 良好，< 20 dB 需要改进
- **用途**: 传统的像素级质量指标

---

## 🚀 使用方法

### 方法 1: 快速评估（推荐）

最简单的方式，自动评估 `outputs` 文件夹中的所有图像：

```bash
# 激活环境
conda activate ldm

# 运行评估
python scripts/run_evaluation.py
```

**输出内容**:
- 每张图像的所有评估指标
- 统计平均值和标准差
- 最佳结果排名
- 保存详细 CSV 报告到 `evaluation/results_TIMESTAMP.csv`

---

### 方法 2: 命令行完整模式

提供更多自定义选项：

```bash
python evaluation/comprehensive_eval.py \
    --results_dir outputs \
    --content_dir content_images \
    --style_dir style_images \
    --output_csv evaluation/my_results.csv \
    --device cuda
```

**参数说明**:
- `--results_dir`: 生成图像文件夹路径（默认: `outputs`，递归遍历子目录）
- `--content_dir`: 内容图像文件夹路径（默认: `content_images`）
- `--style_dir`: 风格图像文件夹路径（默认: `style_images`）
- `--output_csv`: 输出 CSV 文件路径（默认: 自动生成时间戳文件名）
- `--device`: 计算设备，`cuda` 或 `cpu`（默认: `cuda`）

---

### 方法 3: Python 代码调用

在你的 Python 脚本中直接使用：

```python
from evaluation.comprehensive_eval import ComprehensiveEvaluator

# 创建评估器
evaluator = ComprehensiveEvaluator(device='cuda')

# 评估单张图像
result = evaluator.evaluate_single_image(
    generated_path='outputs/m3/m3_vangogh_20260124_214837.png',
    content_path='content_images/modern/m3.jpg',
    style_path='style_images/vangogh.jpg',
    style_text='a painting in the style of Van Gogh'
)

print(f"CLIP Content Similarity: {result['clip_content_sim']:.4f}")
print(f"CLIP Style Similarity: {result['clip_style_sim']:.4f}")
print(f"LPIPS: {result['lpips']:.4f}")

# 批量评估
df = evaluator.batch_evaluate(
    results_dir='outputs',
    content_dir='content_images',
    style_dir='style_images',
    output_csv='evaluation/my_results.csv'
)
```

---

## 📁 文件命名规范

为了让评估工具自动识别内容图和风格图，请遵循以下命名规范：

### 生成图像命名格式
```
{content_name}_{style_name}_{date}_{time}.png
```

**示例**:
- `m3_vangogh_20260124_214837.png` → 内容图: m3, 风格: vangogh
- `w1_modern_20260103_192831.png` → 内容图: w1, 风格: modern
- `lh2_longhair_20260103_195701.png` → 内容图: lh2, 风格: longhair

### 双风格混合命名
```
{content_name}_{style1}+{style2}_{date}_{time}.png
```

**示例**:
- `m3_modern+vangogh_20260131_165935.png` → 混合 modern 和 vangogh 风格

### 文件夹结构
```
InST/
├── outputs/
│   └── results/              # 生成图像
│       ├── m3_vangogh_*.png
│       └── w1_modern_*.png
├── content_images/           # 内容图像
│   ├── modern/
│   │   ├── m1.jpg
│   │   ├── m2.jpg
│   │   └── m3.jpg
│   ├── woman/
│   │   ├── w1.jpg
│   │   └── w2.jpg
│   └── ...
├── style_images/             # 风格图像
│   ├── vangogh.jpg
│   ├── modern.jpg
│   ├── longhair.jpg
│   └── woman.jpg
└── evaluation/
    └── results_*.csv         # 评估结果
```

---

## 📊 评估结果示例

运行后会生成类似下面的 CSV 文件：

| generated_image | content_image | style_image | clip_content_sim | clip_style_sim | clip_text_sim | lpips | ssim | psnr |
|----------------|---------------|-------------|------------------|----------------|---------------|-------|------|------|
| m3_vangogh_*.png | m3.jpg | vangogh.jpg | 0.8234 | 0.7891 | 0.2456 | 0.3421 | 0.7823 | 24.56 |
| w1_modern_*.png | w1.jpg | modern.jpg | 0.7956 | 0.8123 | 0.2678 | 0.2987 | 0.8012 | 26.34 |

**统计信息**:
```
📈 评估统计
======================================================================

clip_content_sim    : 0.8095 ± 0.0453
clip_style_sim      : 0.8007 ± 0.0389
clip_text_sim       : 0.2567 ± 0.0234
lpips               : 0.3204 ± 0.0512
ssim                : 0.7918 ± 0.0389
psnr                : 25.45 ± 2.34
```

---

## 🏆 评分标准参考

### 优秀风格迁移 (Excellent)
- CLIP Content Sim > 0.80
- CLIP Style Sim > 0.75
- LPIPS < 0.30
- SSIM > 0.75

### 良好风格迁移 (Good)
- CLIP Content Sim > 0.70
- CLIP Style Sim > 0.65
- LPIPS < 0.40
- SSIM > 0.65

### 需要改进 (Needs Improvement)
- CLIP Content Sim < 0.60
- CLIP Style Sim < 0.55
- LPIPS > 0.50
- SSIM < 0.60

---

## 🔧 常见问题

### Q1: 显存不足怎么办？
**A**: 修改评估脚本中的 `batch_size` 参数，或者使用 CPU:
```bash
python scripts/run_evaluation.py --device cpu
```

### Q2: LPIPS 模块导入失败？
**A**: 确保已安装项目依赖，检查 `ldm/modules/losses/lpips.py` 是否存在。如果缺失，可以单独跳过 LPIPS 评估。

### Q3: 找不到内容图或风格图？
**A**: 检查：
1. 文件命名是否符合规范
2. `content_images` 和 `style_images` 文件夹是否存在
3. 图像扩展名是否为 `.jpg`, `.jpeg` 或 `.png`

### Q4: 评估速度太慢？
**A**: 
- 使用 GPU (`--device cuda`)
- 减少评估的图像数量
- 只计算关键指标（修改代码跳过 SSIM/PSNR）

### Q5: 支持 FID 吗？
**A**: 当前版本已移除 FID，仅保留 CLIP/LPIPS/SSIM/PSNR 等指标。

---

## 📈 进阶使用

### 自定义风格文本描述

编辑评估脚本中的 `style_mapping` 字典：

```python
style_mapping = {
    'vangogh': 'a painting in the style of Van Gogh with vibrant colors',
    'modern': 'a modern minimalist art piece',
    'yourStyle': 'your custom style description',
}
```

### 批量对比不同模型

```python
# 评估模型 A
df_a = evaluator.batch_evaluate(
    results_dir='outputs/model_a',
    output_csv='evaluation/model_a_results.csv'
)

# 评估模型 B
df_b = evaluator.batch_evaluate(
    results_dir='outputs/model_b',
    output_csv='evaluation/model_b_results.csv'
)

# 对比平均指标
print("Model A CLIP Content:", df_a['clip_content_sim'].mean())
print("Model B CLIP Content:", df_b['clip_content_sim'].mean())
```

---

## 📖 参考文献

- **CLIP**: [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)
- **LPIPS**: [The Unreasonable Effectiveness of Deep Features as a Perceptual Metric](https://arxiv.org/abs/1801.03924)
- **InST**: [Inversion-Based Style Transfer with Diffusion Models](https://arxiv.org/abs/2211.13203)

---

## 💡 提示

1. **首次运行较慢**: 需要下载 CLIP 与 LPIPS 相关预训练模型
2. **建议使用 GPU**: 评估速度提升 10-20 倍
3. **定期备份结果**: CSV 文件包含所有评估数据，便于后续分析
4. **可视化结果**: 可以使用 Excel、Python (matplotlib/seaborn) 绘制图表

---

## 📧 反馈与支持

如有问题或建议，请提交 Issue 或 Pull Request！
