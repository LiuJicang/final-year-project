# 📊 风格迁移评估系统完整说明

## 🎯 已创建的文件

### 核心评估代码

1. **evaluation/comprehensive_eval.py** (主评估脚本)
   - 包含 6 种评估指标：CLIP (内容相似度、风格相似度、文本相似度)、LPIPS、SSIM、PSNR
   - 支持批量评估 results 文件夹中的所有图像
   - 自动匹配内容图和风格图
   - 生成 CSV 评估报告

2. **scripts/run_evaluation.py** (快速运行脚本)
   - 简化的评估入口，无需输入参数
   - 自动使用默认路径（outputs, content_images, style_images）
   - 显示评估统计和最佳结果

3. **run_evaluation.bat** (Windows 批处理文件)
   - 一键运行评估
   - 自动激活 conda 环境
   - 适合 Windows 用户

### 文档

5. **evaluation/README.md** (完整使用文档)
   - 详细的指标说明
   - 多种使用方法
   - 文件命名规范
   - 评分标准
   - 常见问题解答

6. **evaluation/QUICKSTART.md** (快速启动指南)
   - 最简单的上手指南
   - 常见问题快速解决

---

## 🚀 快速开始（3 步）

### 步骤 1: 激活环境

```bash
conda activate ldm
```

### 步骤 2: 运行评估

```bash
# 方法 A: 使用快速脚本
python scripts/run_evaluation.py

# 方法 B: 使用批处理文件（Windows）
run_evaluation.bat

# 方法 C: 使用完整命令行
python evaluation/comprehensive_eval.py --results_dir outputs
```

---

## 📊 评估指标详解

### 1. CLIP Content Similarity（内容保持度）
- **作用**: 确保生成图保留了原始内容的主要特征
- **范围**: 0-1
- **标准**: >0.8 优秀，0.6-0.8 良好，<0.6 需改进
- **计算**: 使用 CLIP 模型计算生成图与内容图的语义相似度

### 2. CLIP Style Similarity（风格匹配度）
- **作用**: 衡量风格迁移的强度和准确性
- **范围**: 0-1
- **标准**: >0.7 优秀，0.5-0.7 良好，<0.5 需改进
- **计算**: 使用 CLIP 模型计算生成图与风格图的视觉相似度

### 3. CLIP Text Similarity（文本语义匹配）
- **作用**: 验证生成图是否符合预期的风格描述
- **范围**: 0-1
- **标准**: >0.25 优秀，0.20-0.25 良好，<0.20 需改进
- **计算**: 使用 CLIP 模型计算生成图与风格描述文本的相似度

### 4. LPIPS (Learned Perceptual Image Patch Similarity)
- **作用**: 基于深度学习的感知距离，更符合人类视觉
- **范围**: 0-1（越低越好）
- **标准**: <0.3 优秀，0.3-0.5 良好，>0.5 差异大
- **计算**: 使用预训练的 VGG16 网络计算感知损失

### 5. SSIM (Structural Similarity Index)
- **作用**: 从亮度、对比度、结构三方面评估相似度
- **范围**: 0-1（越高越好）
- **标准**: >0.9 优秀，0.7-0.9 良好，<0.7 差异大
- **计算**: 传统图像质量评估方法

### 6. PSNR (Peak Signal-to-Noise Ratio)
- **作用**: 像素级别的图像质量评估
- **范围**: 0-∞ dB（越高越好）
- **标准**: >30 dB 优秀，20-30 dB 良好，<20 dB 需改进
- **计算**: 基于均方误差（MSE）

---

## 📁 文件命名规范

### 生成图像命名格式

评估工具会自动解析文件名以匹配对应的内容图和风格图：

```
{content_name}_{style_name}_{date}_{time}.png
```

**示例**:
- `m3_vangogh_20260124_214837.png`
  - 内容图: m3.jpg（在 content_images/vangogh/ 或 content_images/modern/）
  - 风格图: vangogh.jpg（在 style_images/）

- `w1_modern_20260103_192831.png`
  - 内容图: w1.jpg
  - 风格图: modern.jpg

### 双风格混合

```
{content_name}_{style1}+{style2}_{date}_{time}.png
```

**示例**:
- `m3_modern+vangogh_20260131_165935.png`
  - 内容图: m3.jpg
  - 主风格图: modern.jpg

---

## 📂 文件夹结构

```
InST/
├── outputs/
│   └── results/                    # 生成图像（待评估）
│       ├── m3_vangogh_*.png
│       ├── w1_modern_*.png
│       └── ...
│
├── content_images/                 # 内容图像
│   ├── modern/
│   │   ├── m1.jpg
│   │   ├── m2.jpg
│   │   └── m3.jpg
│   ├── woman/
│   │   ├── w1.jpg
│   │   └── w2.jpg
│   └── ...
│
├── style_images/                   # 风格图像
│   ├── vangogh.jpg
│   ├── modern.jpg
│   ├── longhair.jpg
│   └── woman.jpg
│
├── evaluation/                     # 评估代码和结果
│   ├── comprehensive_eval.py       # 主评估脚本
│   ├── clip_eval.py               # 原有 CLIP 评估
│   ├── results_*.csv              # 评估结果（自动生成）
│   ├── README.md                  # 完整文档
│   └── QUICKSTART.md              # 快速指南
│
├── scripts/
│   ├── run_evaluation.py          # 快速运行脚本
│
└── run_evaluation.bat             # Windows 批处理文件
```

---

## 📈 输出示例

### 控制台输出

```
======================================================================
📊 开始批量评估
======================================================================

📁 找到 20 张生成图像
🔄 评估中: 100%|██████████████████████| 20/20 [00:15<00:00,  1.30it/s]

======================================================================
📈 评估统计
======================================================================

clip_content_sim    : 0.8095 ± 0.0453
clip_style_sim      : 0.8007 ± 0.0389
clip_text_sim       : 0.2567 ± 0.0234
lpips               : 0.3204 ± 0.0512
ssim                : 0.7918 ± 0.0389
psnr                : 25.45 ± 2.34

✅ 结果已保存到: evaluation/results_20260131_123456.csv

======================================================================
📋 前 5 条评估结果:
======================================================================

   generated_image            content_image  style_image  clip_content_sim  clip_style_sim  ...
0  m3_vangogh_20260124_*.png  m3.jpg        vangogh.jpg  0.8234            0.7891          ...
1  w1_modern_20260103_*.png   w1.jpg        modern.jpg   0.7956            0.8123          ...
...

======================================================================
🏆 最佳结果:
======================================================================

✅ 内容保持最佳: m3_vangogh_20260124_214837.png
   - CLIP Content Sim: 0.8234
✅ 风格匹配最佳: w1_modern_20260103_192831.png
   - CLIP Style Sim: 0.8123
✅ 感知质量最佳: lh2_longhair_20260103_195701.png
   - LPIPS: 0.2987

======================================================================
✅ 评估完成！
======================================================================
```

### CSV 文件内容

文件: `evaluation/results_20260131_123456.csv`

| generated_image | content_image | style_image | clip_content_sim | clip_style_sim | clip_text_sim | lpips | ssim | psnr |
|----------------|---------------|-------------|------------------|----------------|---------------|-------|------|------|
| m3_vangogh_*.png | m3.jpg | vangogh.jpg | 0.8234 | 0.7891 | 0.2456 | 0.3421 | 0.7823 | 24.56 |
| w1_modern_*.png | w1.jpg | modern.jpg | 0.7956 | 0.8123 | 0.2678 | 0.2987 | 0.8012 | 26.34 |
| ... | ... | ... | ... | ... | ... | ... | ... | ... |

---

## 🔧 Python API 使用

### 示例 1: 评估单张图像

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

# 打印结果
print(f"CLIP Content Similarity: {result['clip_content_sim']:.4f}")
print(f"CLIP Style Similarity: {result['clip_style_sim']:.4f}")
print(f"LPIPS: {result['lpips']:.4f}")
```

### 示例 2: 批量评估

```python
from evaluation.comprehensive_eval import ComprehensiveEvaluator

# 创建评估器
evaluator = ComprehensiveEvaluator(device='cuda')

# 自定义风格文本映射
style_mapping = {
    'vangogh': 'a painting in the style of Van Gogh with vibrant colors',
    'modern': 'a modern minimalist art piece',
}

# 批量评估
df = evaluator.batch_evaluate(
   results_dir='outputs',
    content_dir='content_images',
    style_dir='style_images',
    style_mapping=style_mapping,
    output_csv='evaluation/my_results.csv'
)

# 查看统计
print(df['clip_content_sim'].describe())
```


---

## ⚙️ 高级设置

### 自定义评估参数

编辑 `scripts/run_evaluation.py`：

```python
# 修改风格文本描述
style_mapping = {
    'vangogh': 'your custom Van Gogh description',
    'yourStyle': 'your custom style description',
}

# 修改默认路径
results_dir = "path/to/your/results"
content_dir = "path/to/your/content"
style_dir = "path/to/your/styles"
```

### 只评估特定指标

修改 `evaluation/comprehensive_eval.py` 中的 `evaluate_single_image` 方法，注释掉不需要的指标。

### 批量对比不同模型

```bash
# 评估模型 A
python evaluation/comprehensive_eval.py \
    --results_dir outputs/model_a \
    --output_csv evaluation/model_a_results.csv

# 评估模型 B
python evaluation/comprehensive_eval.py \
    --results_dir outputs/model_b \
    --output_csv evaluation/model_b_results.csv

# 使用 Python 或 Excel 对比两个 CSV 文件
```

---

## 🐛 常见问题

### Q1: "无法导入 CLIP 模块"

```bash
# 确保激活了正确的环境
conda activate ldm

# 检查 CLIP 是否安装
pip list | grep clip

# 如果未安装，重新安装
pip install -e src/clip
```

### Q2: 显存不足

```bash
# 使用 CPU
python evaluation/comprehensive_eval.py --device cpu

# 或减少批处理大小（修改代码中的 batch_size）
```

### Q3: 找不到内容图或风格图

1. 检查文件命名是否符合规范
2. 检查文件夹路径是否正确
3. 检查图像扩展名（支持 .jpg, .jpeg, .png）
4. 查看控制台警告信息

### Q4: scikit-image 导入失败

```bash
pip install scikit-image
```

这是可选的，只影响 SSIM 和 PSNR 评估。

### Q5: 评估速度太慢

- 使用 GPU (`--device cuda`)
- 减少评估图像数量
- 只计算关键指标（CLIP + LPIPS）

---

## 📚 参考文献

- **InST**: [Inversion-Based Style Transfer with Diffusion Models](https://arxiv.org/abs/2211.13203)
- **CLIP**: [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)
- **LPIPS**: [The Unreasonable Effectiveness of Deep Features as a Perceptual Metric](https://arxiv.org/abs/1801.03924)

---

## 💡 最佳实践

1. **首次运行前检查环境**: `conda activate ldm` 后执行 `python scripts/run_evaluation.py`
2. **使用 GPU 加速**: 评估速度提升 10-20 倍
3. **定期备份结果**: CSV 文件包含所有评估数据
4. **可视化分析**: 使用 Excel 或 Python 绘制图表
5. **批量对比**: 评估不同模型、不同参数的效果

---

## 📧 技术支持

如有问题或建议，请：
1. 查看 [evaluation/README.md](evaluation/README.md) 完整文档
2. 运行 `python scripts/run_evaluation.py` 查看依赖和路径报错信息
3. 提交 Issue 或 Pull Request

---

**祝评估愉快！🎨**
