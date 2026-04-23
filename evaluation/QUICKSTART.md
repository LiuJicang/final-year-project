# 评估工具快速启动指南

## ⚠️ 重要提示

使用评估工具前，请确保已激活正确的 conda 环境！

## 🚀 快速开始

### 1. 激活环境

```bash
conda activate ldm
```

### 2. 安装可选依赖（用于 SSIM/PSNR）

```bash
pip install scikit-image
```

### 3. 运行评估

```bash
python scripts/run_evaluation.py
```

## 📋 常见问题

### Q: 提示 "无法导入 CLIP 模块"

**A**: 确保已激活 ldm 环境:
```bash
conda activate ldm
pip install -e src/clip
```

### Q: 提示 "scikit-image 未安装"

**A**: 这是可选的，不影响 CLIP、LPIPS 评估，只影响 SSIM 和 PSNR:
```bash
pip install scikit-image
```

### Q: 显存不足

**A**: 修改批处理大小或使用 CPU:
```bash
python evaluation/comprehensive_eval.py --device cpu
```

## 🎯 完整命令行选项

```bash
python evaluation/comprehensive_eval.py \
    --results_dir outputs \
    --content_dir content_images \
    --style_dir style_images \
    --output_csv evaluation/my_results.csv \
    --device cuda
```

## 📊 输出示例

```
🎨 InST 风格迁移效果评估工具
======================================================================

🔧 初始化评估器...
📦 加载 CLIP 模型...
📦 加载 LPIPS 模型...
✅ 所有模型加载完成！

======================================================================
📊 开始批量评估
======================================================================

📁 找到 20 张生成图像
🔄 评估中: 100%|████████████████████| 20/20 [00:15<00:00,  1.30it/s]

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
✅ 评估完成！
======================================================================
```
