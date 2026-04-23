"""
🚀 快速运行评估脚本
自动评估 outputs 中的所有生成图像（递归遍历）
"""

import os
import sys

# 添加项目路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.comprehensive_eval import ComprehensiveEvaluator
import datetime


def main():
    # Windows 控制台默认编码可能导致中文乱码。
    if os.name == "nt":
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    print("=" * 70)
    print("🎨 InST 风格迁移效果评估工具")
    print("=" * 70)
    print()
    
    # 配置路径
    results_dir = "outputs"
    content_dir = "content_images"
    style_dir = "style_images"
    
    # 检查文件夹是否存在
    if not os.path.exists(results_dir):
        print(f"❌ 错误: 找不到文件夹 {results_dir}")
        return
    
    # 创建输出文件名
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_csv = f"evaluation/results_{timestamp}.csv"
    
    # 创建评估器
    print("🔧 初始化评估器...\n")
    evaluator = ComprehensiveEvaluator(device='cuda')
    
    # 定义风格文本映射（根据你的实际风格调整）
    style_mapping = {
        'vangogh': 'a painting in the style of Van Gogh with vibrant colors and expressive brushstrokes',
        'modern': 'a modern art painting with abstract elements',
        'longhair': 'a portrait with long flowing hair',
        'woman': 'a portrait of a woman with elegant features',
    }
    
    # 批量评估
    df = evaluator.batch_evaluate(
        results_dir=results_dir,
        content_dir=content_dir,
        style_dir=style_dir,
        style_mapping=style_mapping,
        output_csv=output_csv
    )
    
    if df is not None:
        # 显示前 5 条结果
        print(f"\n{'='*70}")
        print("📋 前 5 条评估结果:")
        print(f"{'='*70}\n")
        print(df.head().to_string())
        
        # 显示最佳结果
        print(f"\n{'='*70}")
        print("🏆 最佳结果:")
        print(f"{'='*70}\n")
        
        if 'clip_content_sim' in df.columns and df['clip_content_sim'].notna().any():
            best_content = df.loc[df['clip_content_sim'].idxmax()]
            print(f"✅ 内容保持最佳: {best_content['generated_image']}")
            print(f"   - CLIP Content Sim: {best_content['clip_content_sim']:.4f}")
        
        if 'clip_style_sim' in df.columns and df['clip_style_sim'].notna().any():
            best_style = df.loc[df['clip_style_sim'].idxmax()]
            print(f"✅ 风格匹配最佳: {best_style['generated_image']}")
            print(f"   - CLIP Style Sim: {best_style['clip_style_sim']:.4f}")
        
        if 'lpips' in df.columns and df['lpips'].notna().any():
            best_lpips = df.loc[df['lpips'].idxmin()]
            print(f"✅ 感知质量最佳: {best_lpips['generated_image']}")
            print(f"   - LPIPS: {best_lpips['lpips']:.4f}")
    
    print(f"\n{'='*70}")
    print("✅ 评估完成！")
    print(f"📊 详细结果已保存到: {output_csv}")
    print(f"{'='*70}\n")


if __name__ == '__main__':
    main()
