"""
🎯 综合风格迁移效果评估工具
使用 CLIP, LPIPS, SSIM, PSNR 等指标自动评估生成图像质量

评估指标说明:
- CLIP Content Similarity: 内容保持度 (越高越好, 0-1)
- CLIP Style Similarity: 风格匹配度 (越高越好, 0-1)
- LPIPS: Learned Perceptual Image Patch Similarity (越低越好, 0-1)
- SSIM: Structural Similarity Index (越高越好, 0-1)
- PSNR: Peak Signal-to-Noise Ratio (越高越好, dB)
"""

import os
import sys
import glob
import torch
import numpy as np
from PIL import Image
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import argparse
import datetime

# 添加项目路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, 'src', 'clip'))

# 导入评估工具
try:
    import clip
except ImportError:
    print("❌ 错误: 无法导入 CLIP 模块")
    print("请确保：")
    print("  1. 已激活 ldm 环境: conda activate ldm")
    print("  2. CLIP 已安装: pip install -e src/clip")
    sys.exit(1)

from torchvision import transforms

try:
    from skimage.metrics import structural_similarity as ssim
    from skimage.metrics import peak_signal_noise_ratio as psnr
    SKIMAGE_AVAILABLE = True
except ImportError:
    print("⚠️ 警告: scikit-image 未安装，将跳过 SSIM 和 PSNR 评估")
    print("安装命令: pip install scikit-image")
    SKIMAGE_AVAILABLE = False

# 导入项目中的 LPIPS
try:
    from taming.modules.losses.lpips import LPIPS
except ImportError:
    print("⚠️ 警告: 无法导入 LPIPS 模块，将跳过 LPIPS 评估")
    LPIPS = None


class ComprehensiveEvaluator:
    """综合评估器：CLIP + LPIPS + SSIM + PSNR"""
    
    def __init__(self, device='cuda', clip_model='ViT-B/32'):
        self.device = device if torch.cuda.is_available() else 'cpu'
        print(f"🔧 使用设备: {self.device}")
        
        # 1. 初始化 CLIP
        print("📦 加载 CLIP 模型...")
        self.clip_model, clip_preprocess = clip.load(clip_model, device=self.device)
        self.clip_preprocess = transforms.Compose([
            transforms.Normalize(mean=[-1.0, -1.0, -1.0], std=[2.0, 2.0, 2.0]),
            clip_preprocess.transforms[0],
            clip_preprocess.transforms[1],
            clip_preprocess.transforms[4],
        ])
        
        # 2. 初始化 LPIPS
        if LPIPS is not None:
            print("📦 加载 LPIPS 模型...")
            self.lpips_model = LPIPS().to(self.device)
            self.lpips_model.eval()
        else:
            self.lpips_model = None
            print("⚠️ LPIPS 模型未加载")
        
        print("✅ 所有模型加载完成！\n")

    def _build_file_indices(self, content_dir, style_dir):
        """构建内容图与风格图索引，提升批量匹配成功率。"""
        content_by_name = {}
        style_by_name = {}

        if content_dir and os.path.exists(content_dir):
            for ext in ["*.png", "*.jpg", "*.jpeg"]:
                for path in glob.glob(os.path.join(content_dir, "**", ext), recursive=True):
                    stem = os.path.splitext(os.path.basename(path))[0].lower()
                    content_by_name.setdefault(stem, []).append(path)

        if style_dir and os.path.exists(style_dir):
            for ext in ["*.png", "*.jpg", "*.jpeg"]:
                for path in glob.glob(os.path.join(style_dir, ext)):
                    stem = os.path.splitext(os.path.basename(path))[0].lower()
                    style_by_name[stem] = path

        return content_by_name, style_by_name

    def _infer_names_from_filename(self, filename, content_by_name, style_by_name):
        """从多种命名风格中推断内容名与风格名。"""
        stem = os.path.splitext(filename)[0]
        tokens = [t for t in stem.split("_") if t]
        lower_tokens = [t.lower() for t in tokens]

        content_name = None
        style_name = None

        # 先找双风格 token，例如 modern+vangogh
        for token in lower_tokens:
            if "+" in token:
                parts = [p.strip() for p in token.split("+") if p.strip()]
                if parts and all(p in style_by_name for p in parts):
                    style_name = token
                    break

        # 再找单风格 token
        if style_name is None:
            for token in lower_tokens:
                if token in style_by_name:
                    style_name = token
                    break

        # 找内容 token
        for token in lower_tokens:
            if token in content_by_name:
                content_name = token
                break

        # 如果风格仍未知，且内容已命中，尝试用内容图所属子目录名作为风格
        if style_name is None and content_name is not None:
            for path in content_by_name.get(content_name, []):
                parent = os.path.basename(os.path.dirname(path)).lower()
                if parent in style_by_name:
                    style_name = parent
                    break

        return content_name, style_name

    def _resolve_content_path(self, content_name, style_name, content_by_name):
        """根据内容名和风格名，从索引中选择最合适的内容图。"""
        if not content_name:
            return None

        candidates = content_by_name.get(content_name.lower(), [])
        if not candidates:
            return None

        # 优先选与风格同名子目录内的内容图
        if style_name:
            style_key = style_name.split("+")[0].lower()
            for path in candidates:
                parent = os.path.basename(os.path.dirname(path)).lower()
                if parent == style_key:
                    return path

        return candidates[0]

    def _resolve_style_path(self, style_name, style_by_name):
        """根据风格名定位风格图。双风格默认取第一个风格用于评估。"""
        if not style_name:
            return None

        style_key = style_name.lower().split("+")[0]
        return style_by_name.get(style_key)
    
    # ==================== 图像加载 ====================
    
    def load_image_as_tensor(self, image_path, size=512):
        """加载图像并转换为 tensor [-1, 1]"""
        image = Image.open(image_path).convert('RGB')
        image = image.resize((size, size), Image.LANCZOS)
        image = np.array(image).astype(np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
        image = image * 2.0 - 1.0  # [0, 1] -> [-1, 1]
        return image.to(self.device)
    
    def load_image_as_numpy(self, image_path, size=512):
        """加载图像并转换为 numpy [0, 1]"""
        image = Image.open(image_path).convert('RGB')
        image = image.resize((size, size), Image.LANCZOS)
        image = np.array(image).astype(np.float32) / 255.0
        return image
    
    # ==================== CLIP 评估 ====================
    
    @torch.no_grad()
    def clip_image_similarity(self, img1_tensor, img2_tensor):
        """计算两个图像的 CLIP 相似度"""
        # 预处理
        img1 = self.clip_preprocess(img1_tensor)
        img2 = self.clip_preprocess(img2_tensor)
        
        # 编码
        img1_features = self.clip_model.encode_image(img1)
        img2_features = self.clip_model.encode_image(img2)
        
        # 归一化
        img1_features = img1_features / img1_features.norm(dim=-1, keepdim=True)
        img2_features = img2_features / img2_features.norm(dim=-1, keepdim=True)
        
        # 余弦相似度
        similarity = (img1_features @ img2_features.T).item()
        return similarity
    
    @torch.no_grad()
    def clip_text_similarity(self, image_tensor, text_prompt):
        """计算图像与文本的 CLIP 相似度"""
        # 编码图像
        img = self.clip_preprocess(image_tensor)
        img_features = self.clip_model.encode_image(img)
        img_features = img_features / img_features.norm(dim=-1, keepdim=True)
        
        # 编码文本
        text_tokens = clip.tokenize([text_prompt]).to(self.device)
        text_features = self.clip_model.encode_text(text_tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        # 余弦相似度
        similarity = (img_features @ text_features.T).item()
        return similarity
    
    # ==================== LPIPS 评估 ====================
    
    @torch.no_grad()
    def calculate_lpips(self, img1_tensor, img2_tensor):
        """计算 LPIPS 感知距离"""
        if self.lpips_model is None:
            return None
        
        # LPIPS 模型期望输入 [-1, 1]
        lpips_value = self.lpips_model(img1_tensor, img2_tensor)
        return lpips_value.item()
    
    # ==================== SSIM & PSNR ====================
    
    def calculate_ssim(self, img1_numpy, img2_numpy):
        """计算 SSIM"""
        if not SKIMAGE_AVAILABLE:
            return None
        # img: [H, W, C], range [0, 1]
        ssim_value = ssim(
            img1_numpy, img2_numpy,
            multichannel=True, channel_axis=2,
            data_range=1.0
        )
        return ssim_value
    
    def calculate_psnr(self, img1_numpy, img2_numpy):
        """计算 PSNR"""
        if not SKIMAGE_AVAILABLE:
            return None
        # img: [H, W, C], range [0, 1]
        psnr_value = psnr(img1_numpy, img2_numpy, data_range=1.0)
        return psnr_value
    
    # ==================== 批量评估 ====================
    
    def evaluate_single_image(self, generated_path, content_path, style_path, style_text=None):
        """
        评估单张生成图像
        
        Args:
            generated_path: 生成图像路径
            content_path: 内容图像路径
            style_path: 风格图像路径
            style_text: 风格描述文本（可选）
        
        Returns:
            dict: 包含所有评估指标的字典
        """
        results = {
            'generated_image': os.path.basename(generated_path),
            'content_image': os.path.basename(content_path) if content_path else 'N/A',
            'style_image': os.path.basename(style_path) if style_path else 'N/A',
        }
        
        # 加载图像
        gen_tensor = self.load_image_as_tensor(generated_path)
        gen_numpy = self.load_image_as_numpy(generated_path)
        
        # === CLIP 内容相似度 ===
        if content_path and os.path.exists(content_path):
            content_tensor = self.load_image_as_tensor(content_path)
            content_numpy = self.load_image_as_numpy(content_path)
            
            results['clip_content_sim'] = self.clip_image_similarity(gen_tensor, content_tensor)
            
            # LPIPS
            if self.lpips_model is not None:
                results['lpips'] = self.calculate_lpips(gen_tensor, content_tensor)
            
            # SSIM & PSNR
            results['ssim'] = self.calculate_ssim(gen_numpy, content_numpy)
            results['psnr'] = self.calculate_psnr(gen_numpy, content_numpy)
        else:
            results['clip_content_sim'] = None
            results['lpips'] = None
            results['ssim'] = None
            results['psnr'] = None
        
        # === CLIP 风格相似度 ===
        if style_path and os.path.exists(style_path):
            style_tensor = self.load_image_as_tensor(style_path)
            results['clip_style_sim'] = self.clip_image_similarity(gen_tensor, style_tensor)
        else:
            results['clip_style_sim'] = None
        
        # === CLIP 文本相似度 ===
        if style_text:
            results['clip_text_sim'] = self.clip_text_similarity(gen_tensor, style_text)
        else:
            results['clip_text_sim'] = None
        
        return results
    
    def batch_evaluate(self, results_dir, content_dir=None, style_dir=None, 
                      style_mapping=None, output_csv=None):
        """
        批量评估 results 文件夹中的所有图像
        
        Args:
            results_dir: 生成图像文件夹路径
            content_dir: 内容图像文件夹路径
            style_dir: 风格图像文件夹路径
            style_mapping: 风格名称到文本描述的映射字典
            output_csv: 输出 CSV 文件路径
        
        Returns:
            DataFrame: 评估结果表格
        """
        print(f"\n{'='*70}")
        print(f"📊 开始批量评估")
        print(f"{'='*70}\n")
        
        # 递归获取 outputs 下所有图像
        image_extensions = ['*.png', '*.jpg', '*.jpeg']
        generated_images = []
        for ext in image_extensions:
            generated_images.extend(glob.glob(os.path.join(results_dir, '**', ext), recursive=True))
        
        if not generated_images:
            print(f"❌ 在 {results_dir} 中未找到图像文件")
            return None
        
        print(f"📁 找到 {len(generated_images)} 张生成图像")
        
        # 预构建索引，避免逐图遍历目录
        content_by_name, style_by_name = self._build_file_indices(content_dir, style_dir)

        # 初始化结果列表
        all_results = []
        
        # 遍历每张生成图像
        for gen_path in tqdm(generated_images, desc="🔄 评估中"):
            try:
                filename = os.path.basename(gen_path)
                content_name, style_name = self._infer_names_from_filename(
                    filename, content_by_name, style_by_name
                )

                # 查找对应的内容图像和风格图像
                content_path = self._resolve_content_path(content_name, style_name, content_by_name)
                style_path = self._resolve_style_path(style_name, style_by_name)
                
                # 获取风格文本描述
                style_text = None
                if style_mapping and style_name:
                    style_key = style_name.split('+')[0].lower()
                    if style_key in style_mapping:
                        style_text = style_mapping[style_key]
                
                # 评估单张图像
                result = self.evaluate_single_image(
                    gen_path, content_path, style_path, style_text
                )
                
                all_results.append(result)
                
            except Exception as e:
                print(f"\n⚠️ 评估 {filename} 时出错: {str(e)}")
                continue
        
        # 转换为 DataFrame
        df = pd.DataFrame(all_results)
        
        # 计算统计信息
        print(f"\n{'='*70}")
        print(f"📈 评估统计")
        print(f"{'='*70}\n")
        
        # 显示均值
        numeric_cols = ['clip_content_sim', 'clip_style_sim', 'clip_text_sim', 
                       'lpips', 'ssim', 'psnr']
        for col in numeric_cols:
            if col in df.columns and df[col].notna().any():
                mean_val = df[col].mean()
                std_val = df[col].std(ddof=0)
                print(f"{col:20s}: {mean_val:.4f} ± {std_val:.4f}")
        
        # 保存为 CSV
        if output_csv:
            df.to_csv(output_csv, index=False)
            print(f"\n✅ 结果已保存到: {output_csv}")
        
        return df
    
    # 旧的 _parse_filename / _find_content_image / _find_style_image
    # 已被索引式解析逻辑替代。
    
def main():
    parser = argparse.ArgumentParser(description='综合评估风格迁移效果')
    parser.add_argument('--results_dir', type=str, default='outputs',
                       help='生成图像文件夹路径（将递归遍历其下所有子目录）')
    parser.add_argument('--content_dir', type=str, default='content_images',
                       help='内容图像文件夹路径')
    parser.add_argument('--style_dir', type=str, default='style_images',
                       help='风格图像文件夹路径')
    parser.add_argument('--output_csv', type=str, default=None,
                       help='输出 CSV 文件路径')
    parser.add_argument('--device', type=str, default='cuda',
                       help='计算设备 (cuda/cpu)')
    
    args = parser.parse_args()
    
    # 生成默认输出文件名
    if args.output_csv is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output_csv = f"evaluation/results_{timestamp}.csv"
    
    # 创建评估器
    evaluator = ComprehensiveEvaluator(device=args.device)
    
    # 定义风格文本映射
    style_mapping = {
        'vangogh': 'a painting in the style of Van Gogh',
        'modern': 'a modern art painting',
        'longhair': 'a portrait with long hair',
        'woman': 'a portrait of a woman',
    }
    
    # 批量评估
    df = evaluator.batch_evaluate(
        results_dir=args.results_dir,
        content_dir=args.content_dir,
        style_dir=args.style_dir,
        style_mapping=style_mapping,
        output_csv=args.output_csv
    )
    
    print(f"\n{'='*70}")
    print(f"✅ 评估完成！")
    print(f"{'='*70}\n")


if __name__ == '__main__':
    main()
