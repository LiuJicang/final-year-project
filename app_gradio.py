"""
🎨 InST Style Transfer - Gradio Web Interface
基于扩散模型的艺术风格迁移 Web 应用
"""

import gradio as gr
import argparse
import os
import sys
import glob
import re
import torch
import socket
import threading
import numpy as np
from PIL import Image
from pathlib import Path
import datetime

# 导入 InST 相关模块
import PIL
import torch.nn as nn
from omegaconf import OmegaConf
from tqdm import tqdm, trange
from itertools import islice
from einops import rearrange, repeat
from torchvision.utils import make_grid
from torch import autocast
from contextlib import nullcontext
import time
from pytorch_lightning import seed_everything

sys.path.append(os.path.dirname(sys.path[0]))
from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddim import DDIMSampler

# ==================== 全局变量 ====================
BASE_DIR = Path(__file__).resolve().parent

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
model = None
sampler = None
current_style = None
model_init_lock = threading.Lock()
generation_lock = threading.Lock()
queue_state_lock = threading.Lock()
waiting_sessions = []
active_session = None
model_state_lock = threading.Lock()
model_state = "not_initialized"
model_status_text = "⚠️ 模型未初始化（服务启动后将自动初始化）"

APP_CONFIG = {
    "config_path": "configs/stable-diffusion/v1-inference.yaml",
    "ckpt_path": "models/sd/sd-v1-4.ckpt",
    "embeddings_dir": "embeddings",
    "style_images_dir": "style_images",
    "content_images_dir": "content_images",
    "output_dir": "outputs",
    "temp_dir": "temp",
}

# 风格选项到 embedding 文件的映射（如 modern_5000 -> /.../modern_5000_embeddings.pt）
EMBEDDING_OPTION_MAP = {}


def set_model_status(state, message):
    """线程安全地更新模型状态与展示文案。"""
    global model_state, model_status_text
    with model_state_lock:
        model_state = state
        model_status_text = message


def get_model_status():
    """线程安全地获取当前模型状态文案。"""
    with model_state_lock:
        return model_status_text


def update_progress(progress, value, desc):
    """同时更新 Gradio 进度与终端日志，确保两侧阶段提示一致。"""
    progress(value, desc=desc)
    print(desc)


def get_session_id(request: gr.Request = None):
    """提取当前设备会话 ID。"""
    if request is None:
        return "unknown"
    session_hash = getattr(request, "session_hash", None)
    return session_hash if session_hash else "unknown"


def get_generation_queue_status(request: gr.Request = None):
    """返回当前设备对应的队列状态（用于页面轮询展示）。"""
    session_id = get_session_id(request)

    with queue_state_lock:
        local_active = active_session
        local_waiting = list(waiting_sessions)

    if session_id == local_active:
        return "🚀 当前设备正在生成"

    if session_id in local_waiting:
        ahead_count = local_waiting.index(session_id) + (1 if local_active else 0)
        if ahead_count <= 0:
            return "🚀 当前设备即将开始生成"
        return f"⏳ 前面还有{ahead_count}位"

    total_in_queue = len(local_waiting) + (1 if local_active else 0)

    if total_in_queue <= 0:
        return "✅ 当前无排队任务"
    if local_active and not local_waiting:
        return "🚀 当前有1台设备正在生成"
    if local_active:
        return f"🚀 当前有1台设备正在生成，另有{len(local_waiting)}台设备排队"
    return f"⏳ 当前有{len(local_waiting)}台设备排队"


def format_cuda_memory_stats():
    """返回当前 CUDA 显存统计信息。"""
    if not torch.cuda.is_available():
        return "当前设备: CPU（无 CUDA 显存）"

    allocated = torch.cuda.memory_allocated(0) / 1024**3
    reserved = torch.cuda.memory_reserved(0) / 1024**3
    return f"allocated={allocated:.2f} GB, reserved={reserved:.2f} GB"


def clear_gpu_memory(force_style_reload=True):
    """清理缓存显存，并可选择强制下次重新加载风格向量。"""
    global current_style
    import gc

    before = format_cuda_memory_stats()
    gc.collect()

    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except RuntimeError as e:
            # CUDA 异步错误状态下，empty_cache 也可能失败
            print(f"[WARN] CUDA cache cleanup failed: {e}")

    if force_style_reload:
        # 下次生成时会按当前 UI 风格重新加载 embedding
        current_style = None

    after = format_cuda_memory_stats()
    return (
        "✅ 显存清理完成\n"
        f"清理前: {before}\n"
        f"清理后: {after}\n"
        "下一次生成将按当前选择风格重新加载向量"
    )

# ==================== 工具函数 ====================

def load_img(path):
    """加载并预处理图像"""
    image = Image.open(path).convert("RGB")
    w, h = image.size
    image = image.resize((512, 512), resample=PIL.Image.LANCZOS)
    image = np.array(image).astype(np.float32) / 255.0
    image = image[None].transpose(0, 3, 1, 2)
    image = torch.from_numpy(image)
    return 2. * image - 1.

def adain(content_feat, style_feat):
    """AdaIN 风格迁移"""
    assert (content_feat.size()[:2] == style_feat.size()[:2])
    size = content_feat.size()
    style_mean, style_std = calc_mean_std(style_feat)
    content_mean, content_std = calc_mean_std(content_feat)
    
    normalized_feat = (content_feat - content_mean.expand(size)) / content_std.expand(size)
    return normalized_feat * style_std.expand(size) + style_mean.expand(size)

def calc_mean_std(feat, eps=1e-5):
    """计算特征的均值和标准差"""
    size = feat.size()
    assert (len(size) == 4)
    N, C = size[:2]
    feat_var = feat.view(N, C, -1).var(dim=2) + eps
    feat_std = feat_var.sqrt().view(N, C, 1, 1)
    feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
    return feat_mean, feat_std

def load_model_from_config(config, ckpt, verbose=False):
    """加载预训练模型"""
    print(f"Loading model from {ckpt}")
    pl_sd = torch.load(ckpt, map_location="cpu")
    if "global_step" in pl_sd:
        print(f"Global Step: {pl_sd['global_step']}")
    sd = pl_sd["state_dict"]
    model = instantiate_from_config(config.model)
    m, u = model.load_state_dict(sd, strict=False)
    
    model.to(device)
    model.eval()
    return model


def resolve_path(path_value):
    """将相对路径解析为项目根目录下的绝对路径"""
    path_obj = Path(path_value)
    if path_obj.is_absolute():
        return path_obj
    return BASE_DIR / path_obj


def configure_app(config_updates):
    """更新应用配置（路径、输出目录等）"""
    APP_CONFIG.update(config_updates)


def parse_style_and_step(style_option):
    """将风格选项拆分为基础风格和步数（如 modern_5000 -> (modern, 5000)）。"""
    match = re.match(r"^(?P<style>.+)_(?P<step>\d+)$", style_option)
    if match:
        return match.group("style"), match.group("step")
    return style_option, None


def option_from_embedding_filename(filename):
    """根据 embedding 文件名提取展示用选项名（风格_步数）。"""
    patterns = [
        r"^(?P<style>.+)_(?P<step>\d+)_embeddings\.pt$",
        r"^(?P<style>.+)_embeddings_(?P<step>\d+)\.pt$",
        r"^(?P<style>.+)_(?P<step>\d+)\.pt$",
    ]
    for pattern in patterns:
        match = re.match(pattern, filename)
        if match:
            return f"{match.group('style')}_{match.group('step')}"

    match = re.match(r"^(?P<style>.+)_embeddings\.pt$", filename)
    if match:
        return match.group("style")

    return Path(filename).stem


def resolve_embedding_path_from_option(style_option):
    """根据 UI 选项名获取实际 embedding 文件路径。"""
    if style_option in EMBEDDING_OPTION_MAP:
        return EMBEDDING_OPTION_MAP[style_option]

    embeddings_folder = resolve_path(APP_CONFIG["embeddings_dir"])
    direct_candidates = [
        embeddings_folder / f"{style_option}_embeddings.pt",
        embeddings_folder / f"{style_option}.pt",
    ]
    for candidate in direct_candidates:
        if candidate.exists():
            return candidate

    return None

# ==================== 初始化模型 ====================

def get_lan_ip():
    """获取当前机器在局域网中的 IPv4 地址"""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except OSError:
        try:
            return socket.gethostbyname(socket.gethostname())
        except OSError:
            return None

def initialize_model():
    """初始化 Stable Diffusion 模型"""
    global model, sampler

    # 若正在生成，避免初始化与推理争抢显存
    if generation_lock.locked():
        msg = "⏳ 当前有任务正在生成，请等待完成后再初始化模型"
        set_model_status("busy", msg)
        return msg

    # 若另一线程正在初始化，直接返回状态
    if model_init_lock.locked():
        return "🔄 模型正在初始化，请稍候..."

    with model_init_lock:
        # 幂等：已就绪则不重复加载
        if model is not None and sampler is not None:
            ready_msg = "✅ 模型已就绪（已加载，无需重复初始化）"
            set_model_status("ready", ready_msg)
            return ready_msg

        config_path = resolve_path(APP_CONFIG["config_path"])
        ckpt_path = resolve_path(APP_CONFIG["ckpt_path"])

        if not config_path.exists():
            fail_msg = f"❌ 配置文件不存在: {config_path}"
            set_model_status("failed", fail_msg)
            return fail_msg

        if not ckpt_path.exists():
            fail_msg = f"❌ 模型权重不存在: {ckpt_path}"
            set_model_status("failed", fail_msg)
            return fail_msg

        set_model_status("initializing", "🔄 模型初始化中，请稍候...")
        print("🔄 正在加载模型...")
        try:
            config = OmegaConf.load(str(config_path))
            model = load_model_from_config(config, str(ckpt_path))
            sampler = DDIMSampler(model)
            print("✅ 模型加载成功！")

            ready_msg = "✅ 模型已就绪"
            set_model_status("ready", ready_msg)
            return ready_msg
        except RuntimeError as e:
            if "out of memory" in str(e).lower() or "cuda" in str(e).lower():
                fail_msg = f"❌ 初始化失败：显存不足或 CUDA 异常\n{e}"
                set_model_status("failed", fail_msg)
                return fail_msg

            fail_msg = f"❌ 初始化失败：{e}"
            set_model_status("failed", fail_msg)
            return fail_msg
        except Exception as e:
            fail_msg = f"❌ 初始化失败：{e}"
            set_model_status("failed", fail_msg)
            return fail_msg


def start_model_initialization_async():
    """后台启动模型初始化，不阻塞 Web 页面启动。"""
    with model_state_lock:
        current_state = model_state

    if current_state == "ready" or model_init_lock.locked():
        return

    set_model_status("initializing", "🔄 模型初始化中，请稍候...")

    def _worker():
        result = initialize_model()
        print(f"[AutoInit] {result}")

    threading.Thread(target=_worker, daemon=True).start()

# ==================== 核心风格迁移函数 ====================

def style_transfer_gradio(
    content_image,
    style_name,
    strength,
    ddim_steps,
    seed,
    use_adain,
    progress=gr.Progress(),
    use_dual_style=False,
    style_name_2=None,
    style_mix_ratio=0.5,
    session_id="unknown"
):
    """
    Gradio 风格迁移主函数（带显存管理）
    支持单风格和双风格混合
    
    Args:
        use_dual_style: 是否使用双风格混合
        style_name_2: 第二个风格名称
        style_mix_ratio: 第一个风格的权重 (0-1)，第二个风格权重为 1-style_mix_ratio
    """
    global model, sampler, current_style, active_session
    
    if model is None or sampler is None:
        return None, "❌ 模型尚未就绪，请等待自动初始化完成"

    sid = session_id or "unknown"
    lock_acquired = False
    last_wait_desc = None

    with queue_state_lock:
        if sid != active_session and sid not in waiting_sessions:
            waiting_sessions.append(sid)

    while not lock_acquired:
        can_start = False
        ahead_count = 0

        with queue_state_lock:
            if sid == active_session:
                can_start = True
            elif active_session is None and waiting_sessions and waiting_sessions[0] == sid:
                waiting_sessions.pop(0)
                active_session = sid
                can_start = True
            else:
                if sid in waiting_sessions:
                    ahead_count = waiting_sessions.index(sid) + (1 if active_session else 0)
                else:
                    waiting_sessions.append(sid)
                    ahead_count = len(waiting_sessions) - 1 + (1 if active_session else 0)

        if can_start:
            lock_acquired = generation_lock.acquire(blocking=False)
            if not lock_acquired:
                with queue_state_lock:
                    if active_session == sid:
                        active_session = None
            continue

        wait_desc = f"⏳ 前面还有{max(1, ahead_count)}位"
        if wait_desc != last_wait_desc:
            update_progress(progress, 0.01, wait_desc)
            last_wait_desc = wait_desc
        time.sleep(1)

    # ===== 🧹 开始前清理显存 =====
    import gc
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except RuntimeError as e:
            print(f"[WARN] CUDA cache cleanup failed: {e}")
    
    try:
        # ===== 步骤 1: 加载 Embedding =====
        update_progress(progress, 0.1, "🔄 加载风格向量...")
        embedding_path = resolve_embedding_path_from_option(style_name)
        base_style_name, _ = parse_style_and_step(style_name)
        
        if embedding_path is None or not embedding_path.exists():
            return None, f"❌ 错误: 找不到 {embedding_path}"
        
        # 对于双风格，我们使用第一个风格的 embedding
        if current_style != style_name:
            model.embedding_manager.load(str(embedding_path))
            model.to(device)
            current_style = style_name
            torch.cuda.empty_cache()
        
        # ===== 步骤 2: 查找风格图像 =====
        update_progress(progress, 0.2, "🎨 加载风格图像...")
        
        # 加载第一个风格图像
        style_img_path = None
        for ext in ['jpg', 'jpeg', 'png']:
            potential_path = resolve_path(APP_CONFIG["style_images_dir"]) / f"{base_style_name}.{ext}"
            if potential_path.exists():
                style_img_path = potential_path
                break
        
        if not style_img_path:
            return None, f"❌ 错误: 找不到风格图像 {base_style_name}"
        
        # 如果启用双风格，加载第二个风格图像
        style_img_path_2 = None
        if use_dual_style and style_name_2:
            base_style_name_2, _ = parse_style_and_step(style_name_2)
            for ext in ['jpg', 'jpeg', 'png']:
                potential_path = resolve_path(APP_CONFIG["style_images_dir"]) / f"{base_style_name_2}.{ext}"
                if potential_path.exists():
                    style_img_path_2 = potential_path
                    break
            
            if not style_img_path_2:
                return None, f"❌ 错误: 找不到第二个风格图像 {base_style_name_2}"
            
            print(f"✅ 双风格模式: {style_name} ({style_mix_ratio:.1%}) + {style_name_2} ({1-style_mix_ratio:.1%})")
        
        # ===== 步骤 3: 保存并加载内容图像 =====
        update_progress(progress, 0.3, "📸 处理内容图像...")
        
        if isinstance(content_image, str):
            content_path = content_image
            content_filename = os.path.splitext(os.path.basename(content_image))[0]
        else:
            temp_dir = resolve_path(APP_CONFIG["temp_dir"])
            temp_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            content_path = temp_dir / f"content_{timestamp}.png"
            content_image.save(str(content_path))
            content_filename = f"content_{timestamp}"
        
        # ===== 步骤 4: 执行风格迁移 =====
        update_progress(progress, 0.4, "🚀 开始风格迁移...")
        
        seed_everything(seed)
        
        with torch.no_grad():
            # 🔧 重要：保留原始图像张量用于 conditioning
            # 加载第一个风格图像（原始张量和 latent）
            style_image_tensor = load_img(str(style_img_path)).to(device)
            style_image = repeat(style_image_tensor, '1 ... -> b ...', b=1)
            style_latent = model.get_first_stage_encoding(model.encode_first_stage(style_image))
            
            # 如果启用双风格，加载第二个风格图像并混合
            if use_dual_style and style_img_path_2:
                style_image_tensor_2 = load_img(str(style_img_path_2)).to(device)
                style_image_2 = repeat(style_image_tensor_2, '1 ... -> b ...', b=1)
                style_latent_2 = model.get_first_stage_encoding(model.encode_first_stage(style_image_2))
                
                # 混合两个风格的 latent（加权平均）
                style_latent = style_mix_ratio * style_latent + (1 - style_mix_ratio) * style_latent_2
                
                # 混合两个风格图像用于 conditioning
                style_image = style_mix_ratio * style_image + (1 - style_mix_ratio) * style_image_2
                
                del style_image_tensor_2, style_image_2, style_latent_2
                torch.cuda.empty_cache()
            
            # 加载内容图像（原始张量和 latent）
            content_image_tensor = load_img(str(content_path)).to(device)
            content_image = repeat(content_image_tensor, '1 ... -> b ...', b=1)
            content_latent = model.get_first_stage_encoding(model.encode_first_stage(content_image))
            
            # AdaIN
            if use_adain:
                init_latent = adain(content_latent, style_latent)
            else:
                init_latent = content_latent
            
            # 采样设置
            sampler.make_schedule(ddim_num_steps=ddim_steps, ddim_eta=0.0, verbose=False)
            t_enc = int(strength * ddim_steps)
            
            update_progress(progress, 0.5, f"🎨 采样中 (步数: {ddim_steps})...")
            
            # 🔧 修复：使用原始图像张量而不是 latent
            prompt = '*'
            c = model.get_learned_conditioning([prompt], style_image)  # 使用 style_image 而非 style_latent
            uc = model.get_learned_conditioning([""], style_image)
            
            # 🧹 现在可以删除不再需要的图像张量
            del style_image, content_image
            torch.cuda.empty_cache()
            
            # Stochastic inversion
            t_enc_inv = int(strength * 1000)
            x_noisy = model.q_sample(
                x_start=init_latent, 
                t=torch.tensor([t_enc_inv]).to(device)
            )
            
            update_progress(progress, 0.6, "🔄 编码中...")
            
            model_output = model.apply_model(
                x_noisy, 
                torch.tensor([t_enc_inv]).to(device), 
                c
            )
            
            z_enc = sampler.stochastic_encode(
                init_latent, 
                torch.tensor([t_enc_inv]).to(device),
                noise=model_output, 
                use_original_steps=True
            )
            
            # 🧹 清理中间变量
            del x_noisy, model_output, init_latent, content_latent, style_latent
            torch.cuda.empty_cache()
            
            update_progress(progress, 0.7, "🔄 解码中...")

            def decode_progress_callback(current_step, total_steps):
                # 将解码详细进度同步到前端进度条与终端输出
                ratio = current_step / max(total_steps, 1)
                progress_value = min(0.89, 0.7 + ratio * 0.19)
                update_progress(progress, progress_value, f"🔄 解码中... {current_step}/{total_steps}")
            
            # 解码
            with autocast("cuda"):
                with model.ema_scope():
                    samples = sampler.decode(
                        z_enc, c, t_enc,
                        unconditional_guidance_scale=10.0,
                        unconditional_conditioning=uc,
                        progress_callback=decode_progress_callback
                    )
            
            # 🧹 清理
            del z_enc, c, uc
            torch.cuda.empty_cache()
            
            update_progress(progress, 0.9, "📦 生成最终图像...")
            
            # 转换为图像
            x_samples = model.decode_first_stage(samples)
            x_samples = torch.clamp((x_samples + 1.0) / 2.0, min=0.0, max=1.0)
            
            grid = 255. * rearrange(x_samples[0].cpu().numpy(), 'c h w -> h w c')
            output_image = Image.fromarray(grid.astype(np.uint8))
            
            # 🧹 清理
            del samples, x_samples
            torch.cuda.empty_cache()
        
        # 保存结果：按内容图归档到 outputs/<content_name>/ 目录
        base_output_dir = resolve_path(APP_CONFIG["output_dir"])
        output_dir = base_output_dir / content_filename
        output_dir.mkdir(parents=True, exist_ok=True)

        date_str = datetime.datetime.now().strftime("%Y%m%d")
        time_str = datetime.datetime.now().strftime("%H%M%S")

        if use_dual_style and style_name_2:
            ratio1 = f"{style_mix_ratio:.2f}"
            ratio2 = f"{(1 - style_mix_ratio):.2f}"
            style_part = f"{style_name}({ratio1})_{style_name_2}({ratio2})"
        else:
            style_part = style_name

        strength_part = f"str{strength:.2f}"
        steps_part = f"steps{int(ddim_steps)}"
        seed_part = f"seed{int(seed)}"
        output_filename = (
            f"{content_filename}_{style_part}_{strength_part}_{steps_part}_{seed_part}_{date_str}_{time_str}.png"
        )
        output_path = output_dir / output_filename
        output_image.save(str(output_path))
        
        update_progress(progress, 1.0, "✅ 完成！")
        
        # 🧹 最终清理
        gc.collect()
        torch.cuda.empty_cache()
        
        # 获取显存信息
        if torch.cuda.is_available():
            mem_allocated = torch.cuda.memory_allocated(0) / 1024**3
            mem_reserved = torch.cuda.memory_reserved(0) / 1024**3
            mem_info = f"\n💾 显存使用: {mem_allocated:.2f} GB (保留: {mem_reserved:.2f} GB)"
        else:
            mem_info = ""
        
        info = f"""
✅ 风格迁移完成！
📁 保存路径: {output_path}
🎨 使用风格: {style_part}
💪 风格强度: {strength}
🔢 采样步数: {ddim_steps}
🎲 随机种子: {seed}
⏱️ AdaIN: {'启用' if use_adain else '禁用'}
{'🎨 风格混合: ' + f'{style_name} ({style_mix_ratio:.1%}) + {style_name_2} ({1-style_mix_ratio:.1%})' if use_dual_style and style_name_2 else ''}{mem_info}
        """
        
        return output_image, info
    
    except RuntimeError as e:
        error_str = str(e).lower()
        
        if "out of memory" in error_str or "cuda" in error_str:
            gc.collect()
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except RuntimeError as cleanup_error:
                    print(f"[WARN] CUDA cache cleanup failed: {cleanup_error}")
            
            error_info = f"""
❌ 显存不足！

当前设置:
- 采样步数: {ddim_steps}
- 图像分辨率: 512x512

💡 建议:
1. 点击"🧹 清理显存"按钮
2. 降低采样步数（建议 30-40）
3. 重启应用
4. 关闭其他占用显存的程序

错误详情: {str(e)}
            """
            return None, error_info
        else:
            gc.collect()
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except RuntimeError as cleanup_error:
                    print(f"[WARN] CUDA cache cleanup failed: {cleanup_error}")
            import traceback
            return None, f"❌ 运行时错误:\n\n{traceback.format_exc()}"
        
    except Exception as e:
        import traceback
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except RuntimeError as cleanup_error:
                print(f"[WARN] CUDA cache cleanup failed: {cleanup_error}")
        error_info = f"❌ 错误: {str(e)}\n\n{traceback.format_exc()}"
        return None, error_info
    finally:
        with queue_state_lock:
            if active_session == sid:
                active_session = None
            if sid in waiting_sessions:
                waiting_sessions.remove(sid)
        if lock_acquired:
            generation_lock.release()

# ==================== 获取图像列表 ====================

def get_available_styles():
    """动态读取 embeddings 文件夹中的所有风格向量"""
    global EMBEDDING_OPTION_MAP
    embeddings_folder = resolve_path(APP_CONFIG["embeddings_dir"])
    
    if not embeddings_folder.exists():
        EMBEDDING_OPTION_MAP = {}
        return []
    
    option_map = {}
    for file in sorted(embeddings_folder.glob("*.pt")):
        option = option_from_embedding_filename(file.name)
        if option not in option_map:
            option_map[option] = file

    EMBEDDING_OPTION_MAP = option_map
    return sorted(option_map.keys())

def get_content_images(style_name):
    """根据风格名称获取内容图像列表"""
    base_style_name, _ = parse_style_and_step(style_name)
    content_folder = resolve_path(APP_CONFIG["content_images_dir"]) / base_style_name
    
    if not content_folder.exists():
        return []
    
    images = []
    for ext in ['jpg', 'jpeg', 'png']:
        images.extend(content_folder.glob(f"*.{ext}"))
        images.extend(content_folder.glob(f"*.{ext.upper()}"))

    # Windows 下大小写通配可能命中同一文件，按规范化绝对路径去重
    unique_images = {str(image_path.resolve()): image_path for image_path in images}
    return sorted(unique_images.keys())

def update_content_dropdown(style_name):
    """更新内容图像下拉列表"""
    images = get_content_images(style_name)
    choices = [os.path.basename(img) for img in images]
    return gr.Dropdown(
        choices=choices,
        value=choices[0] if choices else None,
        allow_custom_value=False,
        filterable=False,
    )

def load_selected_image(style_name, filename):
    """加载选中的图像"""
    if not filename:
        return None
    
    base_style_name, _ = parse_style_and_step(style_name)
    image_path = resolve_path(APP_CONFIG["content_images_dir"]) / base_style_name / filename
    if image_path.exists():
        return Image.open(str(image_path))
    return None

# ==================== Gradio 界面 ====================

def create_interface():
    """创建 Gradio 界面"""
    
    # 获取可用的风格列表
    available_styles = get_available_styles()
    default_style = available_styles[0] if available_styles else "modern"
    initial_content_choices = [os.path.basename(img) for img in get_content_images(default_style)]
    
    # 自定义 CSS
    custom_css = """
    .gradio-container {
        font-family: 'Arial', sans-serif;
    }
    .main-title {
        text-align: center;
        color: #2c3e50;
        margin-bottom: 20px;
    }
    .info-box {
        background-color: #f8f9fa;
        border-left: 4px solid #4CAF50;
        padding: 15px;
        margin: 10px 0;
    }
    """
    
    with gr.Blocks(css=custom_css, title="InST Style Transfer") as demo:
        
        # 标题
        gr.Markdown(
            """
            # 🎨 InST: Inversion-Based Style Transfer
            ### 基于扩散模型的艺术风格迁移 (CVPR 2023)
            
            上传内容图像或从预设中选择，选择艺术风格，即可生成风格化图像
            """
        )
        
        # 模型状态提示（自动初始化，无需手动初始化按钮）
        with gr.Row():
            clear_mem_btn = gr.Button("🧹 清理显存", variant="secondary", size="lg")
        init_status = gr.Textbox(label="模型状态", value=get_model_status(), interactive=False)
        memory_status = gr.Textbox(
            label="显存清理状态",
            value="💾 显存清理信息将显示在这里",
            interactive=False,
        )
        queue_status = gr.Textbox(label="排队状态", value="✅ 当前无排队任务", interactive=False)

        clear_mem_btn.click(fn=clear_gpu_memory, outputs=memory_status)
        demo.load(fn=get_model_status, outputs=init_status)
        demo.load(fn=get_generation_queue_status, outputs=queue_status)
        status_timer = gr.Timer(value=2.0)
        status_timer.tick(fn=get_model_status, outputs=init_status)
        status_timer.tick(fn=get_generation_queue_status, outputs=queue_status)
        
        gr.Markdown("---")
        
        # 主界面
        with gr.Row():
            # 左侧：输入
            with gr.Column(scale=1):
                gr.Markdown("### 📸 输入设置")
                
                # 风格选择 - 动态生成选项
                style_radio = gr.Radio(
                    choices=available_styles,
                    value=default_style,
                    label="🎨 选择艺术风格（主风格）",
                    info="从可用的风格向量中选择"
                )
                
                # 双风格混合选项
                dual_style_checkbox = gr.Checkbox(
                    value=False,
                    label="🎭 启用双风格混合",
                    info="混合两种风格创造独特效果"
                )
                
                # 第二个风格选择（默认隐藏）
                with gr.Group(visible=False) as dual_style_group:
                    style_radio_2 = gr.Radio(
                        choices=available_styles,
                        value=available_styles[1] if len(available_styles) > 1 else default_style,
                        label="🎨 选择第二个风格",
                        info="与主风格混合"
                    )
                    
                    style_mix_slider = gr.Slider(
                        minimum=0.0,
                        maximum=1.0,
                        value=0.5,
                        step=0.1,
                        label="🎚️ 风格混合比例",
                        info="0=完全使用第二个风格，1=完全使用主风格"
                    )
                
                # 内容图像输入方式选择
                input_mode = gr.Radio(
                    choices=["上传图像", "从文件夹选择"],
                    value="上传图像",
                    label="📁 内容图像来源"
                )
                
                # 上传图像
                upload_image = gr.Image(
                    label="上传内容图像",
                    type="pil",
                    visible=True
                )
                
                # 从文件夹选择
                with gr.Group(visible=False) as folder_group:
                    content_dropdown = gr.Dropdown(
                        label="选择内容图像",
                        choices=initial_content_choices,
                        value=initial_content_choices[0] if initial_content_choices else None,
                        interactive=True,
                        allow_custom_value=False,
                        filterable=False,
                    )
                    preview_image = gr.Image(
                        label="预览",
                        type="pil",
                        interactive=False
                    )
                
                gr.Markdown("### ⚙️ 参数设置")
                
                strength_slider = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.6,
                    step=0.05,
                    label="💪 风格强度",
                    info="值越大，风格效果越强"
                )
                
                steps_slider = gr.Slider(
                    minimum=20,
                    maximum=100,
                    value=50,
                    step=5,
                    label="🔢 采样步数",
                    info="步数越多，质量越好但速度越慢"
                )
                
                seed_number = gr.Number(
                    value=42,
                    label="🎲 随机种子",
                    precision=0,
                    info="固定种子可复现结果"
                )
                
                adain_checkbox = gr.Checkbox(
                    value=True,
                    label="✨ 使用 AdaIN",
                    info="启用 Adaptive Instance Normalization"
                )
                
                # 生成按钮
                generate_btn = gr.Button(
                    "🎨 开始生成",
                    variant="primary",
                    size="lg"
                )
            
            # 右侧：输出
            with gr.Column(scale=1):
                gr.Markdown("### 🖼️ 生成结果")
                
                output_image = gr.Image(
                    label="风格化图像",
                    type="pil"
                )
                
                output_info = gr.Textbox(
                    label="📊 生成信息",
                    lines=10,
                    max_lines=15
                )
                
                # 快速预设
                gr.Markdown("### 🎯 快速预设")
                with gr.Row():
                    preset1_btn = gr.Button("轻度风格", size="sm")
                    preset2_btn = gr.Button("中度风格", size="sm")
                    preset3_btn = gr.Button("强烈风格", size="sm")
        
        # 示例
        gr.Markdown("---")
        gr.Markdown("### 📚 使用示例")
        
        # 动态生成示例，使用第一个可用的风格
        examples_data = []
        if available_styles:
            for i, style in enumerate(available_styles[:3]):  # 最多显示 3 个示例
                examples_data.append([style, 0.5 + i*0.1, 50, 42])
        
        if examples_data:
            gr.Examples(
                examples=examples_data,
                inputs=[style_radio, strength_slider, steps_slider, seed_number],
                label="点击快速应用预设参数"
            )
        
        # ==================== 事件绑定 ====================
        
        # 切换双风格模式
        def toggle_dual_style(enabled):
            return gr.update(visible=enabled)
        
        dual_style_checkbox.change(
            fn=toggle_dual_style,
            inputs=dual_style_checkbox,
            outputs=dual_style_group
        )
        
        # 切换输入模式
        def toggle_input_mode(mode):
            if mode == "上传图像":
                return gr.update(visible=True), gr.update(visible=False)
            else:
                return gr.update(visible=False), gr.update(visible=True)
        
        input_mode.change(
            fn=toggle_input_mode,
            inputs=input_mode,
            outputs=[upload_image, folder_group]
        )
        
        # 风格改变时更新图像列表
        style_radio.change(
            fn=update_content_dropdown,
            inputs=style_radio,
            outputs=content_dropdown
        )
        
        # 选择图像时更新预览
        content_dropdown.change(
            fn=load_selected_image,
            inputs=[style_radio, content_dropdown],
            outputs=preview_image
        )
        
        # 生成按钮
        def run_generation(content_img, style, strength, steps, seed, use_adain, mode, dropdown_file, style_for_dropdown,
                  use_dual_style, style_2, style_mix_ratio, request: gr.Request):
            # 确定使用哪个输入源
            if mode == "上传图像":
                if content_img is None:
                    return None, "❌ 请先上传内容图像"
                input_image = content_img
            else:
                if dropdown_file is None:
                    return None, "❌ 请先选择内容图像"
                # 传递完整的文件路径，而不是 PIL Image 对象
                base_style_for_dropdown, _ = parse_style_and_step(style_for_dropdown)
                input_image = str(resolve_path(APP_CONFIG["content_images_dir"]) / base_style_for_dropdown / dropdown_file)
            
            return style_transfer_gradio(
                input_image, style, strength, steps, seed, use_adain,
                use_dual_style=use_dual_style,
                style_name_2=style_2,
                style_mix_ratio=style_mix_ratio,
                session_id=get_session_id(request)
            )
        
        generate_btn.click(
            fn=run_generation,
            inputs=[
                upload_image, 
                style_radio, 
                strength_slider, 
                steps_slider, 
                seed_number, 
                adain_checkbox,
                input_mode,
                content_dropdown,
                style_radio,
                dual_style_checkbox,
                style_radio_2,
                style_mix_slider
            ],
            outputs=[output_image, output_info]
        )
        
        # 快速预设
        preset1_btn.click(lambda: (0.4, 40), outputs=[strength_slider, steps_slider])
        preset2_btn.click(lambda: (0.6, 50), outputs=[strength_slider, steps_slider])
        preset3_btn.click(lambda: (0.8, 60), outputs=[strength_slider, steps_slider])
    
    return demo


def str2bool(value):
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    lowered = value.lower()
    if lowered in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if lowered in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"无法解析布尔值: {value}")


def parse_args():
    parser = argparse.ArgumentParser(description="InST Gradio 启动器")
    parser.add_argument("--mode", choices=["desktop", "web"], default="desktop", help="desktop=本机使用, web=局域网访问")
    parser.add_argument("--server-name", default=None, help="服务绑定地址")
    parser.add_argument("--server-port", type=int, default=7860, help="服务端口")
    parser.add_argument("--share", type=str2bool, nargs="?", const=True, default=None, help="是否生成 Gradio 共享链接")
    parser.add_argument("--inbrowser", type=str2bool, nargs="?", const=True, default=None, help="是否自动打开浏览器")

    parser.add_argument("--config-path", default=APP_CONFIG["config_path"], help="模型配置文件路径")
    parser.add_argument("--ckpt-path", default=APP_CONFIG["ckpt_path"], help="模型权重路径")
    parser.add_argument("--embeddings-dir", default=APP_CONFIG["embeddings_dir"], help="风格向量目录")
    parser.add_argument("--style-images-dir", default=APP_CONFIG["style_images_dir"], help="风格图目录")
    parser.add_argument("--content-images-dir", default=APP_CONFIG["content_images_dir"], help="内容图目录")
    parser.add_argument("--output-dir", default=APP_CONFIG["output_dir"], help="结果输出目录")
    parser.add_argument("--temp-dir", default=APP_CONFIG["temp_dir"], help="临时文件目录")

    return parser.parse_args()


def get_launch_settings(args):
    if args.mode == "desktop":
        server_name = "127.0.0.1"
        share = False
        inbrowser = True
    else:
        server_name = "0.0.0.0"
        share = False
        inbrowser = False

    if args.server_name:
        server_name = args.server_name
    if args.share is not None:
        share = args.share
    if args.inbrowser is not None:
        inbrowser = args.inbrowser

    return {
        "server_name": server_name,
        "server_port": args.server_port,
        "share": share,
        "inbrowser": inbrowser,
        "show_error": True,
        "quiet": True,
    }


def print_access_urls(launch_settings):
    """打印可直接访问的地址（避免误用 0.0.0.0）。"""
    server_name = launch_settings["server_name"]
    server_port = launch_settings["server_port"]

    if server_name in {"0.0.0.0", "::"}:
        print(f"🌐 本机访问: http://127.0.0.1:{server_port}")
        lan_ip = get_lan_ip()
        if lan_ip and not lan_ip.startswith("127."):
            print(f"🌐 局域网访问: http://{lan_ip}:{server_port}")
        print("ℹ️ 提示: 0.0.0.0 只是监听地址，不能直接在浏览器中打开")
    else:
        print(f"🌐 访问地址: http://{server_name}:{server_port}")

# ==================== 启动应用 ====================

if __name__ == "__main__":
    args = parse_args()
    configure_app({
        "config_path": args.config_path,
        "ckpt_path": args.ckpt_path,
        "embeddings_dir": args.embeddings_dir,
        "style_images_dir": args.style_images_dir,
        "content_images_dir": args.content_images_dir,
        "output_dir": args.output_dir,
        "temp_dir": args.temp_dir,
    })

    launch_settings = get_launch_settings(args)

    print("=" * 70)
    print("🎨 InST Style Transfer Web Application")
    print("=" * 70)
    print(f"🚀 运行模式: {args.mode}")
    print_access_urls(launch_settings)
    
    # 服务启动后自动进行模型初始化（后台执行，不阻塞 UI）
    start_model_initialization_async()

    demo = create_interface()
    
    # 启动服务
    demo.launch(**launch_settings)