# InST Final Year Project

InST 毕业设计增强版：基于扩散模型的风格迁移系统。  
本项目在原始 InST（CVPR 2023）基础上，重点补齐了可交互运行、双风格混合、自动评估和 Windows 交付能力。

- Upstream: https://github.com/zyxElsa/InST
- Paper: https://arxiv.org/abs/2211.13203

## What Is Added

1. Gradio Web UI（桌面/局域网双模式）
2. 双风格混合（权重可控）
3. 新增 3 种风格：`ink`、`Picasso`、`vangogh`
4. 显存治理与异常处理（OOM 友好）
5. 多指标评估（CLIP/LPIPS/SSIM/PSNR/FID）
6. Windows 一键脚本（`start_desktop.bat` / `start_web.bat` / `run_evaluation.bat`）

详细改进说明见：
- `final_report.md`
- `FINAL_REPORT_项目改进对比报告.md`
- `evaluation/EVAL_REPORT_20260407.md`
- `evaluation/DUAL_STYLE_MIXING_ANALYSIS_20260407.md`

---

## Quick Start

### 1) Environment

```bash
conda env create -f environment.yaml
conda activate ldm
```

### 2) Prepare Required Large Files

> 下表是“无法直接随仓库上传”的大文件下载与放置说明。

| 类型 | 下载地址 | 放置目录 | 说明 |
|---|---|---|---|
| Stable Diffusion v1.4 主模型 | https://huggingface.co/CompVis/stable-diffusion-v-1-4-original/resolve/main/sd-v1-4.ckpt | `models/sd/sd-v1-4.ckpt` | Web UI 默认使用该文件 |
| InST 对比数据（embedding/content/style/results） | https://drive.google.com/drive/folders/1vte8eIp1QG9sQ4iKVeuQnB-RqmqMxVoD?usp=sharing | 解压后按目录放入：`embeddings/`、`content_images/`、`style_images/`、`outputs/` | 原项目 README 提供的对比数据 |
| LDM first-stage 预训练（可选） | 运行 `scripts/download_first_stages.sh`（内部 URL 来自 ommer-lab.com） | `models/first_stage_models/...` | 训练/研究扩展时可用 |
| LDM 其他预训练（可选） | 运行 `scripts/download_models.sh`（内部 URL 来自 ommer-lab.com） | `models/ldm/...` | 训练/研究扩展时可用 |

> Windows 用户若不方便执行 `.sh`，可直接打开脚本查看 URL 后手动下载。

### 3) Run UI

#### Desktop mode（推荐答辩）

```bash
start_desktop.bat
```

或

```bash
python app_gradio.py --mode desktop
```

访问：`http://127.0.0.1:7860`

#### Web mode（局域网）

```bash
start_web.bat
```

或

```bash
python app_gradio.py --mode web --server-port 7860
```

访问：
- 本机：`http://127.0.0.1:7860`
- 其他设备：`http://<你的局域网IP>:7860`

> 不要直接在浏览器打开 `http://0.0.0.0:7860`。

---

## Evaluation

快速评估：

```bash
python scripts/run_evaluation.py
```

Windows：

```bash
run_evaluation.bat
```

完整参数模式：

```bash
python evaluation/comprehensive_eval.py \
  --results_dir outputs \
  --content_dir content_images \
  --style_dir style_images \
  --output_csv evaluation/my_results.csv \
  --device cuda
```

---

## Key Structure

```text
InST/
├── app_gradio.py
├── main.py
├── start_desktop.bat
├── start_web.bat
├── run_evaluation.bat
├── configs/
├── models/                 # 大模型文件放这里（默认已 .gitignore）
├── embeddings/             # 风格向量（默认已 .gitignore）
├── content_images/         # 内容图（默认已 .gitignore）
├── style_images/           # 风格图（默认已 .gitignore）
├── outputs/                # 生成结果（默认已 .gitignore）
├── evaluation/
│   ├── comprehensive_eval.py
│   └── ...
└── scripts/
    ├── run_evaluation.py
    ├── download_models.sh
    └── download_first_stages.sh
```

---

## Citation

```bibtex
@InProceedings{Zhang_2023_inst,
  author    = {Zhang, Yuxin and Huang, Nisha and Tang, Fan and Huang, Haibin and Ma, Chongyang and Dong, Weiming and Xu, Changsheng},
  title     = {Inversion-Based Style Transfer With Diffusion Models},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  month     = {June},
  year      = {2023},
  pages     = {10146-10156}
}
```