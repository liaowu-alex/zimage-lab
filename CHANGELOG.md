# 版本记录

## 图集与评测工具更新

- [中英文首页](README.md)各展示 5 组对比，图下显示实测耗时。把 150 张原始 PNG 按 10 个场景整理到[完整图集](docs/rtx5090/)，按种子和配置查图。
- 上手命令默认跳过图集，保留程序、测试和使用说明。使用 `git sparse-checkout add docs/rtx5090` 可单独下载原图与逐张数据。
- `experiment --styles` 提供六种动画画风和四条人像、场景提示词，供单独复跑。

## 1.6.0 · Z-Image Lab

项目更名为 Z-Image Lab，安装包名称为 `zimage-lab`。命令行入口仍为 `zimage`，API 路径和模型目录保持不变。

- `generate` 直接出图，并保存同名 JSON。`serve` 单独提供常驻 API，二者复用同一个生成引擎。
- `doctor` 检查 Python、显卡和本地模型分片。模型目录由 `ZIMAGE_MODEL_DIR` 控制，默认使用 `models/`。
- [依赖配置](pyproject.toml)按用途分组。基础安装可单独出图，LoRA、服务、评测和量化依赖按需安装。
- `experiment` 为每组配置启动独立的本地 Python 进程，记录原图、耗时和失败原因。默认对照两组，按需加入 FP8、六步和 NitroFusion2。
- 原生 VAE 保留，默认启用分块。原版轻量解码器存在通道不匹配问题，使用旧开关时给出明确提示。
- 编译实验改用 `default` 模式，保留 `--compile` 显式切换。增加 `six-bf16` 对照，让六步采样也能单独比较量化差异。
- 新增[中文上手流程](README.md)、[英文上手流程](README.en.md)和[验证记录](docs/verification.md)，含 RTX 5090 上五种配置的实测结果、初次失败原因与复跑命令。

## 1.5.0 · 实验版

完成 Base LoRA 训练入口、模型切换、FP8 与 GGUF 加载、编译和配对盲评。历史实验脚本及旧部署文件保存在上一版归档中。
