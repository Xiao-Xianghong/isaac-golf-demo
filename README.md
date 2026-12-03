# Isaac Sim Golf Demo

用 Rizon 4 机械臂打高尔夫球。机械臂先用相机找到入洞路线，再选择合适的时机击球。

- [V10 · 升降门](golf_demo_gt_policy/scenes/golf_demo_gt_policy_v10.usd)：球静止，机械臂选择击球时机，让球赶上门打开的窗口。
- [V11 · 滚动来球](golf_demo_gt_policy/scenes/golf_demo_gt_policy_v11.usd)：球滚向击球点，机械臂预测到达时间并挥杆。

## Settings

需要 Linux、NVIDIA GPU、Isaac Sim 6.1、Git、curl，以及支持 `venv` 的 Python 3.10。

```bash
git clone https://github.com/Xiao-Xianghong/isaac-golf-demo.git
cd isaac-golf-demo
./setup_vision.sh
./download_assets.sh
./run_isaac.sh /path/to/isaac-sim
```

把 `/path/to/isaac-sim` 换成包含 `isaac-sim.sh` 的目录。Ubuntu 若缺少 `venv`，请先安装 `python3.10-venv`。

在 Isaac Sim 中打开上面的任一场景。如果弹出提示，启用场景脚本，然后点击 **Play**。首次运行需要等模型加载。点击 **Stop** 再 **Play** 可以开始新一轮。

- **Golf Control** 调击球速度和摩擦。V11 还可以调来球速度和角度。
- **Golf Court Components** 选择场地组件、调整尺寸。保存后下一轮生效。

## Models and Replay

`download_assets.sh` 会下载 Rizon 4 资产、[Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71) 和 [SAM 2.1 Tiny](https://github.com/facebookresearch/sam2)。模型权重放在 `models/`，具体版本和文件位置见 [下载脚本](download_assets.sh)。默认用 GPU 0 做视觉推理。可在启动命令前加 `GOLF_VISION_GPU=1` 切换到 GPU 1。

回放在 `golf_demo_gt_policy/observations/` 下对应的 `v10_runs` 或 `v11_runs` 目录。打开某一轮的 `replay/replay.html` 即可观看。拷走回放时，复制整个 `replay` 文件夹。

球杆来自 [Apex-Putter](https://github.com/wengmister/Apex-Putter)，运动学配置来自 [NVIDIA Isaac Sim](https://github.com/isaac-sim/IsaacSim)。许可随对应文件提供。
