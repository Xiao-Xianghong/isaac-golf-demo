# Isaac Sim Golf Demo

两套 Flexiv Rizon 4 推杆场景。两版都通过俯视 RGB-D 测量场地组件的出入口和方向，寻找入洞路线，再规划机械臂动作。

| 场景 | 任务 |
| --- | --- |
| [V10](golf_demo_gt_policy/scenes/golf_demo_gt_policy_v10.usd) | 球静止。近景相机跟踪周期升降门，等到合适窗口再击球。 |
| [V11](golf_demo_gt_policy/scenes/golf_demo_gt_policy_v11.usd) | 球向固定击球点滚动。近景相机估计到达时间，机械臂择时挥杆。 |

## 安装与运行

需要 Linux、NVIDIA CUDA GPU、Isaac Sim 6.1、带 `venv` 的 Python 3.10、Git 和 curl。Isaac Sim 与推理 worker 使用独立的 Python 环境。Ubuntu 如果缺少 `venv`，请安装对应的 `python3.10-venv`。Isaac Sim 可以装在另一个目录，clone 路径也可以自行选择。保持仓库内各目录的相对结构即可。[Isaac Sim 安装文档](https://docs.isaacsim.omniverse.nvidia.com/6.1.0/installation/index.html)

```bash
git clone <repository-url>
cd isaac-golf-demo
./setup_vision.sh
./download_assets.sh
./run_isaac.sh /path/to/isaac-sim
```

`/path/to/isaac-sim` 是包含 `isaac-sim.sh` 的目录。如果用源码构建，就是包含该脚本的 `release` 目录。也可以传入另一套已有 `venv` 支持的 Python 3.10，例如 `./setup_vision.sh /path/to/python3.10`。安装脚本使用 CUDA 12.1 版的 PyTorch 2.4.1 和 torchvision 0.19.1，并在 `envs/text_perception/` 安装模型依赖。[PyTorch 对应版本](https://pytorch.org/get-started/previous-versions/)

1. 在 Isaac Sim 的 **File → Open** 打开上表任一场景。若弹出场景脚本提示，请信任并启用此项目的脚本。
2. 点击 **Play**。场景将重新采样，加载模型并开始观测、规划和动作执行。第一次启动需要加载模型。点击 **Stop** 后可重开下一轮。
3. **Golf Control** 配置击球速度、摩擦等，V11 还可调来球速度与夹角。**Golf Court Components** 配置启用的组件、尺寸和干扰物。保存设置后下一次 Play 生效。

默认推理使用 GPU 0。可用 `GOLF_VISION_GPU=1 ./run_isaac.sh /path/to/isaac-sim` 将推理放到另一张卡。序号按 `CUDA_DEVICE_ORDER=PCI_BUS_ID` 排列。`GOLF_VISION_GPU` 只选择模型推理卡。

## 下载的资产与模型

`download_assets.sh` 将下载内容放到以下路径，也可以手动下载到相同位置。

| 文件 | 来源与本地路径 |
| --- | --- |
| Flexiv Rizon 4 USD 和 schema | NVIDIA Isaac Sim 6.1 资产库的 `Isaac/Robots/Flexiv/Rizon4/`。保留 `flexiv_rizon4.usd` 和 `configuration/flexiv_rizon4_robot_schema.usd` 的相对结构，放入 `golf_demo_gt_policy/assets/flexiv_rizon4/`。有本地 Isaac 资产库时，可在运行脚本前将 `ISAACSIM_ASSET_ROOT` 指向包含 `Isaac/` 的资产根目录。 [NVIDIA 资产目录](https://docs.isaacsim.omniverse.nvidia.com/6.1.0/assets/usd_assets_overview.html) |
| Grounding DINO Tiny | `models/grounding-dino-tiny/` 内包含模型权重及 processor/tokenizer 配置。 [固定到已验证的模型版本](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71) |
| SAM 2.1 Hiera Tiny | 源码固定到 `2b90b9f5ceec907a1c18123530e92e794ad901a4`，放在 `third_party/sam2/`。权重放在 `models/sam2.1_hiera_tiny.pt`。 [SAM 2 源码](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4) · [Tiny 权重](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt) |

完成下载后，观测在本机进行。模型、下载的机器人资产、Python 环境、运行日志和回放均由 `.gitignore` 排除。

## 输出与验证

每轮运行的 RGB-D、出入口叠图、关节轨迹和择时日志保存在 `golf_demo_gt_policy/observations/v10_runs/` 或 `v11_runs/`。打开轮次目录下的 `replay/replay.html` 可回看。复制回放时，请连同 `replay/frames/` 一起复制。看不到机械臂时先检查机器人 USD 和 schema 是否在表中的路径。Play 后观测报错时，查看当轮 `perception_failure.json`，或查看 `golf_demo_gt_policy/logs/v9/model_workers/` 下的 worker 日志。

可以用固定种子做无界面验证。按顺序运行以减少显存竞争。

```bash
/path/to/isaac-sim/python.sh tools/smoke_test.py 10
/path/to/isaac-sim/python.sh tools/smoke_test.py 11
```

V10 烟测检查实际入洞，V11 烟测检查滚动来球被杆头击中后向目标方向滚出。

## 第三方来源

球杆几何源自 [Apex-Putter](https://github.com/wengmister/Apex-Putter)，随附 [MIT 许可](golf_demo_gt_policy/assets/golf_putter/LICENSE-Apex-Putter.txt)。Rizon 4 运动学描述源自 [NVIDIA Isaac Sim](https://github.com/isaac-sim/IsaacSim)，随附其[许可说明](golf_demo_gt_policy/assets/flexiv_rizon4/kinematics/LICENSE-Isaac-Sim.txt)。下载的资产和模型适用各自上游条款。
