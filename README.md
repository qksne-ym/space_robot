# 空间双臂机器人的视觉引导抓取

在 MuJoCo 中，两台自由漂浮的卫星发生相对运动。服务星用基座 RGB-D 相机识别目标星面板和两个抓取盘，随观测更新双臂轨迹，完成对准、闭合和抓后保持。相机默认 20 Hz，物理和控制步长为 5 ms。接近时结合盘面可见性和面板位姿，抓持后用六个指垫的载荷判断是否稳定。

[课程报告 PDF](reports/space_robot_course_report.pdf) · [可编辑 Word 版](reports/space_robot_course_report.docx) · [报告数据索引](reports/README.md) · [分阶段视觉与实验结果](staged_vision/validation.md) · [视觉输入协议](vision_grasp_plan/vision_interface.md)

![双臂抓取仿真与指垫载荷](vision_grasp/results/v2/live/capture.png)

## 安装

建议使用 **Linux x86_64 和 Python 3.12**。验证环境为 Ubuntu 22.04、GCC 11、CMake 3.22、Python 3.12、MuJoCo 3.17 和 NumPy 1.26。无需 ROS。以下命令均从项目根目录执行。

1. 在 GitHub 的 Code 菜单复制仓库地址，使用 `git clone --recurse-submodules 仓库地址` 克隆。普通 Git 克隆后运行安装脚本也会补齐子模块。GitHub 的源码 ZIP 缺少场景子模块，不能单独运行。
2. 确保已有 Git、Bash、CMake、g++、Make、curl、dpkg、Python 及匹配的 venv 模块。Ubuntu 上基础工具可用 `sudo apt install git build-essential cmake curl ca-certificates` 安装。Ubuntu 22.04 默认 Python 3.10，需要另外准备 Python 3.12 或 3.11。
3. 首次安装并运行一次图像闭环。

~~~bash
./setup.sh
./staged_vision/run.sh
~~~

若机器上有多个 Python，首次运行可指定 `PYTHON=python3.12 ./setup.sh`。安装脚本复用已有 `.venv`，切换 Python 版本前请先移走旧虚拟环境。命令行末尾会打印 `summary.json` 路径。查看 `success`、`failure`、`early_contact`、`hold_s` 和 `six_pad_s` 即可判断抓取结果。

### 依赖如何安装

- [运行依赖](requirements.txt)安装在 `.venv`。只在生成学习手册和离线阅读包时需要 `./setup.sh --with-docs`，附加依赖见[文档工具](vision_grasp/tools/requirements-book.txt)。
- [本地依赖脚本](scripts/native.sh)检查 Eigen、TinyXML2、EGL 和文泉驿微米黑。缺少的组件从 Ubuntu 软件源下载，按[固定 SHA-256 清单](scripts/ubuntu-jammy.sha256)核对后解包到 `deps/`，无需管理员权限。也可预装 `libeigen3-dev libtinyxml2-dev libegl1 fonts-wqy-microhei`。安装过程不修改系统包或全局 Python。
- [构建脚本](check/build.sh)生成 `build/libmnplt_check.so`。改动 C++ 后用 `bash check/build.sh` 重编译。首次安装的编译记录在 `build/build.log`，内存有限时用 `JOBS=2 ./setup.sh`。
- 图像模式需要可用的 OpenGL。无桌面的 Linux 默认使用 EGL，仍需主机提供可用的图形驱动和 EGL 后端。若只有 CPU 或渲染不可用，可先运行 `./grasp_v2.sh` 和 `./scripts/verify.sh`。

## 运行与联调

| 任务 | 在项目根目录运行 |
|---|---|
| 基座 RGB-D 视觉与双臂抓取 | `./staged_vision/run.sh` |
| 目标以 20 mm/s 横移 | `./staged_vision/run.sh --case v20` |
| 独立视觉进程和控制进程 | `./staged_vision/run.sh --mode live` |
| 接入外部视觉端 | 先启动符合协议的视觉进程，再运行 `./staged_vision/run.sh --mode zmq` |
| 无渲染的模拟位姿输入 | `./grasp_v2.sh --out runs/mock` |
| 第一版控制器与无接触预定位 | 分别运行 `./grasp.sh`、`./run.sh` |

分阶段视觉默认将每次运行分开保存在 `~/staged_vision_runs/`，可用 `--out` 指定空目录。以下命令使用相同工况回放刚才采集的位姿消息。

~~~bash
out=$(mktemp -d)
./staged_vision/run.sh --case v20 --out "$out/image"
./staged_vision/run.sh --case v20 --mode replay \
  --replay "$out/image/observations.jsonl" --out "$out/replay"
~~~

外部联调时，仿真端在本机 5560 端口发布 RGB-D，订阅 5559 端口的位姿消息。先核对[消息样例](vision_grasp_plan/pose_examples.jsonl)和[坐标、时间、置信度约定](vision_grasp_plan/vision_interface.md)。本仓库提供仿真识别示例和接收端。其他团队的视觉程序、真实相机和实物机器人仍需独立联调。

## 验证

~~~bash
./scripts/verify.sh          # 检查依赖、两版实验记录、视频和轨迹回放
./scripts/verify.sh --full   # 另跑控制与分阶段视觉的完整回归测试，需要渲染
~~~

记录校验读取已发布的试验数据，包括第二版对照研究中的 2,500 次试验。重新生成批量实验请按[第十三讲](vision_grasp/docs/13_第二版实验与性能分析.md)指定独立输出目录。测试工况有已知抓取几何和可见性条件，完全失明、目标不可达时应拒抓。当前实测不能保证每个周期都在 5 ms 内结束。

## 目录与学习资料

| 路径 | 内容 |
|---|---|
| [staged_vision/](staged_vision/README.md) | 推荐入口，分阶段识别、盘面融合、观测回放和实时联调 |
| [vision_grasp/](vision_grasp/README.md) | 两版估计、规划、控制、仿真、评分、测试和教程 |
| [vision_grasp_plan/](vision_grasp_plan/README.md) | 设计方案、传输协议和消息样例 |
| [check/](check/README.md) · [mnplt_sim-main/](mnplt_sim-main/) | 原始动力学库的适配、交叉验证和已知问题 |
| [space-robot](https://github.com/xiaoyue-23/space-robot/tree/876bbf389f4c572b39de5a8de84babda217c706a) | 固定版本的 MuJoCo 仿真场景，由 Git 子模块管理 |
| [reports/](reports/) · [实验数据](vision_grasp/results/) | 课程报告、对照试验、校验和复盘所需的参考文件 |

本地可用浏览器打开[学习手册](vision_grasp/学习手册.html)、[双录像对照](vision_grasp/横移对照.html)、[第二版复盘](vision_grasp/第二版抓取复盘.html)和[实验对比](vision_grasp/results/v2/comparison.html)。GitHub 通常只展示 HTML 源码。需要拷贝到其他电脑观看时，运行以下命令并把生成的 `space_grasp_study_v2.zip` 完整解压，双击 `index.html`。

~~~bash
./setup.sh --with-docs
.venv/bin/python -m vision_grasp.tools.export_study_v2
~~~

运行 `bash vision_grasp/tools/package_v2.sh` 可生成包含场景文件的完整工程包，适合没有子模块访问条件的电脑。安装脚本仍需要获取缺失的 Python 和系统依赖。虚拟环境、构建产物、本地依赖、运行日志和导出包均由 Git 忽略。

## 来源

仿真场景来自 [xiaoyue-23/space-robot](https://github.com/xiaoyue-23/space-robot)。原始 C++ 源码来自课程提供的 `mnplt_sim-main.zip`，其 [package.xml](mnplt_sim-main/package.xml) 尚未给出明确的许可证。手册使用 [KaTeX](vision_grasp/tools/katex/LICENSE)。第三方代码和素材保留原有声明。
