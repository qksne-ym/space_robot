# 视觉引导的自由漂浮双臂动态抓取

在第二版基础上增加的[分阶段 RGB-D 抓取](../staged_vision/README.md)使用同一套规划控制和独立评分。运行 `./staged_vision/run.sh` 可观察面板与双盘的联合定位，配对实验见[验证记录](../staged_vision/validation.md)。

首次使用请按[安装说明](../README.md#安装)运行 `./setup.sh`。下文命令均从项目根目录执行。两颗卫星均自由漂浮。当前任务是让两只三指夹爪跟踪已知双盘，在运动中闭合，并在外部小扰动下保持 5 秒。

## 先看第二版

已经完成第一版的读者可以从[双录像对照](横移对照.html)、[第八讲](学习手册.html#chapter-08)、[第二版复盘](第二版抓取复盘.html)和[配对实验](results/v2/comparison.html)开始。按下文命令生成 `space_grasp_study_v2.zip` 后完整解压，双击 index.html，不需要从外网访问服务器。手册、双录像对照和实验对比支持单文件阅读，含外部视频引用的复盘页面要保留同级目录结构。

### 运行和接入

~~~bash
# 纯横移。--static 清掉默认运动，随后只赋指定速度
./grasp_v2.sh --static --velocity 0 20 0 --seed 0 --out vision_grasp/results/my_v20
# 纯偏航。命令行使用度每秒
./grasp_v2.sh --static --omega 0 0 1 --seed 0 --out vision_grasp/results/my_yaw
# 模拟位姿抖动。默认复合运动
./grasp_v2.sh --noise-mm 5 --noise-deg 2 --seed 0 --out vision_grasp/results/my_noise
# 不需要相机或图形环境，复现已归档的第二版图像联调消息
./grasp_v2.sh --extended --mode replay \
  --replay vision_grasp/results/v2/live/observations.jsonl --out vision_grasp/results/my_v2_replay
# 本机 RGB-D 渲染、独立视觉进程、异步窗口搜索与控制
./vision_grasp/live_v2.sh vision_grasp/results/my_live_v2
~~~

第二版控制入口为 [v2.py](v2.py)，默认写到 results/latest_v2。先看 summary.json 的 success、events、planning_jobs、early_contact，再读 guidance.csv 的 sigma10、feed_fraction、radial_mm、radial_3sigma_mm、predicted_mm 和 clear。接近段之外的推进字段可能保留上次读数。只跟踪到盘前用 --task track。用 --variant 选择 full、guard、redundancy、timing、multi_seed 或 no_mpc。实验输出请另选目录，避免覆盖归档。

对接同学程序沿用[视觉协议](../vision_grasp_plan/vision_interface.md)、[三条示例消息](../vision_grasp_plan/pose_examples.jsonl)和[图像联调教程](docs/03_图像联调.md)。同学作为 PUB 在本机 5559 发布位姿。若还要订阅仿真 RGB-D，控制端在 5560 发图，运行下列命令。该模式下无需同时启动 live_v2.sh 的示例识别进程。对方独立采图时去掉 --publish 及地址。首次接入请确认时钟、外参、米制、xyzw 和曝光时间，并用 --task track 测试预抓取跟踪。

~~~bash
./grasp_v2.sh --extended --mode zmq --endpoint tcp://127.0.0.1:5559 \
  --publish tcp://127.0.0.1:5560 --task track --out vision_grasp/results/my_external
~~~

第二版保留第一版中的已知盘心、接近轴和六指柔顺控制，新增事件触发的抓取时机与构型搜索、预演、置信度判据、冗余控制、短时碰撞检查、局部推进 MPC 和带条件的触觉几何修正。图像验证使用项目内的仿真识别示例。未收到同学的真实样本，未验证实机、未知外形和任意翻滚。控制周期目标为 5 ms，实测仍有超期。

### 数据校验与复建

~~~bash
export OPENBLAS_NUM_THREADS=1
.venv/bin/python -m vision_grasp.evaluation.verify
.venv/bin/python -m vision_grasp.evaluation.verify_v2 \
  --live vision_grasp/results/v2/live --replay vision_grasp/results/v2/replay
.venv/bin/python -m vision_grasp.evaluation.original_stress
FULL_GRASP_TESTS=1 .venv/bin/python -m unittest discover -s vision_grasp/tests -v
~~~

复现实验看[第十三讲](docs/13_第二版实验与性能分析.md)。下面的命令使用已保存的批次与视频重建各页面。生成手册和离线学习包需先执行 `./setup.sh --with-docs`。工程包包含模型和安装脚本，首次安装会下载缺少的依赖。

~~~bash
.venv/bin/python -m vision_grasp.tools.build_comparison
.venv/bin/python -m vision_grasp.tools.build_pair
.venv/bin/python -m vision_grasp.tools.build_v2_replay
.venv/bin/python vision_grasp/tools/build_book.py
.venv/bin/python -m vision_grasp.tools.export_study_v2
~~~

### Git 版本

`main` 是整理后的可运行版本，包含第一版、第二版和分阶段视觉入口。场景子模块固定在 `876bbf389f4c572b39de5a8de84babda217c706a`。下列版本比较仅适用于保留了 `grasp-v1`、`grasp-v2` 标签的开发仓库。只克隆发布分支时，可直接阅读[两版实验分析](docs/13_第二版实验与性能分析.md)。

~~~bash
git log --oneline --decorate --graph --all
git diff --stat grasp-v1..grasp-v2 -- vision_grasp/planning vision_grasp/control vision_grasp/task vision_grasp/estimation
git show grasp-v1:vision_grasp/docs/07_验收与实践.md
~~~

## 第一版资料

**推荐阅读顺序**　[交互复盘](抓取复盘.html) · [学习手册](学习手册.html) · [验收与失败实例](docs/07_验收与实践.md) · [视觉联调协议](../vision_grasp_plan/vision_interface.md)

复盘页可拖动时间、点击阶段、查看每根手指受力和两手误差。播放视频时请保留 results/live/capture.mp4 的相对路径。也可以[单独播放录像](results/live/capture.mp4)。学习手册的正文、图片和数学公式可以作为单文件离线阅读。代码、日志和录像链接需要保留工程目录。

## 第一版运行与对照

安装完成后，按目的选择一条命令即可。默认无窗口，可在有图形桌面的机器上为 grasp.sh 追加 --viewer。输出目录相对于项目根目录，重复使用同一目录会更新里面的实验记录。

~~~bash

# 初始静止的自由目标
./grasp.sh --static --extended --out vision_grasp/results/my_static

# 仅同步跟踪到盘前 100 mm
./grasp.sh --task track --out vision_grasp/results/my_track

# 运动目标和带延迟、噪声的模拟位姿
./grasp.sh --extended --out vision_grasp/results/my_dynamic

# 由仿真图像估计目标，两个进程按墙钟联调
./vision_grasp/live.sh vision_grasp/results/my_live

# 按控制端的收帧时刻回放，不需要图像渲染设备
./grasp.sh --mode replay --extended \
  --replay vision_grasp/results/live/observations.jsonl \
  --out vision_grasp/results/my_replay

# 把刚才的物理结果做成带六指载荷的视频
.venv/bin/python -m vision_grasp.evaluation.render --dir vision_grasp/results/my_replay
~~~

直接运行 ./grasp.sh 默认写入 results/latest，./vision_grasp/live.sh 默认写入 results/latest_live，两者都在 vision_grasp 下。旧入口 ./run.sh 只用于早期的无接触预定位对照。新程序不需要 ROS。可用 ./grasp.sh --help 查看全部参数。

| 输出文件 | 用处 |
|---|---|
| summary.json | success、失败原因、阶段时刻、完整配置、接触质量、耗时分位 |
| observations.jsonl | 收到的视觉消息和接收时刻，供确定性回放 |
| metrics.csv | 每个控制时刻的目标估计误差、末端误差、滑移、耗时、六指载荷 |
| trajectory.npz | 仿真时刻、全模型 qpos、阶段和六指法向力，用于复盘 |
| 双进程运行另有 vision.log、sent.jsonl、frame.npz | 视觉端状态、发出的位姿、首张 RGB-D 样本和标定 |

## 与同学接入

先看[视觉协议](../vision_grasp_plan/vision_interface.md)、[三条格式样例](../vision_grasp_plan/pose_examples.jsonl)和[实际收到的消息](results/live/observations.jsonl)。默认建议发送时间戳和目标本体位姿。还支持同帧的左右抓取盘或已补偿的 TCP。单个没有滚转信息的圆盘不足以恢复整个刚体姿态。

先单独启动同学的视觉进程，用 [image_stream.py](perception/image_stream.py) 做适配模板。仿真端在 5560 端口发布 RGB-D，视觉程序在 5559 端口发布一条单段 UTF-8 JSON 位姿。保留图像附带的 episode、seq、clock 和 capture_ns。默认 episode 为 sim01，目标 sat1，坐标可用 camera_optical、base、world，位置用米，四元数为 xyzw。控制端执行以下命令。

~~~bash
./grasp.sh --mode zmq --extended --task track --static \
   --publish tcp://127.0.0.1:5560 --endpoint tcp://127.0.0.1:5559 \
   --out vision_grasp/results/partner_track
~~~

确认静止跟踪后先去掉 --static 验证运动跟踪，再去掉 --task track 试抓。目标位姿已由外部独立提供时可省略 --publish。不要同时运行 live.sh 和同学的发布进程，以免重复占用端口。完整替换步骤在[图像联调](docs/03_图像联调.md)。外部实物相机的时钟校正、外参和真实噪声需要另行标定。

## 本次交付的范围

- 保留原始 mnplt_sim-main 和 space-robot。复用 [C++ 接口](../check/bridge.cpp)和[模型转换](../check/model.py)提供正运动学、雅可比、广义质量及逆动力学偏置。物理积分交给 MuJoCo，避开原压缩包中有问题的积分路径。
- [独立接收器](perception/vision_receiver.py)与[估计器](estimation/target_filter.py)按采图时刻校正，预测 200 Hz 控制所需的当前状态。约 20 Hz 更新几何和转腕重规划判据。近场每个控制周期更新双臂目标与约束速度解。
- [规划器](planning/grasp_planner.py)优先尝试盘前 150 mm，加入腕部包络后调整了初始方案中的 180 mm。接近退距最终为 27.5534 mm。[控制器](control/arm_controller.py)处理浮动基座和接触切换。[状态机](task/grasp_fsm.py)负责同步、接近、独立手指力控、导纳、保持、失联处理和重试。
- [模拟视觉](perception/mock_vision.py)适合扫描测量误差。[图像示例](perception/image_pose.py)用仿真 RGB-D、已知面板颜色和尺寸估算本体。图像识别没有使用仿真分割编号。目标位姿真值用于合成观测和独立评测。没有锁定基座或焊接抓取。
- [验收记录](results/verification.json)包含 400/400 次基准成功和 28/40 次压力测试成功，后者包含完全失明与不可达的负对照。[完整说明](docs/07_验收与实践.md)列出了所有失败组。样例图像联调为软实时，部分周期超过 5 ms。适用范围为当前已知双盘几何和慢速近场目标。尚未接入同学的实际识别器。

## 教程目录

| 章节 | 可以动手做的实验 |
|---|---|
| [00　从一次抓取开始](docs/00_从一次抓取开始.md) | 跟着时刻表读一次完整仿真 |
| [01　基础与动力学](docs/01_基础与动力学.md) | 算基座反作用和 C++ 与 MuJoCo 的加速度差 |
| [02　视觉与估计](docs/02_视觉与估计.md) | 在运动相机下做历史校正和误差状态滤波 |
| [03　图像联调](docs/03_图像联调.md) | 从 RGB-D 恢复目标位姿，替换图像识别器 |
| [04　滚动规划与伺服](docs/04_滚动规划与伺服.md) | 手算双盘速度，验证五次换轨连续性和速度 QP |
| [05　避障与约束](docs/05_避障与约束.md) | 重现提前碰盘及避障速度修正 |
| [06　接触与稳定保持](docs/06_接触与稳定保持.md) | 推导退距，扫描夹爪深度、偏心和力 |
| [07　验收与实践](docs/07_验收与实践.md) | 重放、读误差曲线、验证原始记录和失败原因 |

## 重建与验证

从完整工程包或 Git 工作区的根目录运行以下命令。环境要求、无管理员权限安装和调试方法见[项目首页](../README.md)。

~~~bash
./setup.sh
./grasp.sh --static --out runs/first
./scripts/verify.sh
./scripts/verify.sh --full
~~~

运行 `./scripts/verify.sh` 只核对已保存的批量数据、回放和视频。附加 `--full` 后会启动两套回归测试，需要 OpenGL。仅在编辑教程后才需重建 HTML。

~~~bash
./setup.sh --with-docs
.venv/bin/python vision_grasp/tools/build_dashboard.py
.venv/bin/python vision_grasp/tools/build_book.py
.venv/bin/python -m vision_grasp.tools.export_study_v2
~~~
