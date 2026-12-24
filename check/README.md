# 原始动力学库与双臂预定位验证

本页记录项目初期的无接触实验。当前视觉抓取入口见[项目首页](../README.md)。以下命令均在仓库根目录完成 `./setup.sh` 后执行。

**可以复用压缩包里的运动学和动力学计算。压缩包没有提供完整的规划器和双臂任务控制器。** 本目录的独立原型已经调用这些 C++ 函数，在原版 MuJoCo 场景中完成了一次双臂无接触预定位。逆运动学求解、轨迹、双臂闭环和接口都是本次补写的。测试保留两颗卫星的自由漂浮基座，手指保持张开。

## 复现实验

```bash
./run.sh
```

默认无界面，运行 15 秒仿真时间，末行应出现 `PASS`。[参考结果](reference/approach.log)保留了首次运行的概要。每次运行会将新结果写入 `logs/approach.log` 和 `logs/approach.csv`。有可用图形桌面时可执行 `./run.sh --viewer`。当前环境没有图形显示，本次仅验证了无界面路径。

```bash
# 对照试验，直接转腕接近，会在首次接触时停止
./run.sh --direct
# 初始状态和 100 组随机状态的 C++ 与 MuJoCo 对照
OPENBLAS_NUM_THREADS=1 .venv/bin/python check/model.py
# 仓库 main.py 的四种参数组合，仅替代显示和实时等待
.venv/bin/python check/scene.py
# 如修改了 C++，可重编译原程序和本地接口
bash check/build.sh
# 限步运行压缩包示例，随后复现原始代码的已知错误
.venv/bin/python check/original.py
bash check/diagnose.sh
```

最后一项是诊断，预期会打印原始代码的惯量偏差、AddressSanitizer 报错和三个链接错误。不要将原程序的无限循环入口当作日常运行命令。

## 检查对象和环境

- 原包为 `mnplt_sim-main.zip`，SHA-256 为 `f3d981d3695ed1a23190dad469cad983155c83aeabb3ebdf0c919ee78334d047`。压缩校验通过，原始解压时对照了 101 个文件。[源码目录](../mnplt_sim-main/) 已移除两个 CAD 导出日志。
- 仓库为 [xiaoyue-23/space-robot](https://github.com/xiaoyue-23/space-robot/tree/876bbf389f4c572b39de5a8de84babda217c706a)，本地目录为 [space-robot](../space-robot/)。检查完成时 Git 工作区干净。适配和验证代码在本目录下。
- 本机使用 Ubuntu 22.04、GCC 11.4、CMake 3.22.1、Python 3.12.3、MuJoCo 3.17.0、NumPy 1.26.4。Eigen 3.4 和 TinyXML2 9 解包在 `deps/usr`，Python 依赖安装在 `.venv`，版本见 [requirements.txt](../requirements.txt)。使用默认非 ROS 构建，未验证 ROS 2 或 RViz。
- [原场景入口](../space-robot/main.py) 的默认、`--demo`、`--folded`、两者组合各无界面运行 15 秒，无 MuJoCo 警告，见[场景测试](reference/scene.log)。下面的双臂试验仅使用默认初始姿态、太阳翼展开、目标初始静止的场景。

## 原包的可用范围

| 检查项 | 证据和判断 |
|---|---|
| 构建和样例 | 补齐依赖后原版主程序编译通过。4 关节、7 关节和两份 14 关节 URDF 各跑 2,000 步，时间步 1 ms，五类日志均为有限数。见[样例日志](reference/original.log)。 |
| 规划与控制 | [controller.cc](../mnplt_sim-main/src/controller.cc) 第 3–10 行仅为索引 1、2 写入正弦输入。PD 代码已注释。源码提供正逆动力学、雅可比等计算，没有找到从目标位姿生成轨迹、避障和双臂闭环跟踪的完整实现。 |
| 原始惯量投影 | [dynamic_wrapper.cpp](../mnplt_sim-main/src/wrapper/dynamic_wrapper.cpp) 第 61–69 行没有将 Identity() 的结果赋回矩阵，还将平移写入第 0 列，覆盖旋转。默认双臂第一步中，14 根连杆的惯量与 R I Rᵀ 比较，Frobenius 相对误差约 82%–193%。这是单个连杆的投影偏差，不能当作轨迹误差。见[数值](reference/inertia.csv)。若继续用原积分器，应用 setIdentity() 并将平移写入 block<3,1>(0,3)。 |
| 三关节样例 | [main.cc](../mnplt_sim-main/src/main.cc) 第 73 行固定读取第 4 个执行器，SC_3DoF.urdf 触发[越界读取](reference/asan.log)。应按实际长度遍历。程序还应在 URDF 失败时退出，限制运行步数。第 85–86 行记录的是最后一个连杆的质心，不能代表双臂的两个夹爪中心。 |
| 可链接接口 | [urdf2robot.h](../mnplt_sim-main/include/urdf2robot.h) 第 43、45 行的 load_serialDHrobot 和 load_serial_urdfrobot 未找到实现。第 118 行 CIM 的多个引用缺少与[定义](../mnplt_sim-main/src/dynamics/CIM.cpp)对应的 const。独立[链接测试](reference/api.log)确认三项失败。原主程序和本原型都不调用它们。 |
| 模型和执行器 | 原双臂 URDF 基座约 1,493.2 kg，首关节在 (0.8, ±0.8, 2.1) m。MuJoCo 服务星主体含太阳翼 600 kg，安装座在 (0.9, ±0.55, 0) m，整颗服务星含臂约 642.31 kg。原 w.ctrl 驱动电机和弹簧，MuJoCo 手臂 ctrl 接收目标角度。直接复制参数、下标或控制值都会出错。 |

## 原型的接入方法

1. **只用 MuJoCo 推进状态。** [场景 XML](../space-robot/satellite_dual_arm.xml) 的时间步为 5 ms、零重力，两个自由基座共 12 个速度自由度，加上 14 个臂关节、6 个手指关节和 6 个太阳翼关节，共 38 个速度自由度、40 个位置分量、26 个执行器。本场景从 0 开始计数，太阳翼占 0–5，左臂占 6–12，右臂占 16–22。代码按名字查询实际索引，每步仅给 14 个手臂位置执行器写目标角，初始设姿后由 mj_step 推进。
2. **从编译后的模型生成计算参数。** [model.py](model.py) 按平行轴定理合并固定件，保留服务星自由基座、双臂和 6 个活动手指。生成的 `build/servicer.urdf` 仅供本 C++ 计算使用，关节范围、电机、接触、目标星及太阳翼仍由 MuJoCo 管理。该导出器针对当前树结构和零偏置转动关节。
3. **从 Python 调用原 C++ 函数。** [bridge.cpp](bridge.cpp) 处理基座原点与质心、角速度与线速度顺序、夹爪中心偏移，调用原 Kinematics、DiffKinematics、Jacob、MCB、GIM、ID 等，按旋转矩阵直接投影惯量。Python 补入转子等效惯量。未调用有问题的原 step()，也没有同时运行两个仿真器。
4. **新增规划与控制。** [demo.py](demo.py) 先求名义逆运动学解，做 8 秒五次多项式关节运动，转腕目标设在盘中心前方 18 cm。前馈力矩按位置伺服增益换算为目标角修正。再用 4 秒调整到 10 cm，保持 3 秒。在初始零动量、无接触条件下，以广义雅可比 Jm − J0 H00⁻¹ H0m 补偿基座运动，联合控制双侧夹爪中心位置与接近轴，未约束绕该轴的滚转角。
5. **独立核对。** [对照结果](reference/compare.log) 包含初始状态和 100 组随机基座位姿、关节位置及速度。两夹爪位置最大分量差 2.0×10⁻¹⁵ m，雅可比最大元素差 2.45×10⁻¹⁵ 以内，服务星质量矩阵最大相对差 1.11×10⁻⁸ 以内，速度偏置力最大分量差 2.28×10⁻⁷ 以内。对照针对无约束刚体计算，未覆盖原 FD 积分链或接触求解。

## 验证结果

[直接转腕接近](reference/direct.log) 在 5.925 秒发生左手第一指垫与左盘的提前接触。分段动作在 3,000 个仿真步中没有触发已建模接触、MuJoCo 警告或手臂关节越限，基座最大转角约 1.166°。模型中部分几何体关闭了碰撞，单条路径通过不能证明任意初态都能避障。

| 以 MuJoCo 夹爪中心测量 | 左臂 | 右臂 |
|---|---:|---:|
| 预定位目标坐标，m | (1.92, 0.29, −0.20) | (1.92, −0.29, −0.20) |
| 接近结束时的位置误差，12 s | 0.439 mm | 0.581 mm |
| 保持至 15 s 的位置误差 | 0.0137 mm | 0.0144 mm |
| 最后 1 s 最大位置误差 | 0.0171 mm | 0.0182 mm |

距离是**夹爪中心到捕获盘中心沿法向的预留距离**，并非指尖间隙。表中误差相对预定位点计算。测试用仿真真值反馈，无法据此推断实物精度或抓取成功率。

接触、闭合和抓后保持参见[视觉抓取](../vision_grasp/README.md)和[分阶段视觉](../staged_vision/README.md)。
