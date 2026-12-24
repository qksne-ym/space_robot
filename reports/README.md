# 课程报告与数据索引

[面向非协作目标的空间机器人双臂视觉引导抓取（PDF）](space_robot_course_report.pdf) · [Word 版](space_robot_course_report.docx)

报告保留提交时的内容。整理工程后，附录中的历史日志与当前运行输出分开存放。

| 报告中使用的记录 | 当前文件 |
|---|---|
| 动力学对照 `logs/compare.log` 和 `logs/inertia.csv` | [模型对照](../check/reference/compare.log) · [惯量误差](../check/reference/inertia.csv) · [适配方法](../check/README.md) |
| 两版对照、消融和原始压力测试 | [对比表](../vision_grasp/results/v2/comparison.csv) · [40 次压力测试](../vision_grasp/results/v2/original_stress/) · [完整性校验](../vision_grasp/results/v2/verification.json) |
| 高速偏航和视觉估计 | [偏航工况](../vision_grasp/results/v2/yaw_exploration.json) · [估计结果](../vision_grasp/results/v2/estimation/summary.json) |
| 分阶段视觉 | [1,105 帧同帧比较](frames.json) · [12 组工况的配对结果](paired/comparison.json) · [实时复测和复现步骤](../staged_vision/validation.md) |

同帧比较衡量定位误差。配对测试分别运行仅用面板和融合盘面两种闭环，以保留各自动作引起的遮挡变化。这两组数据与控制器的 2,500 次历史对照分开统计。

报告中的原型相机评估引用独立工程 `space_vision_review`。该工程及其原始相机数据单独保存，当前抓取程序无需安装它。
