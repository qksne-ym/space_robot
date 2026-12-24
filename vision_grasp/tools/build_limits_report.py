"""Build a standalone supplement using the measured simulation diagnostics."""
import re
from pathlib import Path

root=Path(__file__).resolve().parents[2]
def trace(name,side):
    raw=(root/'check/reference'/f'{name}-baseline.log').read_text()
    rows=[]
    for t,e in re.findall(r'^t([\d.]+) (?:APPROACH|RELEASE) rad\[([^\]]+)\]',raw,re.M):
        rows.append((float(t),float(e.split()[side])))
    return rows
def x(t):return 72+(t-9)*59
def y(v):return 390-v*6.7
def line(x1,y1,x2,y2,color='#d8e4e8',style=''):
    return f'<line x1="{x1}" x2="{x2}" y1="{y1}" y2="{y2}" stroke="{color}" {style}/>'
def text(x,y,s,color='#425c70',align='middle'):
    return f'<text x="{x}" y="{y}" text-anchor="{align}" fill="{color}">{s}</text>'
svg='<svg viewBox="0 0 916 456" role="img" aria-label="横移20毫米每秒与偏航1度每秒在慢速接近阶段的横向误差" xmlns="http://www.w3.org/2000/svg">'
svg+=text(12,26,'横向误差（mm）',align='start')
for n in (0,10,20,30,40,50):
    svg+=line(72,y(n),839,y(n))+text(54,y(n)+5,n,align='end')
for n in range(10,23,2):
    svg+=text(x(n),415,n)
svg+=text(460,445,'仿真时间（秒）')
for n,lab in [(3,'闭合门槛 3 mm'),(19,'张开时单侧净余量 19 mm')]:
    svg+=line(72,y(n),839,y(n),'#8b6372','stroke-dasharray="6 5"')+text(85,y(n)-8,lab,'#755364','start')
for case,side,color,label in [('v20',1,'#ab4e17','横移 · 右手'),('yaw1',0,'#006f78','偏航 · 左手')]:
    data=trace(case,side)
    coords=' '.join(f'{x(t):.1f},{y(e):.1f}' for t,e in data)
    svg+=f'<polyline points="{coords}" stroke="{color}" stroke-width="3.5" fill="none" stroke-linejoin="round"/>'
    for t,e in data:
        svg+=f'<circle cx="{x(t):.1f}" cy="{y(e):.1f}" r="3.2" fill="{color}"><title>{label}　{t:.3f} 秒　{e:.2f} mm</title></circle>'
    t,e=data[-1]
    svg+=text(x(t)+9,y(e)-15,f'{label}　{e:.2f} mm',color,'end')
svg+='</svg>'
page="""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>12 次未抓取的原因 · 双臂抓取实验证据</title>
<style>body{max-width:900px;margin:auto;padding:34px 5vw 80px;color:#163045;font:17px/1.8 system-ui,sans-serif}
h1,h2,h3{line-height:1.4}h1{font-size:clamp(25px,5vw,35px)}h2{margin-top:35px;font-size:23px}
small,b{color:#00676b}figure{margin:24px 0;padding:12px;border:1px solid #d7e5e6;border-radius:10px;background:#fafcfc}svg{display:block;width:100%;font-size:17px;font-weight:560}
figcaption{font-size:15px;color:#405e72}aside{background:#f0f8f7;padding:15px 20px;border-left:4px solid #137878}
li{margin:10px 0}h3{font-size:19px}p{margin:12px 0}
@media print{figure,aside{break-inside:avoid}h2,h3{break-after:avoid}}</style>
<body><small>视觉引导的空间双臂抓取　/　第七讲补充实验</small>
<h1>为什么能追上目标，却在最后几厘米碰到盘？</h1>
<aside>40 次压力测试中 28 次抓稳。余下 12 次都没有进入正式收指阶段。其中 4 次是刻意设置的不可达或全盲对照，4 次未能通过初始规划或同步，另 4 次在接近途中提前接触。不能把它们合并解释成夹爪力量不足。</aside>
<h2>一、从相同的接近起点看两种失败</h2>
<p>两次复现实验均取随机种子 0。9.255 秒开始慢速接近，起初每只手与盘同步得很好。之后一侧手臂的构型越来越不利于沿目标要求的方向运动。想象把肘几乎伸直再沿手臂方向推手掌，关节动了很多，手掌只前进很少。这种现象在机器人学中叫接近奇异位形。</p>
<figure>"""+svg+"""<figcaption>图中是相对于控制器估计参考点、垂直于接近轴的误差，每 0.5 秒采样一次并补上首次触碰时刻。上方虚线是简化的同轴张开几何余量，实际接触还和倾角、轴向距离、手指分布有关。下方虚线是允许开始闭合的条件之一。把鼠标停在数据点上可看读数。</figcaption></figure>
<p><b>沿 Y 轴 20 mm/s。</b>右手横向误差从 9.5 秒的 0.17 mm 上升到 15 秒的 15.41 mm。此时任务雅可比最小有效奇异值已从 0.0788 减至 0.0014，最近的关节限位仍有约 0.68 rad。之后才出现关节限位和限速约束。20.45 秒时右手误差 44.94 mm，倾角 15.54°，右手第一指提前碰盘。</p>
<p><b>仅绕 Z 轴 1°/s。</b>左手的最小有效运动能力也在下降。双臂任务矩阵的第十个奇异值从 9.5 秒的 0.0812 降到 15.5 秒的 0.0028。21.42 秒左手误差 32.43 mm，倾角 9.11°，第二指提前接触。该组的接近段没有触发关节限位或限速约束。</p>
<h3>为什么没有及时停止？</h3>
<p>当前程序用横向 3 mm、轴向 2 mm 等条件判断能否收指。接近进度主要由时间和观测新鲜度推进，误差变大时，程序会禁止收指，却仍可能继续缩短退距。按标称速度走完进给之后，还要等待对准，目标在这段时间里仍然运动。指垫可能在手掌尚未对齐时撞上盘缘。</p>
<h3>怎样区分测量问题与路径问题？</h3>
<ul><li>将两组模拟视觉改为零噪声、零延迟，仍分别于 20.475 秒和 21.455 秒提前触碰。接近阶段几何避障不等式也没有成为限制因素。</li>
<li>固定提前触碰瞬间的基座和另一条臂，用 40 组不同初值求失准手臂的静态逆解，分别有 19 组和 18 组通过限位、目标误差和当前几何裕量筛查。同侧指垫与盘允许接触。这说明当时另有可行关节姿态，尚不能证明存在一整段可安全切换的自由漂浮轨迹。</li></ul>
<h2>二、纯偏航 3°/s 为什么直接终止？</h2>
<p>每个盘绕目标 Z 轴转动的半径约 0.694 m，3°/s 对应盘心切向速度约 36.3 mm/s。在等待转腕所需的 5.4 秒里，它还会转过 16.2°。程序用两个转腕时长和四种退距搜索。两次试验在 0.4 秒时各有 8 个候选，均未通过双臂逆解，尚未进入路径碰撞检查。把单次逆解的迭代上限从 30 增至 120 仍未通过初始规划。这是当前搜索范围和求解策略下的结果。</p>
<h2>三、5 mm 与 2° 的测量噪声为何影响很大？</h2>
<p>目标中心到抓取盘约 0.72 m。垂直于该力臂的 2° 角误差能带来约 0.72 × 0.0349 = 0.025 m 的盘心误差，已经超过单侧 19 mm 的净余量。这里给的是单次角偏差的几何量级，实际滤波后的误差取决于历史数据。</p>
<ul><li><b>种子 0。</b>前 8 帧全部采用，但短时间内估计的角速度误差经 5.4 秒外推放大。仅在离线诊断中换用真实瞬时角速度，初始规划就可以通过。仅换用真实线速度仍失败。</li>
<li><b>种子 1。</b>280 条测量都被接收采用。同步阶段共 1000 个控制周期，考虑位置、姿态不确定性、短时相对运动和固定余量后，轴向总预算最小仍为 17.17 mm，高于允许的 11 mm。故一直没有得到闭合所需的可靠对准状态。</li></ul>
<h2>四、如何使用这些结论</h2>
<p>另 4 次为目标沿 X 多偏移 2 m 和完全无测量各两次。前者无法通过双臂规划，后者一直留在搜索阶段。这两组用于确认系统能拒绝不具备条件的任务。</p>
<aside>优先研究接近阶段的误差联锁和整段轨迹的可操作性预检，再测试多初值逆解与基于估计置信度的转腕时机。不要把单个测试点当成通用速度上限。每种压力工况只有 2 次，图中每种仅展示种子 0 的诊断结果。此次复核没有修改正式控制参数。</aside>
</body></html>"""
(root/'vision_grasp/docs/压力测试诊断.html').write_text(page,encoding='utf8')
