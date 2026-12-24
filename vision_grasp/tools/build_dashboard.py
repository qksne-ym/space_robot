"""用标准库构建中文抓取复盘。重新运行 live 仿真后，再运行本脚本。"""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "results" / "live"
OUT = ROOT / "抓取复盘.html"
FORCES = [arm + str(i) + "_N" for arm in ("left", "right") for i in range(1, 4)]


def load():
    summary = json.loads((LIVE / "summary.json").read_text(encoding="utf8"))
    with (LIVE / "metrics.csv").open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("需要启用 detail 记录每一拍")
    data = {}
    for key in rows[0]:
        if key == "stage":
            data[key] = [row[key] for row in rows]
        else:
            data[key] = [round(v, 8) if math.isfinite(v) else None
                         for v in (float(row[key]) for row in rows)]
    dt = summary["config"]["sample_s"]
    t = data["time_s"]
    if any(abs(i * dt - v) > 1e-6 for i, v in enumerate(t)) or abs(t[-1] - summary["sim_s"]) > 1e-6:
        raise ValueError("时间戳和汇总不一致，请核对数据来源")
    events = [i for i in range(len(t)) if not i or data["stage"][i] != data["stage"][i-1]]
    for event in summary["events"]:
        index = round(event["t"] / dt)
        if index not in events or data["stage"][index] != event["stage"]:
            raise ValueError(f"阶段不一致 {event}")
    pulse = [i for i, v in enumerate(data["pulse"]) if v]
    if abs(len(pulse)*dt*summary["config"]["push"] - summary["test_impulse_Ns"]) > 1e-5:
        raise ValueError("扰动冲量和汇总不一致")
    data["force"] = [data.pop(k) for k in FORCES]
    return dict(d=data, s=summary, events=events, pulse=pulse)


PAGE = r'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>空间机器人 · 双臂抓取复盘</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#edf3f6;color:#173552;font:15px/1.65 system-ui,"Noto Sans CJK SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1530px;padding:24px 3vw 60px;margin:auto}h1,h2,p{margin:0}h1{font-size:28px;letter-spacing:.05em}
h2{font-size:17px;margin-bottom:10px}small,p,.sub{font-size:13px;color:#546b80}a{color:#046c73}
header,.row,.heading,.bar{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
header{margin-bottom:18px}header span{color:#04756e;font-weight:700;letter-spacing:.14em;font-size:12px}
#status,#phase{padding:6px 12px;border-radius:8px;color:#006857;background:#d6f4eb;font-weight:700}
section{background:white;border-radius:13px;padding:18px;border:1px solid #dce7eb;margin-top:14px;min-width:0}
.grid{display:grid;grid-template-columns:minmax(0,1.65fr) minmax(400px,1fr);gap:16px;align-items:start}
video,#empty{display:block;width:100%;aspect-ratio:16/9;background:#10293d;border-radius:9px;color:white}
#empty{display:grid;place-content:center;text-align:center;padding:20px}[hidden]{display:none!important}
button,select{font:inherit;font-size:13px;border:1px solid #d2dfe6;background:#f8fafb;color:#234961;cursor:pointer;padding:6px 10px;border-radius:7px}
button:hover,button.on,#play{background:#056b70;color:white;border-color:#056b70}#play{min-width:70px}
.bar{margin-top:14px;justify-content:flex-start;gap:6px}#time{margin-left:auto;font-size:20px;font-weight:700}
input{display:block;width:100%;margin:12px 0;accent-color:#087c78;cursor:pointer}
#stages{display:grid;grid-template-columns:repeat(auto-fit,minmax(76px,1fr));gap:5px;margin-bottom:12px}
#stages button{line-height:1.5;padding:5px}#stages span{display:block;opacity:.85;font-size:12px}
#jump{justify-content:flex-start;margin-bottom:8px}#jump button{color:#844511;border-color:#ecd1b1;background:#fff8ee}
#loads{display:grid;grid-template-columns:1fr 1fr;gap:7px 18px}
.load{display:grid;grid-template-columns:36px 1fr 61px;gap:7px;align-items:center;font-size:13px}
.load b{text-align:right}.track{background:#edf3f5;height:10px;border-radius:5px;overflow:hidden}.track i{display:block;height:100%}
.metrics,.summary{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin:8px 0}
.cell{background:#f2f7f9;border-radius:8px;padding:8px 10px;font-size:12px;color:#536b7f}
.cell strong{display:block;font-size:18px;color:#173552}.cell em{font-style:normal;font-size:12px;font-weight:500}
.summary{grid-template-columns:repeat(6,1fr);margin:0}.summary .cell{background:white;border:1px solid #dce7eb}
.chart{position:relative;margin:8px 0 0 38px;cursor:crosshair;height:136px;border-bottom:1px solid #bdd0db;background:repeating-linear-gradient(white,white calc(25% - 1px),#e0eaf0 calc(25% - 1px),#e0eaf0 25%);touch-action:none}
.chart svg{width:100%;height:100%;overflow:hidden}.chart mark,.chart i{position:absolute;top:0;bottom:0;pointer-events:none}
.chart mark{background:#ffb86055}.chart i{width:2px;background:#182934}.chart span{position:absolute;right:calc(100% + 6px);font-size:11px;color:#586c83}
.axis{display:flex;justify-content:space-between;margin:3px 0 7px 38px;font-size:11px;color:#586c83}
.charts{display:grid;gap:14px;grid-template-columns:repeat(3,minmax(0,1fr))}.charts .chart{height:145px}
label{font-size:13px}#pulse{font-weight:bold;color:#a1500a}details p{margin-top:9px}
summary{cursor:pointer;font-weight:700}#phase{font-size:13px}footer{font-size:13px;margin-top:16px}
@media(max-width:1080px){.grid{grid-template-columns:1fr}.summary,.metrics{grid-template-columns:repeat(3,1fr)}
.charts{grid-template-columns:1fr 1fr}}
@media(max-width:630px){main{padding:12px}.charts,.grid{display:block}.summary,.metrics{grid-template-columns:1fr 1fr}
section{padding:12px}h1{font-size:22px}#loads{grid-template-columns:1fr}.cell strong{font-size:16px}}
</style></head><body><main>
<header><div><span>SPACE ROBOTICS　/　仿真实验</span><h1>空间双臂抓取复盘</h1><p id="meta"></p></div><div id="status"></div></header>
<div id="summary" class="summary"></div>
<div class="grid"><section>
<div class="heading"><h2>轨迹回放</h2><div id="phase"></div></div>
<video id="video" muted playsinline preload="metadata"></video>
<div id="empty" hidden>此设备未能加载本地视频。<br>仍可播放记录、拖动时间轴和检查各通道数据。</div>
<div class="bar"><button id="play">播放</button><button id="back">− 一拍</button><button id="next">＋ 一拍</button>
<select id="speed" aria-label="倍速"><option value=".1">0.1×</option><option value=".25">0.25×</option><option value=".5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select>
<div id="time"></div></div>
<input id="seek" type="range" min="0" step="1" value="0" aria-label="仿真时间">
<div id="stages"></div><div id="jump" class="row"></div>
<p id="sync"></p></section>
<div><section><div class="heading"><h2>六指法向载荷 · N</h2><div id="pulse"></div></div>
<div id="loads"></div><div id="forceplot"></div>
<p id="loadNote"></p></section>
<section><h2>当前采样值</h2><div id="values" class="metrics"></div>
<p>— 表示暂无估计、尚未进入保持阶段或本拍未规划。点击任一曲线，可跳到对应时刻。</p></section></div></div>
<div class="charts" id="charts"></div>
<section><details open><summary>如何判断这次抓取是否稳定</summary><div id="explain"></div></details></section>
<footer>本页读取生成时内嵌的数据。原始文件　<a href="results/live/metrics.csv">逐拍指标</a>　<a href="results/live/summary.json">实验摘要</a>　<a href="results/live/capture.mp4">本地视频</a></footer>
</main><script>
const {s,d,events,pulse}=__DATA__;
const $=id=>document.getElementById(id), c=s.config, dt=c.sample_s, t=d.time_s, end=t.length-1;
const stage={SEARCH:'搜索',TURN:'转腕',MATCH:'预抓取',SYNC:'速度同步',APPROACH:'接近',CLOSE:'合拢',HOLD:'保持',DONE:'完成',ABORT:'中止',RETREAT:'回撤'};
const colors=['#00675d','#079e93','#428908','#31579f','#7756b6','#ba5588'];
const labels=['左 1','左 2','左 3','右 1','右 2','右 3'];
const fmt=(v,n=3)=>v==null?'—':v.toFixed(n);
const cell=(label,val,unit)=>'<div class="cell">'+label+'<strong>'+val+' <em>'+unit+'</em></strong></div>';
$('meta').textContent=c.episode+'　/　'+c.mode.toUpperCase()+'　/　图像 '+c.hz+' Hz　/　采样 '+Math.round(1/dt)+' Hz　/　仿真 '+t[end]+' s';
$('status').textContent=s.success?'✓ 通过本次验收':'未通过 · '+s.failure.join(' / ');
if(!s.success)$('status').style.cssText='background:#fee3da;color:#89370d';
$('summary').innerHTML=cell('六指有效保持',fmt(s.six_pad_s),'s')+cell('最大相对滑移',fmt(s.max_slip_mm,4),'mm')+
 cell('单指峰值',fmt(s.peak_normal_N),'N')+cell('扰动冲量',fmt(s.test_impulse_Ns),'N·s')+
 cell('位置估计 P95',fmt(s.pose_error_mm.p95),'mm')+cell('计算超周期',fmt(100*s.compute_overrun_fraction,2),'%');
$('sync').textContent='时间轴每拍 '+dt*1000+' ms。视频按仿真秒定位，帧率低于采样率，相邻几拍可能显示同一帧。橙色区间表示外力扰动。';
$('loadNote').textContent='条形满量程 '+fmt(c.nominal_force*1.25,1)+' N，单指目标 '+c.nominal_force+' N，最低有效载荷 '+c.min_force+' N。数值和曲线保留实际读数。';
const buttons=[],bars=[],readouts=[],cursors=[];
function button(target,label,i){
 const b=document.createElement('button');b.innerHTML=label;b.onclick=()=>go(i);$(target).append(b);return b;
}
events.forEach(i=>buttons.push(button('stages',(stage[d.stage[i]]||d.stage[i])+'<span>'+fmt(t[i])+' s</span>',i)));
if(s.first_contact_s!=null)button('jump','首次接触 '+fmt(s.first_contact_s)+' s',Math.round(s.first_contact_s/dt));
if(pulse.length){button('jump','施加扰动 '+fmt(t[pulse[0]])+' s',pulse[0]);button('jump','解除扰动',pulse[pulse.length-1]+1);}
for(const j of [0,3,1,4,2,5]){
 const box=document.createElement('div');box.className='load';
 box.innerHTML='<span style="color:'+colors[j]+'">'+labels[j]+'</span><div class="track"><i style="background:'+colors[j]+'"></i></div><b></b>';
 $('loads').append(box);bars[j]=box.querySelector('i');readouts[j]=box.querySelector('b');
}
let pos=0, playing=false, hasVideo=false, clock=0;
const video=$('video'),seek=$('seek');seek.max=end;
function show(i){
 pos=Math.max(0,Math.min(end,Math.round(i)));i=pos;seek.value=i;
 $('time').textContent=fmt(t[i])+' s';
 const st=d.stage[i],held=st==='HOLD'||st==='DONE';
 $('phase').textContent=(stage[st]||st)+' · '+st;
 buttons.forEach((b,j)=>b.classList.toggle('on',i>=events[j]&&(j+1===events.length||i<events[j+1])));
 $('pulse').textContent='世界系 Y 外力　'+fmt(d.pulse[i]*c.push,1)+' N';
 d.force.forEach((arr,j)=>{bars[j].style.width=Math.min(100,80*arr[i]/c.nominal_force)+'%';readouts[j].textContent=fmt(arr[i]);});
 $('values').innerHTML=[
 ['目标位置误差',d.pos_error_mm[i],'mm'],['目标姿态误差',d.att_error_deg[i],'°',4],['视觉帧龄',d.age_ms[i],'ms',1],
 ['左臂 TCP 距离',d.left_tcp_mm[i],'mm'],['右臂 TCP 距离',d.right_tcp_mm[i],'mm'],['最大轴夹角',d.max_axis_deg[i],'°'],
 ['滑移峰值',held?d.slip_mm[i]:null,'mm',4],['转角漂移峰值',held?d.drift_deg[i]:null,'°',4],['基座转角',d.base_deg[i],'°'],
 ['控制与物理',d.control_physics_ms[i],'ms'],['其中规划',d.plan_ms[i]||null,'ms'],['关节最小余量',d.min_margin_rad[i],'rad']
 ].map(([l,v,u,n])=>cell(l,fmt(v,n),u)).join('');
 cursors.forEach(cursor=>cursor.style.left=100*i/end+'%');
}
function plot(target,arrays,inks,limit=0){
 const ymax=Math.max(limit,...arrays.map(a=>a.reduce((m,x)=>Math.max(m,x||0),0)),.00001)*1.05;
 const paths=arrays.map((a,j)=>{
 let next='M',points='';
 a.forEach((v,i)=>{if(v==null){next='M';return;}points+=next+(i*1000/end).toFixed(2)+','+(100-100*v/ymax).toFixed(3);next='L';});
 return '<path d="'+points+'" fill="none" stroke="'+inks[j]+'" stroke-width="1.45" vector-effect="non-scaling-stroke"/>';
 }).join('');
 const band=pulse.length?'<mark style="left:'+100*pulse[0]/end+'%;width:'+100*pulse.length/end+'%"></mark>':'';
 const box=document.createElement('div');box.className='chart';
 box.innerHTML=band+'<span style="top:-6px">'+Number(ymax.toPrecision(3))+'</span><span style="bottom:-6px">0</span>'+
 '<svg viewBox="0 0 1000 100" preserveAspectRatio="none">'+paths+'</svg><i></i>';
 target.append(box);cursors.push(box.querySelector('i'));
 box.insertAdjacentHTML('afterend','<div class="axis">'+[0,.25,.5,.75,1].map(x=>'<span>'+fmt(x*t[end],2)+' s</span>').join('')+'</div>');
 function point(e){const r=box.getBoundingClientRect();go(end*(e.clientX-r.left)/r.width);}
 box.onpointerdown=e=>{box.setPointerCapture(e.pointerId);point(e);};
 box.onpointermove=e=>{if(box.hasPointerCapture(e.pointerId))point(e);};
}
plot($('forceplot'),d.force,colors,c.nominal_force);
for(const [title,desc,arrays] of [
 ['双臂 TCP 距离 · mm','左臂 / 右臂',[d.left_tcp_mm,d.right_tcp_mm]],
 ['目标位置误差 · mm','估计与真值的距离',[d.pos_error_mm]],
 ['目标姿态误差 · °','估计与真值的相对旋转角',[d.att_error_deg]],
 ['保持期滑移峰值 · mm','从保持开始累计最大值',[d.slip_mm]],
 ['视觉帧龄 · ms','当前时刻减去已采纳帧的曝光时刻',[d.age_ms]],
 ['处理耗时 · ms','控制与物理 / 其中规划',[d.control_physics_ms,d.plan_ms]]]){
 const box=document.createElement('section');
 box.innerHTML='<h2>'+title+'</h2><p>'+desc.split(' / ').map((x,i)=>'<span style="color:'+['#00675d','#ba5588'][i]+'">● '+x+'</span>').join('　')+'</p>';
 $('charts').append(box);plot(box,arrays,[colors[0],colors[5]]);
}
function stop(){playing=false;video.pause();$('play').textContent='播放';}
function go(i){
 stop();show(i);
 if(hasVideo)video.currentTime=pos===end?Math.max(0,video.duration-.001):t[pos];
}
function fallback(){
 hasVideo=false;video.hidden=true;$('empty').hidden=false;
 clock=performance.now()-1000*t[pos]/Number($('speed').value);
}
function tick(){
 if(!playing)return;
 const elapsed=hasVideo?video.currentTime:(performance.now()-clock)*Number($('speed').value)/1000;
 const i=Math.round(elapsed/dt);
 if(i!==pos)show(i);
 if(pos===end){
  if(hasVideo)video.currentTime=Math.max(0,video.duration-.001);
  stop();return;
 }
 requestAnimationFrame(tick);
}
$('play').onclick=()=>{
 if(playing){stop();return;}
 if(pos===end)go(0);
 playing=true;$('play').textContent='暂停';
 clock=performance.now()-1000*t[pos]/Number($('speed').value);
 if(hasVideo)video.play().catch(e=>{if(playing&&e.name!=='AbortError')fallback();});
 requestAnimationFrame(tick);
};
$('speed').onchange=()=>{
 clock=performance.now()-1000*t[pos]/Number($('speed').value);
 if(hasVideo)video.playbackRate=Number($('speed').value);
};
seek.oninput=()=>go(+seek.value);
$('back').onclick=()=>go(pos-1);$('next').onclick=()=>go(pos+1);
video.onloadedmetadata=()=>{
 if(Math.abs(video.duration-t[end])>.25){fallback();return;}
 hasVideo=true;video.playbackRate=Number($('speed').value);video.currentTime=t[pos];
 if(playing)video.play().catch(fallback);
};
video.onerror=fallback;video.onended=()=>{stop();show(end);};
video.src='results/live/capture.mp4';
$('explain').innerHTML=[
 '先点“首次接触”，再以 0.1 倍速播放，观察六根手指逐渐分担载荷。进入保持后，每拍同时检查六组有效接触和单指最低载荷。载荷来自上一拍完成的物理求解。六条曲线在稳定段可能重叠。',
 '验收要求有效时间至少占目标保持时长 '+c.hold+' s 的 99%，最长中断不超过 50 ms。实测最长中断 '+fmt(s.longest_dropout_s*1000,1)+' ms，保持期最低单指载荷 '+fmt(s.min_hold_N)+' N，全程单指上限 '+c.max_force+' N。',
 '左、右 TCP 距离按各自工具中心到真实抓取位置计算，已沿目标轴回退 '+fmt(c.depth*1000)+' mm。目标估计误差使用仿真真值评估。最大轴夹角取两臂工具轴与目标轴夹角的较大值。',
 '保持时在目标坐标系内比较双臂相对保持起点的变化，取两臂历次最大值。滑移与转角漂移须分别小于 3 mm 和 2°。本次最大转角漂移 '+fmt(s.max_rotation_drift_deg,4)+'°。外力持续 '+fmt(pulse.length*dt)+' s，冲量按外力乘以持续时间计算。',
 '处理耗时包括感知更新、规划、控制和物理积分，图像采集单列，规划已包含在总计算中。计算超周期统计超过 '+dt*1000+' ms 的采样占比。整拍 P95 为 '+fmt(s.total_tick_ms.p95)+' ms，整拍最长 '+fmt(s.total_tick_ms.max)+' ms，实时调度错过截止时间 '+s.realtime_miss_ticks+' 拍。P95 表示约 95% 的样本不超过该值。一次验收仅反映此工况。',
 '最小关节余量 '+fmt(s.min_joint_margin_rad)+' rad，预测最小间隙 '+fmt(s.min_predicted_clearance_mm)+' mm，意外接触对 '+s.unexpected_contacts.length+' 组。共进行 '+s.planning_updates+' 次规划更新，墙钟用时 '+fmt(s.wall_s)+' s。'
].map(x=>'<p>'+x+'</p>').join('');
show(0);
</script></body></html>'''


if __name__ == "__main__":
    payload = load()
    raw = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    page = PAGE.replace("__DATA__", raw.replace("<", r"\u003c"))
    OUT.write_text(page, encoding="utf8")
    print(f"{OUT} 共 {len(payload['d']['time_s'])} 拍，{len(payload['events'])} 个阶段")
