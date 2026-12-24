"""Build the offline, two-clock viewer for the recorded seed-0 v20 examples."""
import argparse
import base64
import csv
import json
import math
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT/'results/v2/examples'
OUT = ROOT/'横移对照.html'
PADS = [f'{side}{i}_N' for side in ('left','right') for i in (1,2,3)]


def load(folder, tag):
    info = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    cfg = info['config']
    dt, end, first = cfg['sample_s'], info['sim_s'], info['first_contact_s']
    if (info.get('variant','v1') != tag or cfg['seed'] != 0 or cfg['mode']!='mock'
            or cfg['velocity'] != [0,.02,0] or cfg['rotation'] != [0,0,0]
            or dt != .005 or first is None):
        raise ValueError(f'Expected the seed 0 pure-Y v20 example in {folder}')
    samples, events = [], []
    with (folder/'metrics.csv').open(encoding='utf-8',newline='') as stream:
        for i,r in enumerate(csv.DictReader(stream)):
            if abs(float(r['time_s'])-i*dt)>1e-6:
                raise ValueError(f'Broken time axis at {folder} sample {i}')
            if not samples or r['stage'] != samples[-1][0]:
                events.append([r['stage'],round(i*dt,6)])
            samples.append([r['stage'],*[round(float(r[k]),5) for k in
                ('left_tcp_mm','right_tcp_mm','max_axis_deg',*PADS)]])
    if (len(samples) != round(end/dt)+1 or
            events[1:] != [[e['stage'],e['t']] for e in info['events']] or
            max(max(r[4:]) for r in samples) != info['peak_normal_N']):
        raise ValueError(f'Event, time or load mismatch in {folder}')
    movie = folder/'capture.mp4'
    video = cv2.VideoCapture(str(movie))
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        # render.py appends the final simulation state after its regular frames.
        if fps != 24 or count != math.ceil(end*fps)+1:
            raise ValueError(f'Unexpected movie duration in {movie}')
        video.set(cv2.CAP_PROP_POS_FRAMES,round(first*fps))
        ok, frame = video.read()
        if not ok:
            raise ValueError(f'Cannot decode contact frame in {movie}')
        ok, jpeg = cv2.imencode('.jpg',frame)
        if not ok:
            raise ValueError(f'Cannot encode poster for {movie}')
    finally:
        video.release()
    data = dict(dt=dt, end=end, first=first, fps=fps, count=count, samples=samples,
                events=events, peak=info['peak_normal_N'], six=info['six_pad_s'],
                success=info['success'], attempts=info['attempts'], slip=info['max_slip_mm'])
    return data, base64.b64encode(movie.read_bytes()).decode(), base64.b64encode(jpeg).decode(), cfg


PAGE = r'''<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>同一目标，两次接近 · 双臂抓取实验</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#132d40;background:#f2f5f6;font:15px/1.55 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1420px;margin:auto;padding:26px clamp(12px,3vw,45px)}
header,nav,.row,.modes,.controls,.chips{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
header,.row{justify-content:space-between}h1,h2,h3,p{margin:0}h1{font-size:clamp(25px,3vw,36px);letter-spacing:-.03em}h2{font-size:20px}
label,small,.muted{font-size:13px;color:#536a79}header{margin-bottom:18px}header strong{font-size:12px;color:#166a72;letter-spacing:.14em}.tag{border-radius:8px;padding:6px 10px;background:#e0ebef;color:#2e5363;font-weight:600}
.panel,article{background:white;border:1px solid #dae2e6;border-radius:16px;box-shadow:0 5px 18px #152d4010}
.panel{padding:15px 18px;margin:14px 0}.controls{gap:14px}nav{justify-content:space-between}
button,select{font:inherit;font-size:14px;color:inherit;cursor:pointer;border:1px solid #d4dfe4;background:white;padding:7px 12px;border-radius:8px}
button:hover{background:#edf4f6}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #448fdd}button[aria-pressed=true],#play{background:#15394c;color:#fff;border-color:#15394c}#play{min-width:88px}
input[type=range]{margin:0;width:100%;accent-color:#1b6375;cursor:pointer;height:25px}
#cursor{font-weight:700;font-size:18px}#axis{margin-top:11px}#hint{font-size:13px;color:#596d77}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px;align-items:start}article{min-width:0;overflow:hidden;--ink:#a84a20;--pale:#fff0e7;border-top:4px solid var(--ink)}
article:nth-child(2){--ink:#007461;--pale:#dcf5ee}.body{padding:14px 16px}
article .ink,.result{color:var(--ink);font-weight:700}.result{padding:4px 10px;background:var(--pale);border-radius:7px}
video{background:#102030;width:100%;aspect-ratio:16/9;display:block;object-fit:contain}
.clock{font-weight:700}article input[type=range]{accent-color:var(--ink)}.kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:10px 0}
.kpis div{border-radius:9px;background:#f1f5f7;padding:8px 10px}.kpis b{display:block;font-size:clamp(17px,1.65vw,24px)}.kpis span{font-size:12px}
.hand{display:grid;grid-template-columns:auto repeat(3,1fr);gap:10px;align-items:center;margin:7px 0}.finger{font-size:13px}
.track{background:#e8eef0;height:5px;border-radius:6px;overflow:hidden}.bar{height:100%;background:var(--ink)}
.chips{gap:5px;margin:10px 0}.chips button{font-size:13px;padding:5px 8px}.chips button.hit{color:var(--ink);background:var(--pale);border-color:var(--pale)}
.note{padding-top:10px;border-top:1px solid #e3ebef;font-size:14px}.guide{font-size:14px}.guide p{margin:6px 0}.guide h3{font-size:17px}.error{color:#9f2405}
@media(max-width:840px){.grid{grid-template-columns:1fr;gap:12px}.panel,.body{padding:11px}.controls,.modes{gap:6px}button,select{font-size:13px;padding:8px}main{padding-top:14px}.kpis div{padding:7px}.kpis small{font-size:12px}.kpis b{font-size:17px}#axis{margin-top:6px}}
</style></head><body><main>
<header><div><strong>空间机器人实验室　/　双臂动态抓取</strong><h1>同一目标，两次接近</h1>
<p class="muted">目标沿 Y 轴正向匀速横移 20 mm/s，初始角速度为零。两次仿真使用同一组模拟视觉参数和随机种子 0。</p></div>
<span class="tag">双臂抓取　·　V1 与 V2</span></header>
<section class="panel">
<nav><div class="modes" aria-label="时间对齐方式"><button id="absolute">仿真时刻同步</button><button id="relative">首次接触对齐</button><button id="manual">手动对齐</button></div>
<div class="controls"><button id="start">从头看</button><button id="play">▶ 播放</button>
<select id="speed" aria-label="播放速度"><option value=".25">0.25 倍</option><option value=".5">0.5 倍</option><option value="1" selected>1 倍</option><option value="2">2 倍</option></select>
<button id="back" aria-label="后退五毫秒">−5 ms</button><button id="next" aria-label="前进五毫秒">+5 ms</button></div></nav>
<div class="row" id="axis"><output id="cursor"></output><span id="hint"></span></div>
<input type="range" id="master" aria-label="共同时间轴" step=".005">
<div class="row"><small id="begin"></small><button id="jump">回到首次接触对照</button><small id="end"></small></div>
<div id="alert" class="error" role="alert"></div></section>
<div class="grid" id="panes"></div>
<section class="panel guide"><h3>先看接触，再看原因</h3>
<p id="lesson"></p>
<p>切换到「仿真时刻同步」，比较同一时刻两臂正在做什么。选择任一侧的阶段按钮可跳到该次转换。拖动单侧进度条可独立定位，随后共同播放会保留两侧时间差。超出一侧记录范围时，该侧停在边界帧。</p>
<p class="muted">数据取自两次仿真的 metrics.csv 和 summary.json。位置误差取两手末端与真实目标盘按当时规划深度计算的参考点之间较大的三维距离，包含轴向偏差。倾角取左右接近轴相对盘轴的较大夹角。力条从左到右为第 1、2、3 指，统一满刻度 8 N。日志为 200 Hz，录像为 24 帧/秒。逐步查看时，多个采样点会共享一帧画面。录像内的盘心距离与下方的跟踪误差定义不同。单次演示不能代表统计成功率。</p>
</section></main>
<script>
const D=__DATA__, $=id=>document.getElementById(id);
const names={SEARCH:'观测',PLAN:'规划',TURN:'转腕',MATCH:'匹配',SYNC:'同步',APPROACH:'接近',CLOSE:'闭合',HOLD:'保持',RELEASE:'卸载',RETREAT:'撤回',ABORT:'中止',DONE:'完成',LOST:'失联等待'};
const clamp=(x,l,h)=>Math.min(h,Math.max(l,x)), sec=x=>x.toFixed(3)+' s';
const point=(d,t)=>d.samples[clamp(Math.round(t/d.dt),0,d.samples.length-1)];
const errorAt=(d,t)=>Math.max(...point(d,t).slice(1,3));
let mode='relative',shift=D.map(d=>d.first),pos=0,lo,hi,running=false,last=0,raf=0;
const V=[],cells=[];
const videos=['__MOVIE0__','__MOVIE1__'],posters=['__POSTER0__','__POSTER1__'];
function card(d,i){
 const a=document.createElement('article');
 const result=d.success?'抓取成功':d.attempts?'抓取未通过':'未闭合 · 抓取失败';
 a.innerHTML='<div class="body row"><h2>V'+(i+1)+'　'+(i?'全过程规划':'原始方案')+'</h2><span class="result">'+result+'</span></div>'+
 '<video muted playsinline preload="auto" aria-label="第'+(i+1)+'版抓取录像"></video><div class="body"><div class="row"><b class="ink stage"></b><span class="clock"></span></div><input type="range" min="0" step=".005" max="'+d.end+'" aria-label="V'+(i+1)+' 独立时间轴">'+
 '<div class="kpis"><div><small>最大位置误差</small><b class="err"></b></div><div><small>最大倾角</small><b class="tilt"></b></div><div><small>单指最大力</small><b class="load"></b></div></div>'+
 '<div class="hands"></div><div class="chips"></div><div class="note">首次接触 <b>'+sec(d.first)+'</b>　全程单指峰值 <b>'+d.peak.toFixed(2)+' N</b><br>'+
 (d.attempts?'发出闭合指令 '+d.attempts+' 次':'全程没有发出闭合指令')+'　六指承载 '+sec(d.six)+(d.six?'　最大滑移 '+d.slip.toFixed(3)+' mm':'')+'</div></div>';
 $('panes').appendChild(a);
 const get=selector=>a.querySelector(selector),v=get('video');V.push(v);
 v.muted=true;v.poster='data:image/jpeg;base64,'+posters[i];
 v.onloadedmetadata=()=>draw(true);v.onerror=()=>{$('alert').textContent='浏览器无法解码 H.264 录像。可以继续拖动时间轴核对日志。'};
 v.src='data:video/mp4;base64,'+videos[i];
 const c={};for(const k of ['stage','clock','err','tilt','load'])c[k]=get('.'+k);
 c.slider=get('input');c.slider.oninput=()=>{const t=+c.slider.value;stop();const times=D.map((d,j)=>local(j));times[i]=t;setMode('manual',times)};
 for(const side of ['左手','右手'])get('.hands').innerHTML+='<div class="hand"><small>'+side+'</small>'+('<div class="finger"><span></span><div class="track"><div class="bar"></div></div></div>').repeat(3)+'</div>';
 c.nums=a.querySelectorAll('.finger span');c.bars=a.querySelectorAll('.bar');
 const jumps=d.events.map(([k,t])=>[names[k]||k,t]);jumps.push(['首次接触',d.first]);
 for(const [label,t] of jumps.sort((a,b)=>a[1]-b[1])){
   const b=document.createElement('button');b.textContent=label;b.title=sec(t);
   if(label==='首次接触')b.className='hit';
   b.onclick=()=>seek(t-shift[i]);get('.chips').appendChild(b)
 }
 cells.push(c);
}
function local(i){return clamp(pos+shift[i],0,D[i].end)}
function stop(){running=false;cancelAnimationFrame(raf);V.forEach(v=>v.pause());$('play').textContent='▶ 播放'}
function setMode(kind,times=D.map((_,i)=>local(i))){
 stop();mode=kind;shift=mode==='relative'?D.map(d=>d.first):mode==='manual'?[0,times[1]-times[0]]:[0,0];
 lo=-Math.max(...shift);hi=Math.max(...D.map((d,i)=>d.end-shift[i]));
 const range=$('master');range.min=lo;range.max=hi;
 $('begin').textContent=sec(lo);$('end').textContent=sec(hi);
 for(const k of ['absolute','relative','manual'])$(k).setAttribute('aria-pressed',String(k===mode));
 $('hint').textContent=mode==='relative'?'0 s 为各自首次指垫接触':mode==='absolute'?'0 s 为两次仿真开始':'V2 时间减 V1 时间为 '+sec(shift[1]);
 seek(mode==='relative'?0:times[0]);
}
function seek(t){stop();pos=clamp(t,lo,hi);draw(true)}
function draw(exact){
 $('master').value=pos;$('cursor').textContent=(mode==='relative'?'距首次接触 ':mode==='manual'?'以 V1 为基准 ':'仿真时刻 ')+sec(pos);
 D.forEach((d,i)=>{
   const raw=pos+shift[i],t=local(i),c=cells[i],v=V[i],r=point(d,t);
   c.slider.value=t;c.stage.textContent=(names[r[0]]||r[0])+' · '+r[0]+(raw<-.0001?'　尚未开始':raw>d.end+.0001?'　已结束':'');
   c.clock.textContent=sec(t)+' / '+sec(d.end);
   c.err.textContent=(r[1]>=r[2]?'左 ':'右 ')+Math.max(r[1],r[2]).toFixed(2)+' mm';
   c.tilt.textContent=r[3].toFixed(2)+'°';c.load.textContent=Math.max(...r.slice(4)).toFixed(2)+' N';
   for(let j=0;j<6;j++){const f=r[j+4];c.nums[j].textContent=f.toFixed(2)+' N';c.bars[j].style.width=Math.min(100,12.5*f)+'%'}
   if(v.readyState<1)return;
   const active=running&&raw>=0&&raw<d.end;
   const frame=(t>=d.end-1e-6?d.count-1:Math.round(t*d.fps))/d.fps+.0001;
   if(!active&&!v.paused){v.pause();v.currentTime=frame}
   if(exact||Math.abs(v.currentTime-t)>.07)v.currentTime=frame;
   if(active){v.playbackRate=+$('speed').value;if(v.paused&&!v.ended)v.play().catch(e=>{if(e.name!=='AbortError')$('alert').textContent='录像自动播放受限，请再次点播放。'})}
 });
}
function tick(now){
 if(!running)return;pos=Math.min(hi,pos+(now-last)/1000*(+$('speed').value));last=now;
 if(pos>=hi){stop();draw(true);return}draw(false);raf=requestAnimationFrame(tick);
}
D.forEach(card);
$('play').onclick=()=>{if(running){seek(pos);return}if(pos>=hi-.0001)pos=lo;running=true;last=performance.now();$('play').textContent='Ⅱ 暂停';draw(true);raf=requestAnimationFrame(tick)};
$('start').onclick=()=>seek(lo);$('jump').onclick=()=>setMode('relative');
$('next').onclick=()=>seek(pos+.005);$('back').onclick=()=>seek(pos-.005);
$('master').oninput=e=>seek(+e.target.value);
for(const k of ['absolute','relative','manual'])$(k).onclick=()=>setMode(k);
$('lesson').textContent='首次接触时，V1 仍未发出闭合指令，右手位置误差为 '+point(D[0],D[0].first)[2].toFixed(2)+' mm。它随即卸载并撤回，第二次同步失败。V2 已进入闭合，两手中较大的位置误差为 '+errorAt(D[1],D[1].first).toFixed(2)+' mm，随后进入六指保持。首次接触对齐时两条记录对应不同的仿真时刻。';
setMode('relative');
</script></body></html>'''


def build(root=EXAMPLES, out=OUT):
    pairs = [load(Path(root)/name,tag) for name,tag in [('v1_v20','v1'),('v20','full')]]
    a,b = [p[0] for p in pairs]
    if (a['attempts'] or a['success'] or not b['success'] or
            a['samples'][round(a['first']/a['dt'])][0]!='RELEASE' or
            b['samples'][round(b['first']/b['dt'])][0]!='CLOSE' or
            [e[0] for e in a['events'][-3:]] != ['RETREAT','SYNC','ABORT']):
        raise ValueError('Examples do not match this lesson')
    for key in ('hz','delay','jitter','drop','pos_std','rot_std','frame','offset'):
        if pairs[0][3][key] != pairs[1][3][key]:
            raise ValueError('Non-paired visual configuration: '+key)
    page = PAGE.replace('__DATA__',json.dumps([a,b],allow_nan=False,separators=(',',':')).replace('<',r'\u003c'))
    for i,(_,movie,poster,_) in enumerate(pairs):
        page = page.replace(f'__MOVIE{i}__',movie).replace(f'__POSTER{i}__',poster)
    Path(out).write_text(page,encoding='utf-8')
    return Path(out)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=EXAMPLES)
    p.add_argument('--out',type=Path,default=OUT)
    args = p.parse_args()
    print(build(args.root,args.out))
