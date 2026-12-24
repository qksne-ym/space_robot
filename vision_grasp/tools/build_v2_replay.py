"""Build a V2 review page using the original six-pad player without modifying V1."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
from urllib.parse import quote

from vision_grasp.tools.build_dashboard import ROOT, PAGE, FORCES

LIVE = ROOT / 'results/v2/live'
OUT = ROOT / '第二版抓取复盘.html'


def csv_rows(path):
    with path.open(encoding='utf8', newline='') as stream:
        return list(csv.DictReader(stream))


def number(v):
    x = float(v)
    return round(x, 9) if math.isfinite(x) else None


def load(folder):
    """Align on physics ticks, masking persisted fields outside the relevant phase."""
    folder = Path(folder)
    s = json.loads((folder / 'summary.json').read_text(encoding='utf8'))
    m, g = (csv_rows(folder / name) for name in ('metrics.csv', 'guidance.csv'))
    if not m or len(m) != len(g):
        raise ValueError('metrics.csv 与 guidance.csv 必须非空且长度一致')
    cfg = s['config']
    dt = cfg['sample_s']
    d = {k: [(r[k] if k == 'stage' else number(r[k])) for r in m] for k in m[0]}
    d['force'] = [d.pop(k) for k in FORCES]
    t, stage = d['time_s'], d['stage']
    for i, row in enumerate(g):
        if (abs(t[i]-i*dt) > 1e-6 or number(row['time_s']) != t[i]
                or row['stage'] != stage[i]):
            raise ValueError(f'导引与控制日志在第 {i} 拍不一致')
    if abs(t[-1]-s['sim_s']) > 1e-6:
        raise ValueError('终止时间与汇总不一致')
    # Two transitions in one tick can be collapsed into the final sampled state.
    transitions = {round(e['t']/dt): e['stage'] for e in s['events']}
    if any(i >= len(t) or stage[i] != v for i, v in transitions.items()):
        raise ValueError('状态切换与汇总不一致')
    events = [i for i, st in enumerate(stage) if not i or stage[i-1] != st]
    pulse = [i for i, v in enumerate(d['pulse']) if v]
    if abs(len(pulse)*dt*cfg['push']-s['test_impulse_Ns']) > 1e-5:
        raise ValueError('扰动冲量与汇总不一致')

    def series(k, active):
        return [number(r[k]) if active[i] else None for i, r in enumerate(g)]

    # Transition labels describe the stage AFTER tick(). The first APPROACH
    # label is still a synchronization tick. The final feed can command CLOSE.
    approach = [bool(i and stage[i-1] == 'APPROACH' and st in ('APPROACH', 'CLOSE'))
                for i, st in enumerate(stage)]
    ix = [i for i, flag in enumerate(approach) if flag]
    full = s['variant'] in ('full', 'no_mpc')
    monitored = [v and (full or s['variant'] == 'guard') for v in approach]
    forecast = [v and s['variant'] == 'full' for v in approach]
    widths = [monitored[i] or (full and st in ('MATCH', 'SYNC', 'APPROACH'))
              for i, st in enumerate(stage)]
    guide = {k: series(k, monitored) for k in
             ('feed_fraction', 'feed_mm_s', 'radial_mm', 'axial_mm', 'relative_mm_s',
              'tilt_deg', 'clear')}
    for k in ('radial_3sigma_mm', 'axial_3sigma_mm'):
        guide[k] = series(k, widths)
    guide['sigma10'] = series('sigma10', [True]*len(m))
    guide['depth_mm'] = series('depth_mm', [v in ('MATCH','SYNC','APPROACH','CLOSE')
                                             for v in stage])
    guide['predicted_mm'] = series('predicted_mm', forecast)
    return dict(s=s, d=d, events=events, pulse=pulse, g=guide, ix=ix)


STYLE = r"""
nav{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:12px}nav a,.backlink{font-size:13px;
 border-radius:7px;background:#e1edef;padding:5px 9px;text-decoration:none;color:#145560}
nav a:hover,.backlink:hover{text-decoration:underline}section,.charts{scroll-margin-top:10px}
#guideLive .cell strong{font-size:16px}#guideLive{grid-template-columns:repeat(4,minmax(0,1fr))}
#guide .charts{gap:10px}#guide .charts section{margin-top:10px;padding:12px}
#guide .charts .chart{height:128px}#scope{margin:5px 0 3px}#guideTime{font-weight:700}
#guide .heading h2,#timing .heading h2{margin:0}.report{display:grid;grid-template-columns:minmax(0,1.45fr) minmax(0,1fr);gap:20px}
.report>div{min-width:0}h3{font-size:15px;margin:16px 0 6px}.scroll{overflow:auto}
table{width:100%;border-collapse:collapse;font-size:13px;white-space:nowrap;text-align:right}
th,td{padding:6px;border-bottom:1px solid #e0eaee}th:first-child,td:first-child{text-align:left}
th{font-weight:600;background:#f2f7f9;color:#536b7f}td button{padding:2px 6px}
#hist{display:grid;gap:5px}.bin{display:grid;grid-template-columns:9em minmax(30px,1fr) 4em;
 align-items:center;gap:8px;font-size:12px}.bin b{font-weight:500;text-align:right}
.bin div{height:11px;background:#eef3f6;border-radius:3px}.bin i{display:block;background:#078179;height:100%;border-radius:3px}
#searchJobs{margin:10px 0}.note{margin-top:8px;color:#496678}.guideLegend{font-size:12px;font-weight:500}
#guideFooter{margin-top:10px}#guideFooter details{padding:8px 10px;background:#f5f8fa;border-radius:7px}
#guideFooter details p{margin-top:5px}#jump button{font-size:12px}
@media(max-width:1000px){.report{grid-template-columns:1fr;gap:0}}
@media(max-width:640px){#guideLive{grid-template-columns:repeat(2,1fr)}#guide .charts section{padding:10px}}
"""

NAV = '''<nav aria-label="复盘导航"><a href="#film">视频与六指</a><a href="#guide">接近控制</a>
<a href="#timing">规划与耗时</a><a href="#charts">误差与载荷</a><a href="#criteria">验收条件</a></nav>'''

PANEL = '''<section id="guide"><div class="heading"><h2>接近控制</h2><a class="backlink" href="#film">返回视频</a></div>
<div class="bar" id="scope">
<button id="allTicks">显示全程</button><button id="localTicks">放大接近阶段</button>
<button id="stepLeft">− 一拍</button><button id="stepRight">＋ 一拍</button>
<span id="guideTime"></span></div>
<p id="windowText"></p><div class="charts" id="guidePlots"></div>
<div class="report"><div><h3>接近阶段的逐拍分布</h3><div class="scroll"><table id="guideStats"></table></div>
<p class="note" id="sampling"></p></div>
<div><h3>MPC 预测的轴向误差峰值 · mm</h3><div id="hist"></div>
<p class="note" id="mpcNotes"></p></div></div>
<div id="guideFooter"><details open><summary>这些数在哪些阶段更新？</summary>
<p>σ₁₀ 使用两臂共十个独立任务方向的最小有效奇异值。控制器逐拍计算，越小表示最弱方向越难跟踪。数值与方向权重有关，判读时须使用同一套任务尺度。</p>
<p>接近系数 α 调节参考轨迹的推进速度。α 等于 1 时按计划推进，降到 0 时停止轴向推进，横向跟踪仍可继续。图中的横向、轴向偏差分别取左右工具中较大的一侧。</p>
<p>完整 V2 在接近判定中使用两臂抓取点短时预测的 3σ 宽度。此页展示匹配、同步和接近时用于判定的横向与轴向宽度。宽度代表估计不确定性，实测跟踪偏差另画。单独保护实验使用保守的统一宽度。</p>
<p>接近系数、推进速度、偏差和几何预警只显示保护模块工作时的接近控制拍。状态标签记录的是本拍决策后的状态，进入接近的首拍仍在同步，进入合拢的一拍可含最后一次推进。提前终止的保护拍不计入正常推进统计。阶段外留空，避免把沿用的旧值当作新观测。</p>
<p>局部 MPC 只在启用该功能的接近控制中求解。每 50 ms 优化未来六步轴向推进，预测跨度约 0.30 s。预测值取两臂与全部预测步中的最大绝对轴向误差。求解间隔内沿用上次预测，安全上限仍可每拍收紧。</p>
</details></div></section>
<section id="timing"><div class="heading"><h2>规划时机与计算开销</h2><a class="backlink" href="#film">返回视频</a></div>
<div id="searchJobs"></div><p id="jobNotes"></p>
<div class="report"><div><h3>各环节耗时 · ms</h3><div class="scroll"><table id="cost"></table></div></div>
<div><h3>控制周期与实时性</h3><p id="cycleNotes"></p><p class="note">控制与物理包含估计更新、控制和物理积分。整拍还计入采集与评估开销，计时止于休眠之前。两种计时的分母可能相差最后一拍。计算超周期与实时调度错过截止时间分别统计。</p></div></div>
</section>'''

SCRIPT = r"""
const guideSeries=[
 ['最小有效奇异值 σ₁₀',['sigma10'],['双臂任务']],
 ['接近进度系数 α',['feed_fraction'],['实际系数'],1],
 ['抓取点 3σ 宽度 · mm',['radial_3sigma_mm','axial_3sigma_mm'],['横向','轴向']],
 ['跟踪偏差 · mm',['radial_mm','axial_mm'],['横向','轴向']],
 ['轴向误差 · mm',['predicted_mm','axial_mm'],['MPC 预测峰值','当前绝对偏差']],
 ['接近速度 · mm/s',['feed_mm_s','relative_mm_s'],['推进指令','相对跟踪误差']]
];
const guideCursors=[],guideReadouts=[];
let startTick=0,lastTick=end;
function labelAt(i){return fmt(t[i])+' s'}
function guideShow(i){
 const visible=i>=startTick&&i<=lastTick;
 $('guideTime').textContent=labelAt(i)+'　'+(stage[d.stage[i]]||d.stage[i])+(visible?'':' · 当前拍在放大区间之外');
 $('guideLive').innerHTML=[
  ['最小有效 σ₁₀',fmt(g.sigma10[i],5),''],['接近 α',fmt(g.feed_fraction[i]),''],
  ['横向 3σ',fmt(g.radial_3sigma_mm[i]),'mm'],['轴向 3σ',fmt(g.axial_3sigma_mm[i]),'mm'],
  ['横向偏差',fmt(g.radial_mm[i]),'mm'],['轴向偏差',fmt(g.axial_mm[i]),'mm'],
  ['MPC 预测峰值',fmt(g.predicted_mm[i]),'mm'],['几何预警',g.clear[i]==null?'—':g.clear[i]?'通过':'受限','']
 ].map(x=>cell(...x)).join('');
 guideCursors.forEach(el=>{el.hidden=!visible;el.style.left=100*(i-startTick)/Math.max(1,lastTick-startTick)+'%'});
 guideReadouts.forEach(([el,k])=>el.textContent=fmt(g[k][i],k==='sigma10'?5:3));
}
function drawGuide(zoom,jump){
 const local=zoom&&ix.length>1;
 startTick=local?ix[0]:0;lastTick=local?ix[ix.length-1]:end;
 $('allTicks').classList.toggle('on',!local);$('localTicks').classList.toggle('on',local);
 $('windowText').textContent=labelAt(startTick)+' – '+labelAt(lastTick)+'。点击曲线或沿横轴拖动，可同步定位到该拍的视频、六指载荷与其他曲线。';
 $('guidePlots').innerHTML='';guideCursors.length=guideReadouts.length=0;
 for(const [title,keys,labels,limit] of guideSeries){
  const pane=document.createElement('section');
  const colors=['#00675d','#ad4e7d'];
  pane.innerHTML='<h2>'+title+'</h2>';
  const legend=document.createElement('div');
  keys.forEach((k,j)=>{
   const el=document.createElement('span');el.className='guideLegend';el.style.color=colors[j];
   el.textContent='● '+labels[j]+' ';
   const v=document.createElement('b');el.append(v);guideReadouts.push([v,k]);
   legend.append(el);legend.append('　');
  });
  pane.append(legend);$('guidePlots').append(pane);
  const values=keys.map(k=>g[k].slice(startTick,lastTick+1));
  if(values.some(a=>a.some(x=>x!=null)))guidePlot(pane,values,colors,limit);
  else pane.insertAdjacentHTML('beforeend','<p class="note">此区间没有该通道的有效记录。</p>');
 }
 if(jump&&(pos<startTick||pos>lastTick))go(startTick);else guideShow(pos);
}
const heading=a=>'<thead><tr>'+a.map(k=>'<th>'+k+'</th>').join('')+'</tr></thead>';
const row=a=>'<tr>'+a.map(k=>'<td>'+k+'</td>').join('')+'</tr>';
const jumpLink=(label,i)=>'<button data-i="'+i+'">'+label+'</button>';
function jumpEvent(e){const b=e.target.closest('button[data-i]');if(b)go(Number(b.dataset.i))}
function quantile(a,p){
 const h=(a.length-1)*p,j=Math.floor(h);
 return a[j]+(a[Math.min(j+1,a.length-1)]-a[j])*(h-j);
}
function showStats(){
 let html=heading(['指标','拍数','最小','P05','P50','P95','最大']);
 for(const [name,k,n,shortcut] of [
   ['σ₁₀','sigma10',5,'最小 σ₁₀'],['接近 α','feed_fraction',3,'最小 α'],
   ['横向 3σ / mm','radial_3sigma_mm',3],['轴向 3σ / mm','axial_3sigma_mm',3],
   ['横向偏差 / mm','radial_mm',3,'最大横向偏差'],['轴向偏差 / mm','axial_mm',3],
   ['MPC 峰值 / mm','predicted_mm',3,'最大 MPC 预报']]){
  const order=ix.filter(i=>g[k][i]!=null).sort((a,b)=>g[k][a]-g[k][b]);
  if(!order.length)continue;
  const x=order.map(i=>g[k][i]),lo=order[0],hi=order[order.length-1];
  if(shortcut)button('jump',shortcut,shortcut.startsWith('最小')?lo:hi);
  html+=row([name,x.length,jumpLink(fmt(g[k][lo],n),lo),...[.05,.50,.95].map(p=>fmt(quantile(x,p),n)),jumpLink(fmt(g[k][hi],n),hi)]);
 }
 $('guideStats').innerHTML=ix.length?html:'';
 $('guideStats').onclick=jumpEvent;
 $('sampling').textContent=ix.length?'统计 '+ix.length+' 个正常接近控制拍。P05、P50、P95 分别是第 5、50、95 百分位。点击最大或最小值跳到对应时刻。':'本次没有记录到正常接近控制拍。';
 const values=ix.map(i=>g.predicted_mm[i]).filter(x=>x!=null);
 if(values.length){
  const bins=Array(7).fill(0), step=Math.max(.000001,Math.max(...values))/bins.length;
  for(const x of values)bins[Math.min(bins.length-1,Math.floor(x/step))]++;
  $('hist').innerHTML=bins.map((n,j)=>'<div class="bin"><span>'+fmt(j*step)+' – '+fmt((j+1)*step)+'</span><div><i style="width:'+100*n/Math.max(...bins)+'%"></i></div><b>'+n+' 拍</b></div>').join('');
  $('mpcNotes').textContent='MPC 求解 '+s.mpc_updates+' 次。直方图统计 '+values.length+' 个控制拍，包含沿用上次预测的拍。几何预测执行 '+s.forecast_checks+' 次，推进暂停 '+s.pause_ticks+' 拍。';
 }else $('mpcNotes').textContent='此试验没有处于接近控制中的 MPC 记录。';
}
function showPlanning(){
 const jobs=s.planning_jobs||[];
 const safe=x=>String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
 if(jobs.length){
  const title=heading(['请求 / s','返回 / s','求解 / ms','尝试逆解','通过运动学','入围','结果','预测最小 σ','间隙 / mm','预测变化 / mm']);
  $('searchJobs').innerHTML='<div class="scroll"><table>'+title+jobs.map(j=>{
   const q=j.selected;
   return row([jumpLink(fmt(j.request_s),Math.round(j.request_s/dt)),jumpLink(fmt(j.delivery_s),Math.round(j.delivery_s/dt)),
    fmt(j.computation_ms),j.attempted,j.kinematic,j.finalists.length,q?(j.discarded?'丢弃 ':'')+safe(q.seed):'无方案',
    fmt(q?.min_sigma,5),fmt(q?.clearance_mm),fmt(j.forecast_change_mm)]);
  }).join('')+'</table></div>';
  $('searchJobs').onclick=jumpEvent;
  $('jobNotes').textContent='请求和返回为仿真时间，可点击定位。求解耗时使用墙钟。'+(s.async_planning?'本次使用独立规划进程，后台搜索开销与主循环并行。':'本次在主进程同步搜索，求解耗时计入请求那一拍。')+'在线规划列记录主循环规划检查，完整窗口搜索另列。';
 }else $('jobNotes').textContent='此试验没有已返回的窗口搜索记录。';
 const costs=[['控制与物理',s.control_physics_ms],['在线规划',s.planning_ms],['采集',s.acquisition_ms],['整拍',s.total_tick_ms],['曝光到指令',s.exposure_to_command_ms]];
 $('cost').innerHTML=heading(['统计范围','P50','P95','P99','最大'])+costs.map(([k,o])=>row([k,...['p50','p95','p99','max'].map(field=>fmt(o?.[field]))])).join('');
 $('cycleNotes').textContent='每拍预算 '+fmt(1000*dt,1)+' ms。控制与物理超出预算的比例为 '+fmt(100*s.compute_overrun_fraction,2)+'%。'+(c.realtime||c.viewer?'实时调度错过截止时间 '+s.realtime_miss_ticks+' 拍。':'本次没有按实时节拍调度。')+'曝光到指令时延还包括最新观测的帧龄。';
 const timing=d.control_physics_ms;
 button('jump','最长控制拍',timing.indexOf(Math.max(...timing)));
}
$('stepLeft').onclick=()=>go(pos-1);$('stepRight').onclick=()=>go(pos+1);
$('localTicks').hidden=ix.length<2;
$('localTicks').onclick=()=>drawGuide(true,true);
$('allTicks').onclick=()=>drawGuide(false,false);
showStats();showPlanning();drawGuide(true,false);
"""


def template(directory):
    """Specialize the V1 player and fail if a required template anchor moves."""
    page = PAGE

    def replace(before, after):
        nonlocal page
        if page.count(before) != 1:
            raise ValueError(f'第一版模板已变化，请核对锚点 {before!r}')
        page = page.replace(before, after)

    replace('</style>', STYLE + '</style>')
    replace('空间机器人 · 双臂抓取复盘', '空间机器人 · 第二版双臂抓取复盘')
    replace('空间双臂抓取复盘', '第二版双臂抓取复盘')
    replace('<div id="summary"', NAV + '<div id="summary"')
    replace('<div class="grid"><section>', '<div class="grid" id="film"><section>')
    replace('<p id="sync"></p>', '''<p id="sync"></p><h3>当前导引量</h3>
<div class="metrics" id="guideLive"></div><p>— 表示该阶段未使用此读数。接近曲线与各指标分布见<a href="#guide">接近控制</a>。</p>''')
    replace('<div class="charts" id="charts">', PANEL + '<div class="charts" id="charts">')
    replace('<section><details open>', '<section id="criteria"><details open>')
    replace('逐拍指标</a>', '逐拍指标</a>　<a href="results/live/guidance.csv">导引日志</a>')
    replace('const {s,d,events,pulse}', 'const {s,d,events,pulse,g,ix}')
    replace("const stage={SEARCH:", "const stage={PLAN:'窗口规划',LOST:'失去观测',RELEASE:'释放',SEARCH:")
    replace("$('meta').textContent=c.episode", "$('meta').textContent=s.variant+'　/　'+c.episode")
    replace('　/　图像 ', '　/　位姿 ')
    replace("fmt(s.max_slip_mm,4)", "fmt(s.hold_s>0?s.max_slip_mm:null,4)")
    replace("fmt(s.peak_normal_N)", "fmt(s.first_contact_s!=null||s.peak_normal_N>0?s.peak_normal_N:null)")
    replace("cursors.forEach(cursor=>cursor.style.left=100*i/end+'%');",
            "cursors.forEach(cursor=>cursor.style.left=100*i/Math.max(1,end)+'%');guideShow(i);")
    replace("['其中规划',", "['在线规划',")
    replace('控制与物理 / 其中规划', '控制与物理 / 在线规划')
    replace('处理耗时包括感知更新、规划、控制和物理积分，图像采集单列，规划已包含在总计算中。',
            '控制与物理包括感知更新、在线规划、控制和物理积分。采集与窗口搜索的统计范围见规划与耗时。')
    # Use the original SVG renderer for local traces too. Remap each click
    # and cursor to the global simulation tick, including in the zoomed view.
    original = page[page.index('function plot('):page.index("plot($('forceplot')")]
    zoom = original.replace('function plot(', 'function guidePlot(')
    zoom = zoom.replace(' const ymax=', ' const end=Math.max(1,lastTick-startTick);\n const ymax=')
    zoom = zoom.replace('const band=pulse.length?', 'const band=startTick===0&&pulse.length?')
    zoom = zoom.replace('cursors.push(', 'guideCursors.push(')
    zoom = zoom.replace('fmt(x*t[end],2)', 'fmt(t[startTick]+x*(t[lastTick]-t[startTick]),2)')
    zoom = zoom.replace('go(end*', 'go(startTick+end*')
    replace('show(0);', SCRIPT + zoom + 'show(0);')
    return page.replace('results/live/', directory)


def build(folder=LIVE, out=OUT):
    folder, out = Path(folder).resolve(), Path(out).resolve()
    data = load(folder)
    directory = quote(Path(os.path.relpath(folder, out.parent)).as_posix()) + '/'
    page = template(directory)
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page.replace('__DATA__', raw.replace('<', r'\u003c')), encoding='utf8')
    print(f"{out}　{len(data['d']['time_s'])} 拍，{len(data['events'])} 个阶段，"
          f"{len(data['ix'])} 个正常接近控制拍")
    if not (folder / 'capture.mp4').is_file():
        print('当前未找到 capture.mp4，页面仍可单独播放数据。视频放入输入目录后刷新即可。')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dir', type=Path, default=LIVE, help='V2 detail run directory')
    parser.add_argument('--out', type=Path, default=OUT, help='HTML path')
    args = parser.parse_args()
    build(args.dir, args.out)


if __name__ == '__main__':
    main()
