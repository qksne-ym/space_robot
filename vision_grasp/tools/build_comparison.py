"""Build an offline, seed-matched V1/V2 comparison from validated simulations."""
import argparse
import json
from pathlib import Path

from vision_grasp.evaluation.benchmark_v2 import BASE, VARIANTS
from vision_grasp.evaluation.compare_versions import compare, index, observables, summarize, write_report
from vision_grasp.evaluation.failure_analysis import classify


def compact(r):
    f = classify(r)
    m = observables(r)
    return dict(ok=f['success'], early=f['early_contact'], end=f['stage'],
                why=f['trigger'], stop=f['terminal'], safe=f['safe_refusal'],
                force=m['peak_normal_N'], slip=m['max_slip_mm'], touch=m['first_contact_s'],
                sim=m['sim_s'], hold=r['six_pad_s'],
                sigma=m['min_approach_sigma'], radial=m['max_approach_radial_mm'],
                pause=m['pause_s'], jobs=[dict(t=j.get('delivery_s'),
                   branch=(j.get('selected') or {}).get('seed'),
                   clearance=(j.get('selected') or {}).get('clearance_mm'),
                   discarded=bool(j.get('discarded'))) for j in r.get('planning_jobs', [])],
                events=[
                    [e['t'], e['stage'], e['reason']] for e in r['events']])


def prepare(report, data):
    """Recompute baseline distributions on each comparison's exact seed subset."""
    baseline = index(data['v1'])
    payload = dict(manifests=report['manifests'], pairs=report['versus_v1'],
                   full=report['versus_full'], groups={}, rows={}, config={})
    for name, rows in data.items():
        values = {}
        for r in rows:
            values.setdefault(r['case'], {})[r['seed']] = compact(r)
            payload['config'].setdefault(r['case'], r['config'])
        payload['rows'][name] = values
        if name != 'v1':
            subset = [baseline[r['case'], r['seed']] for r in rows]
            payload['groups'][name] = [summarize(subset), report['groups'][name]]
    return payload


def build(root=BASE, out=None, variants=None):
    root = Path(root)
    report, data = compare(root, variants)
    write_report(root, report)
    payload = json.dumps(prepare(report, data), ensure_ascii=False,
                         separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    target = Path(out) if out else root / 'comparison.html'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(HTML.replace('__DATA__', payload), encoding='utf8')
    return target


HTML = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>空间双臂动态抓取 · 配对实验</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#183748;background:#eff4f6;font:14px/1.55 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1480px;margin:auto;padding:24px clamp(12px,3vw,44px) 48px}h1,h2,h3,p{margin:0}
h1{font-size:clamp(23px,2vw,30px);letter-spacing:.02em}h2{font-size:18px}h3{font-size:15px}
header,.row{display:flex;flex-wrap:wrap;justify-content:space-between;gap:10px;align-items:center}
header{margin-bottom:18px}header small,.kicker{font-size:12px;letter-spacing:.1em;color:#086e6b;font-weight:bold}
p,small,footer{font-size:13px;color:#546e80}p{margin-top:6px}
header label{display:grid;gap:4px}button,select{font:inherit;border-radius:7px;color:#183748;background:white;
 border:1px solid #cddae1;padding:6px 9px;cursor:pointer}button:hover,select:hover{border-color:#007d78}
button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #367aaf;outline-offset:2px}
section,details{background:#fff;padding:18px;min-width:0;border-radius:13px;border:1px solid #dae5e9}
.layout{display:grid;grid-template-columns:minmax(0,1.03fr) minmax(0,1.17fr);gap:14px;align-items:start}
.stack{display:grid;gap:14px;min-width:0}.wide{margin-top:14px}
.key{display:inline-block;vertical-align:1px;width:11px;height:8px;margin:0 4px 0 10px;border-radius:2px}
.a{background:#637e9e}.b{background:#007e78}
#bars{margin-top:12px}.bar{width:100%;display:grid;grid-template-columns:1.3fr 1.5fr minmax(60px,.62fr);gap:9px;align-items:center;
 padding:7px;margin:3px 0;text-align:left;font-size:13px;border:1px solid transparent}
.bar.selected,.bar.selected:hover{background:#edf8f6;border-color:#72bbb4}.bar:hover{background:#f3f7f9}
.rail{display:grid;gap:3px}.rail b{display:block;height:8px;background:#eaf0f4;border-radius:2px}
.rail i{display:block;height:100%;border-radius:2px}.numbers{text-align:right;font-weight:600;font-size:12px}
.numbers span{display:block;color:#566f8d}.numbers b{color:#006d68}.negative{color:#8c500e}
.banner{border-left:3px solid #007c73;background:#eff8f6;padding:9px 11px;margin:11px 0;color:#1f5b55}
.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:7px;margin:12px 0}
.card{padding:9px 10px;background:#f2f6f8;color:#526978;border-radius:8px;font-size:12px}
.card b{display:block;font-size:20px;color:#183748}.scroll{overflow:auto;margin-top:10px}
table{border-collapse:collapse;width:100%;font-size:13px;white-space:nowrap}td,th{padding:7px;text-align:right;border-bottom:1px solid #e5edf0}
td:first-child,th:first-child{text-align:left;padding-left:3px}th{font-weight:600;color:#567080;background:#f7f9fb}
td small{font-size:11px;display:block}td b{color:#006e67}.selectedRow{background:#eff9f6}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:12px}
.pair>div{min-width:0;padding:12px;border-radius:8px;background:#f4f7fa}
.pair>div:nth-child(2){background:#f0f9f7}.pair p{overflow-wrap:anywhere}
summary{font-weight:600;cursor:pointer}details p{margin-top:10px}
#seedmap{display:grid;gap:4px;grid-template-columns:repeat(auto-fit,minmax(40px,1fr));margin:12px 0}
#seedmap button{font-size:12px;border:1px solid transparent;padding:5px 2px}
#seedmap .win{background:#c8eee3;color:#045c4b}#seedmap .loss{background:#ffddd2;color:#812e0a}
#seedmap .both{background:#dce9f5;color:#255278}#seedmap .none{background:#edf0f2;color:#4e6371}
#seedmap button[aria-pressed=true]{border:2px solid #102f4c;padding:4px 1px}
.trace{display:grid;grid-template-columns:60px 95px 1fr;gap:5px;padding:6px 0;border-bottom:1px solid #dce6ea;
 font-size:12px;overflow-wrap:anywhere}.trace:last-child{border:0}.trace span:nth-child(3){color:#566e80}
.trace.hot,.trace.hot span:nth-child(3){color:#a3400a;font-weight:bold}.trace b{font-weight:600}
#sources{overflow-wrap:anywhere;font-family:monospace}footer{margin-top:16px}button.link{padding:2px 5px;font-size:12px}
@media(max-width:1030px){.layout{grid-template-columns:1fr}#bars{display:grid;grid-template-columns:1fr 1fr;gap:3px}}
@media(max-width:720px){#bars,.pair{grid-template-columns:1fr}.grid{grid-template-columns:repeat(2,1fr)}
section,details{padding:13px}.bar{padding:5px}header label,header select{width:100%}td,th{padding:6px 4px}}
</style></head>
<body><main><header><div><small>空间机器人　/　双臂动态抓取　·　配对实验</small>
<h1>抓取成功率与提前接触</h1><p id="context"></p></div>
<label><small>选择与 V1 对照的算法</small><select id="variant"></select></label></header>
<noscript>请在浏览器中启用 JavaScript 以查看本页内嵌的仿真实验。</noscript>
<div class="layout">
<section><div class="row"><h2>各工况的配对结果</h2>
<select id="metric" aria-label="切换统计指标">
<option value="success">抓取成功率</option><option value="early_contact">提前接触率</option>
<option value="aborted">主动退出率</option><option value="clean_abort">无接触主动退出率</option>
<option value="safe_refusal">无接触拒抓率</option><option value="timeout">超时率</option>
<option value="unexpected">非预期接触率</option><option value="closed">进入闭合比例</option>
</select></div><p><i class="key a"></i>V1<i class="key b"></i><span id="legend"></span>　每条满格为 100%</p>
<div id="bars"></div><p>选中工况可查看同一批种子的变化。不可达和视觉全失用于检查拒抓，请切换到无接触拒抓率。</p></section>
<div class="stack"><section aria-live="polite">
<div class="row"><h2 id="caseName"></h2><span class="kicker" id="n"></span></div>
<p id="parameters"></p><p class="banner" id="goal"></p>
<div class="grid" id="matrix"></div><p id="delta"></p>
<div class="scroll"><table id="score"></table></div>
<p>括号内为各组比例的 Wilson 95% 区间。终态 ABORT 与提前接触可能出现在同一次仿真。</p></section>
<section><h2>接触质量与用时</h2><div class="scroll"><table id="quality"></table></div>
<p>每格依次为中位数、第 95 百分位和最大值。只统计有对应观测的试验，末列为两侧均有观测时逐对相减的中位数。</p></section>
</div></div>
<section class="wide" id="diagnostics"><div class="row"><h2 id="diagnosticTitle">规划与接近</h2><small id="diagnosticCase"></small></div>
<div class="grid" id="guidance"></div><div class="pair" id="planning"></div>
<p>每次试验可能请求多个窗口，每个窗口可筛选多个候选构型。分支名表示逆运动学初值。被丢弃的搜索结果没有计入选用分支。接近阶段的统计只计实际采到该指标的试验。</p></section>
<section class="wide" id="ablation"><div class="row"><h2>消融实验</h2><small id="abCase"></small></div>
<div class="scroll"><table id="abTable"></table></div><p id="abNote"></p></section>
<section class="wide"><div class="row"><h2 id="failureTitle">首次触发保护的原因</h2><small>仅计未通过验收的试验</small></div>
<div class="pair" id="failures"></div><p>先找首次 RELEASE 或 ABORT 的原因。若没有这类事件，则显示验收器的首条失败原因。最终退出信息可能来自后续重试。</p></section>
<section class="wide"><div class="row"><h2>逐个种子查看状态变化</h2>
<select id="filter" aria-label="筛选种子"><option value="all">全部配对</option>
<option value="win">仅候选成功</option><option value="loss">仅 V1 成功</option>
<option value="early">任一版本提前接触</option><option value="none">两侧均未抓取成功</option></select></div>
<p>底色和符号表示抓取结果。＋ 仅候选成功，− 仅 V1 成功，＝ 两者成功，· 两者均未成功。数字对应随机种子。</p>
<div id="seedmap"></div><div class="pair" id="traces"></div></section>
<details class="wide"><summary>指标定义、样本范围与复核方法</summary>
<p>每对试验使用相同的初始运动条件、视觉噪声随机种子与物理参数。默认 12 组工况采用 200 Hz 控制与仿真步长、20 Hz 合成位姿及 50 ms 延迟。使用合成观测的目的是隔离控制算法差异。结果不能代表实际相机、真实空间目标或所有初始姿态。视觉全失时各个种子都没有可用观测，重复运行无法提供独立的传感器样本。</p>
<p>抓取验收要求完成 5 秒保持，六指有效受力时间至少占 99%，连续失载不超过 50 ms，相对滑移小于 3 mm，相对角漂移小于 2°，单指峰值不超过 16 N。还须完成规定扰动、未越臂关节限位且没有非预期接触。</p>
<p>提前接触包含首次闭合指令之前的有效指垫碰盘、控制器显式早碰标记或提前接触保护事件。触觉来自上一物理步，因此与 CLOSE 同一采样时刻读到的接触也计入。非预期接触指评估器记录的非指定接触对，提前碰到正确的盘也可能只出现在提前接触一项。</p>
<p>主动退出按终态 ABORT 统计，可能发生在碰撞之后。无接触主动退出还要求未闭合、未报告早碰、没有任何指垫载荷或非预期接触。无接触拒抓在此基础上也计入相同条件下的超时。不可达和全丢帧应优先检查拒抓，单看抓取成功率会误读这两个工况。</p>
<p>单指力峰值取出现有效指垫接触或正指垫载荷的试验，滑移只在有保持时间的试验中计算。没有观测时显示横线。成功用时包括保持，终止时间也包含退出和超时。两侧均有观测的子集可能很小，请同时查看样本数。</p>
<p>成功率差按候选减 V1 计算。配对检验使用不一致对的双侧精确 McNemar 检验，未做多重比较校正。研发目标按样本点估计核对，置信区间和小规模消融只作探索性参考。不同工况可能复用同一噪声种子，页面没有把它们当成独立同分布样本合并。</p>
<p>保留每个算法目录中的 manifest.json 和 trials.jsonl 可复核配置、事件与种子。下方列出运行时记录的控制源码 SHA-256。</p><p id="sources"></p>
</details><footer>离线实验页　·　所有数据均已嵌入　·　MuJoCo 自由漂浮双臂仿真</footer>
</main><script id="raw" type="application/json">__DATA__</script><script>
const D=JSON.parse(document.getElementById('raw').textContent), $=id=>document.getElementById(id);
const names={v1:'第一版 V1',full:'第二版 V2',guard:'接近保护',redundancy:'冗余与奇异规避',timing:'抓取时机',multi_seed:'多初值逆解',no_mpc:'V2 去掉局部预测优化'};
const cases={static:'静止目标',translation:'平移 5 mm/s',v10:'平移 10 mm/s',v20:'平移 20 mm/s',rotation:'偏航 0.5°/s',yaw1:'偏航 1°/s',yaw3:'偏航 3°/s',combined:'平移与旋转',noise1:'噪声 1 mm / 0.1°',noise5:'噪声 5 mm / 2°',unreachable:'目标不可达',blind:'视觉全失'};
const ctext={static:'目标初始线速度和角速度均为零。',unreachable:'初始位置沿 X 方向额外偏移 2 m。',blind:'丢帧率为 100%，仿真上限为 1 秒。',combined:'初始线速度为 (0, 5, 1) mm/s，角速度为 (3, 1, 6) mrad/s。'};
const labels={success:'抓取成功',early_contact:'提前接触',aborted:'主动退出',clean_abort:'无接触主动退出',safe_refusal:'无接触拒抓',timeout:'超时',unexpected:'非预期接触',closed:'进入闭合'};
const tags={PLAN:'窗口搜索',SEARCH:'搜索',TURN:'转腕',MATCH:'匹配',SYNC:'同步',APPROACH:'接近',CLOSE:'闭合',HOLD:'保持',DONE:'完成',ABORT:'中止',RELEASE:'释放',RETREAT:'撤回',LOST:'失去观测',TOUCH:'首次碰盘'};
const esc=x=>String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const whyText={'premature contact':'闭合前碰盘','cannot synchronize':'未能同步跟踪','lost vision during retreat':'回撤时失去视觉','no collision-free common intercept':'未找到无碰撞的双臂共同拦截位置','outside motion envelope':'目标运动超出规划范围','timeout or stopped in SEARCH':'搜索阶段超时或停止','insufficient visual confidence':'视觉估计置信度不足','lost approach margin':'接近裕量不足','approach forecast unsafe':'预测接近不安全','incomplete grasp':'合拢后受力不足','retry limit':'达到重试上限','contact loss or slip':'失去接触或滑移','observation timeout':'观测超时','outside reach envelope':'超出可达范围','turn bounds':'转腕阶段超出运动约束','turn IK':'转腕逆解不收敛','future mobility':'后续运动能力不足','discontinuous IK':'相邻逆解不连续','turn clearance':'转腕间隙不足','rollout contact or warning':'动力学预演出现接触或警告'};
const explain=w=>whyText[w]?whyText[w]+' · '+esc(w):esc(w);
const f=(v,n=2)=>v==null?'—':v.toFixed(n), pct=v=>f(100*v,1)+'%', sign=v=>(v>0?'+':'')+f(v,1);
const header=a=>'<thead><tr>'+a.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead>';
const row=a=>'<tr>'+a.map(x=>'<td>'+x+'</td>').join('')+'</tr>';
const options=Object.keys(D.groups);
let tag=options.includes('full')?'full':options[0], c='v20', seed=null;
$('variant').innerHTML=options.map(k=>'<option value="'+k+'">'+names[k]+'</option>').join('');
$('variant').value=tag;
$('sources').innerHTML=Object.entries(D.manifests).map(([k,m])=>names[k]+'　'+esc(m.source_sha256)).join('<br>');
function drawBars(){
 const metric=$('metric').value,[a,b]=D.groups[tag];
 $('legend').textContent=names[tag];
 $('bars').innerHTML=Object.keys(b).map(k=>{
  const x=a[k].rates[metric],y=b[k].rates[metric];
  return '<button data-case="'+k+'" aria-pressed="'+(k===c)+'" class="bar '+(k===c?'selected':'')+'"><span class="'+(b[k].negative_control?'negative':'')+'">'+(cases[k]||k)+'</span>'+
    '<span class="rail"><b><i class="a" style="width:'+pct(x)+'"></i></b><b><i class="b" style="width:'+pct(y)+'"></i></b></span>'+
    '<span class="numbers"><span>'+pct(x)+'</span><b>'+pct(y)+'</b></span></button>';
 }).join('');
}
function quality(x){
 return x.n?f(x.p50,3)+' / '+f(x.p95,3)+' / '+f(x.max,3)+'<small>n = '+x.n+'</small>':'—';
}
function details(){
 const [a,b]=D.groups[tag].map(g=>g[c]), p=D.pairs[tag][c], s=p.success;
 $('context').textContent=Object.keys(D.groups[tag][1]).length+' 组工况　·　相同初态与噪声种子　·　合成视觉位姿';
 $('caseName').textContent=cases[c]||c;
 $('n').textContent=p.n+' 对试验';
 $('parameters').textContent=ctext[c]||(c.startsWith('noise')?ctext.combined+' 图中噪声表示各轴标准差。':c.startsWith('yaw')||c==='rotation'?'初始运动只有绕 Z 轴的角速度。':c.startsWith('v')||c==='translation'?'初始运动只有沿 Y 轴的线速度。':c);
 const cfg=D.config[c];
 $('parameters').textContent+=' 视觉 '+cfg.hz+' Hz，延迟 '+f(cfg.delay*1000,0)+' ms，丢帧 '+pct(cfg.drop)+'。';
 $('goal').textContent=b.negative_control?'拒抓检查　'+names[tag]+' 有 '+b.counts.safe_refusal+' / '+p.n+' 次未闭合且无接触地退出或超时。':
  b.goal==null?'探索工况，未设固定成功率门槛。':('完整 V2 的研发目标为 '+pct(b.goal)+'。'+(tag==='full'&&p.n>=100?'本批成功率 '+pct(b.fraction)+(b.fraction>=b.goal?' 达到':' 未达到')+'该目标。':'此批仅供比较。'));
 $('matrix').innerHTML=[['两者成功',s.both],['仅候选成功',s.only_b],['仅 V1 成功',s.only_a],['两者均未成功',s.neither]].map(([k,v])=>'<div class="card">'+k+'<b>'+v+'</b></div>').join('');
 $('delta').textContent='抓取成功率变化 '+sign(s.delta_pp)+' 个百分点。配对检验 p = '+(s.p_exact<.001?s.p_exact.toExponential(2):f(s.p_exact,3))+'。';
 const rate=(g,k)=>g.counts[k]+' / '+g.n+'<small>('+g.ci95[k].map(pct).join(' – ')+')</small>';
 $('score').innerHTML=header(['事件','V1',names[tag],'变化 / 百分点'])+Object.entries(labels).map(([k,v])=>row([v,rate(a,k),rate(b,k),'<b>'+sign(p[k].delta_pp)+'</b>'])).join('');
 const q={peak_normal_N:'单指力峰值 / N',max_slip_mm:'最大滑移 / mm',first_contact_s:'首次碰盘 / s',success_s:'成功用时 / s',sim_s:'终止时间 / s'};
 $('quality').innerHTML=header(['指标','V1',names[tag],'配对差值'])+Object.entries(q).map(([k,label])=>{
  const d=p.paired_delta[k];
  return row([label,quality(a.metrics[k]),quality(b.metrics[k]),d.n?f(d.p50,3)+'<small>n = '+d.n+'</small>':'—']);
 }).join('');
 $('failureTitle').textContent=(cases[c]||c)+' · 首次触发保护的原因';
 $('failures').innerHTML=[a,b].map((g,i)=>'<div><h3>'+(i?names[tag]:'V1')+'　'+(g.n-g.passed)+' / '+g.n+' 未通过</h3>'+
   (Object.entries(g.failures.trigger).map(([why,n])=>'<p><b>'+n+'</b>　'+esc(why)+'</p>').join('')||'<p>全部通过</p>')+'</div>').join('');
}
function diagnostics(){
 const g=D.groups[tag][1][c], p=g.planning, m=g.metrics;
 const sigma=m.min_approach_sigma, radial=m.max_approach_radial_mm, pause=m.pause_s;
 $('diagnostics').hidden=!(p.jobs||sigma.n||radial.n);
 $('diagnosticTitle').textContent=names[tag]+' · 规划与接近';
 $('diagnosticCase').textContent=cases[c]||c;
 const median=x=>f(x.p50,3);
 $('guidance').innerHTML=[['规划请求',p.jobs+' 次','丢弃 '+p.discarded+' 次，无解 '+p.no_candidate+' 次'],
  ['最小有效奇异值',median(sigma),'接近阶段，n = '+sigma.n],['最大横向偏差 / mm',median(radial),'接近阶段，n = '+radial.n],
  ['轴向暂停 / s',median(pause),'接近阶段，n = '+pause.n]].map(([k,v,a],i)=>'<div class="card">'+k+(i?' · 中位数':'')+'<b>'+v+'</b>'+a+'</div>').join('');
 $('planning').hidden=!p.jobs;
 $('planning').style.display=p.jobs?'grid':'none';
 $('planning').innerHTML=[['选用的逆解分支',p.selected_branches],['规划器记录的候选淘汰原因',p.rejected_candidates]].map(([k,v])=>'<div><h3>'+k+'</h3>'+
  (Object.entries(v).map(([why,n])=>'<p><b>'+n+'</b>　'+explain(why)+'</p>').join('')||'<p>无记录</p>')+'</div>').join('');
}
function ablations(){
 const keys=Object.keys(D.full).filter(k=>D.full[k][c]);
 $('abCase').textContent=cases[c]||c;
 $('abTable').innerHTML=keys.length?header(['候选算法','配对数','V1 成功','候选成功','完整 V2 成功','候选早碰','候选退出','相对完整 V2 / 百分点'])+keys.map(k=>{
  const x=D.pairs[k][c], y=D.full[k][c];
  return row(['<button class="link" data-tag="'+k+'">'+names[k]+'</button>',x.n,x.success.only_a+x.success.both,
   x.success.only_b+x.success.both,y.success.only_a+y.success.both,x.early_contact.only_b+x.early_contact.both,x.aborted.only_b+x.aborted.both,sign(y.success.delta_pp)]);
 }).join(''):'';
 $('abNote').textContent=keys.length?'每行只使用该消融版本实际跑过的种子。点击算法名切换到该组的逐对详情。小样本不能单独证明模块的因果贡献。':'当前工况没有与完整 V2 配对的消融数据。可选择平移 20 mm/s 或偏航 1°/s。';
}
function outcomes(i){
 const a=D.rows.v1[c][i], b=D.rows[tag][c][i];
 return [a,b,a.ok?(b.ok?'both':'loss'):(b.ok?'win':'none')];
}
function trace(name,r){
 const seq=r.events.slice();
 if(r.touch!=null)seq.unshift([r.touch,'TOUCH',r.early?'发生在闭合指令前或触发提前接触保护':'有效指垫与抓取盘接触']);
 const title=r.ok?'抓取成功':r.safe?'无接触拒抓':r.end==='ABORT'?'主动退出':'未通过';
 return '<div><h3>'+name+'　·　种子 '+seed+'　·　'+title+'</h3><p>结束 '+f(r.sim,3)+' s　单指峰值 '+f(r.force,3)+' N　滑移 '+f(r.slip,3)+' mm　有效保持 '+f(r.hold,3)+' s</p>'+
   (r.stop?'<p>验收信息　'+explain(r.stop)+'</p>':'')+
   (r.sigma==null?'':'<p>接近最小有效奇异值 '+f(r.sigma,4)+(r.radial==null?'':'　横向偏差峰值 '+f(r.radial,3)+' mm　轴向暂停 '+f(r.pause,3)+' s')+'</p>')+
   r.jobs.map(j=>'<p>规划返回 '+f(j.t,3)+' s　'+(j.branch?(j.discarded?'已丢弃 ':'选用 ')+esc(j.branch)+'，预测最小间隙 '+f(j.clearance,2)+' mm':'没有可选分支')+'</p>').join('')+
   seq.sort((x,y)=>x[0]-y[0]).map(([t,k,w])=>'<div class="trace '+(['ABORT','RELEASE'].includes(k)||(k==='TOUCH'&&r.early)?'hot':'')+'"><span>'+f(t,3)+' s</span><b>'+esc(tags[k]||k)+'</b><span>'+explain(w)+'</span></div>').join('')+'</div>';
}
function seeds(){
 const filter=$('filter').value, values=D.pairs[tag][c].seeds.filter(i=>{
  const [a,b,k]=outcomes(i);
  return filter==='all'||k===filter||(filter==='early'&&(a.early||b.early));
 });
 if(!values.includes(seed))seed=values[0];
 const symbols={win:'＋',loss:'−',both:'＝',none:'·'};
 $('seedmap').innerHTML=values.map(i=>{
  const k=outcomes(i)[2];
  return '<button class="'+k+'" data-seed="'+i+'" aria-pressed="'+(i===seed)+'">'+symbols[k]+i+'</button>';
 }).join('')||'<p>没有符合条件的配对</p>';
 $('traces').innerHTML=values.length?trace('V1',D.rows.v1[c][seed])+trace(names[tag],D.rows[tag][c][seed]):'';
}
function update(){
 const available=Object.keys(D.groups[tag][1]);
 if(!available.includes(c))c=available.includes('v20')?'v20':available[0];
 $('variant').value=tag;
 drawBars();details();diagnostics();ablations();seeds();
}
$('variant').onchange=e=>{tag=e.target.value;update()};
$('metric').onchange=drawBars;
$('filter').onchange=seeds;
$('bars').onclick=e=>{const b=e.target.closest('button');if(b){c=b.dataset.case;update()}};
$('abTable').onclick=e=>{const b=e.target.closest('button');if(b){tag=b.dataset.tag;update()}};
$('seedmap').onclick=e=>{const b=e.target.closest('button');if(b){seed=Number(b.dataset.seed);seeds()}};
update();
</script></body></html>"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=BASE)
    p.add_argument('--out', type=Path, help='HTML path, default <root>/comparison.html')
    p.add_argument('--variants', nargs='+', choices=VARIANTS, help='include v1')
    args = p.parse_args()
    print(build(args.root, args.out, args.variants))


if __name__ == '__main__':
    main()
