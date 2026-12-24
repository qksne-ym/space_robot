"""Build a self-contained Chinese course with both versions and the paired trial data."""
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZIP_DEFLATED, ZipFile

from bs4 import BeautifulSoup
from vision_grasp.tools.export_study import ROOT, VG, BOOK, BOARD, resources

OUT = ROOT/'space_grasp_study_v2.zip'
BASE = VG/'results/v2'
INDEX = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>自由漂浮双臂抓取 · 离线学习</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#edf3f6;color:#173343;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1130px;margin:auto;padding:clamp(18px,4vw,52px)}
header{border-radius:22px;overflow:hidden;background:#08111b;color:#ecf4fa;display:grid;grid-template-columns:46% 54%;align-items:center}
header div{padding:26px 12px 26px 30px}header img{display:block;width:100%}
small{font-size:13px;font-weight:650;color:#58e2c7;letter-spacing:.1em}
h1{font-size:clamp(23px,3vw,36px);line-height:1.3;letter-spacing:.02em;margin:.42em 0}
p{margin:.2em 0;color:#4b6170}header p{font-size:15px;color:#c1cfdd}
nav,section{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:18px 0}
a{color:#006c67;text-underline-offset:3px}
nav a{display:block;padding:18px 24px;border:1px solid #d5e1e8;background:#fff;border-radius:14px;text-decoration:none}
nav a:hover,nav a:focus-visible{border-color:#078076;background:#f7fffe}
nav b{display:block;font-size:19px;margin-bottom:5px}nav p{font-size:15px}h2{font-size:18px;margin:0 0 .2em}
section{background:#dfe9ee;padding:22px;border-radius:14px}section a{display:inline-block;margin-right:12px}
footer{font-size:14px;color:#526673}
@media(max-width:800px){header,nav,section{grid-template-columns:1fr}header div{padding:22px}nav a{padding:16px}}
</style></head>
<body><main>
<header><div><small>空间机器人　/　第一版与第二版</small>
<h1>从提前碰盘到双臂抓稳</h1>
<p>先看同一颗目标星以 20 mm/s 横移时，两版控制器分别做了什么。再读规划与控制的推导，最后回到原始记录检验结论。</p>
</div><img src="vision_grasp/results/v2/live/capture.png" alt="第二版图像联调，六个指垫稳定承载"></header>
<nav>
<a href="vision_grasp/横移对照.html"><b>01　并排看两次抓取</b><p>先按首次接触对齐，退回一秒，再以 0.25 倍速观察两只手的误差和六指载荷。</p></a>
<a href="vision_grasp/学习手册.html"><b>02　读 14 章学习手册</b><p>00–07 章建立第一版基础。08–13 章从奇异位形和时间窗口讲到自适应估计、模型预测控制及实验证据。</p></a>
<a href="vision_grasp/第二版抓取复盘.html"><b>03　逐拍看图像联调</b><p>跳到 PLAN 了解候选选择。点击 APPROACH 看推进速度，点击 HOLD 看 5 秒抗扰保持。</p></a>
<a href="vision_grasp/results/v2/comparison.html"><b>04　按种子查实验</b><p>在 12 个工况中比较两版成功率和提前接触。查看单次失败记录，再对照五组消融实验。</p></a>
</nav>
<section>
<div><h2>从第一版接着学</h2>
<a href="vision_grasp/docs/压力测试诊断.html">压力测试诊断</a><a href="vision_grasp/抓取复盘.html">第一版复盘</a>
<a href="vision_grasp/学习手册.html#chapter-08">从第八讲开始</a></div>
<div><h2>单独看视频和数据</h2>
<a href="vision_grasp/results/v2/live/capture.mp4">第二版录像</a><a href="vision_grasp/results/live/capture.mp4">第一版录像</a>
<a href="vision_grasp/results/v2/comparison.csv">统计表</a><a href="vision_grasp/学习手册.html#chapter-13">读实验分析</a></div>
</section>
<footer>完整解压后打开 index.html。观看和复盘可以离线进行。源码与示例日志供查阅，运行实验请用完整工程。外部参考资料需要联网。</footer>
</main></body></html>"""


def export():
    pages = {BOOK, BOARD, VG/'横移对照.html', VG/'第二版抓取复盘.html',
             VG/'docs/压力测试诊断.html', BASE/'comparison.html'}
    files = pages | {VG/'README.md', VG/'tools/katex/LICENSE', VG/'results/live/capture.mp4',
                     BASE/'live/capture.png', BASE/'live/capture.mp4', VG/'results/stress/summary.json',
                     VG/'results/campaign/manifest.json', VG/'results/stress/manifest.json'}
    for page in pages:
        files.update(resources(page))
    for pattern in ('docs/*.md','docs/camera/*.png','**/*.py','**/*.txt'):
        files.update(p for p in VG.glob(pattern) if 'results' not in p.parts)
    files.update(p for p in (ROOT/'vision_grasp_plan').iterdir() if p.is_file())
    files.update(p for p in BASE.rglob('*') if p.is_file() and
                 p.suffix in ('.csv','.json','.jsonl','.log'))
    names = {p.relative_to(ROOT).as_posix() for p in files}
    homepage = BeautifulSoup(INDEX,'html.parser')
    anchors = {node['id'] for node in BeautifulSoup(BOOK.read_text(),'html.parser').select('[id]')}
    for tag,attr in [('a','href'),('img','src')]:
        for element in homepage.select(tag):
            u=urlsplit(element[attr])
            assert unquote(u.path) in names, u.path
            assert not u.fragment or unquote(u.fragment) in anchors, u.fragment
    with ZipFile(OUT,'w',compression=ZIP_DEFLATED,compresslevel=6) as archive:
        archive.writestr('index.html',INDEX)
        archive.writestr('README.txt',('完整解压，双击 index.html。请保留目录结构。推荐桌面版 Chrome、Edge 或 Firefox。\n'
                            '观看不需要服务器或 Python。手册内的终端实验请在完整工程中运行。\n').encode('utf-8-sig'))
        for path in sorted(files):
            archive.write(path,path.relative_to(ROOT).as_posix())
    with ZipFile(OUT) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == names | {'README.txt','index.html'}
    print(OUT, len(names)+2, 'files', OUT.stat().st_size, 'bytes')


if __name__ == '__main__':
    export()
