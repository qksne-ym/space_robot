"""Export the manual with its local source references, replay and movie for offline study."""
from pathlib import Path
from urllib.parse import urlsplit,unquote
from zipfile import ZipFile,ZIP_DEFLATED
from bs4 import BeautifulSoup
import re

ROOT=Path(__file__).resolve().parents[2]
VG=ROOT/'vision_grasp'
BOOK=VG/'学习手册.html'
BOARD=VG/'抓取复盘.html'
MOVIE=VG/'results/live/capture.mp4'
OUT=ROOT/'space_grasp_study.zip'

def resources(page):
    doc=BeautifulSoup(page.read_text(encoding='utf-8'),'html.parser')
    for tag,attr in [('a','href'),('img','src'),('script','src'),('video','src'),('link','href')]:
        for node in doc.select(f'{tag}[{attr}]'):
            item=urlsplit(node[attr])
            if item.scheme or item.netloc or not item.path:
                continue
            path=(page.parent/unquote(item.path)).resolve()
            path.relative_to(ROOT)
            if not path.is_file():raise FileNotFoundError(path)
            yield path

def export():
    files={BOOK,BOARD,MOVIE,VG/'docs/压力测试诊断.html',VG/'README.md',ROOT/'vision_grasp_plan/pose_examples.jsonl',
           VG/'results/stress/summary.json',VG/'results/campaign/manifest.json',
           VG/'results/stress/manifest.json'}
    for page in [BOOK,BOARD]:
        files.update(resources(page))
    files.update(VG.glob('docs/0*.md'))
    files.update(VG.glob('docs/camera/*.png'))
    files.update(VG.glob('tools/katex/LICENSE'))
    index="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>空间双臂抓取 · 离线学习</title>
<style>
*{box-sizing:border-box}body{background:#f1f5f6;color:#123045;font:17px/1.8 system-ui,sans-serif;margin:auto;max-width:860px;padding:5vh 5vw}
small{color:#006f6b;font-weight:650}h1{font-size:clamp(25px,5vw,40px);margin:.25em 0;line-height:1.4}p{margin:.5em 0 1.4em;color:#354f60}
a{display:block;color:inherit;background:white;text-decoration:none;border:1px solid #dce6e9;padding:18px 24px;border-radius:12px;margin:12px 0}
a:hover,a:focus-visible{border-color:#008c83;background:#f8ffff}b{display:block;color:#056a65;font-size:19px}footer{font-size:14px;margin-top:28px;color:#345569}
</style><body>
<small>空间机器人　/　离线学习</small>
<h1>视觉引导的空间双臂抓取</h1>
<p>先看两只手如何抓稳，再用交互曲线和教程解释每一个动作。</p>
<a href="vision_grasp/results/live/capture.mp4"><b>01　看抓取录像　↗</b>约 25 秒。观察转腕、跟踪、慢速接近、手指闭合和扰动后的保持。</a>
<a href="vision_grasp/抓取复盘.html"><b>02　打开交互复盘　↗</b>点首次接触或跳到 19.275 秒，慢放到 19.555 秒，比较六根手指的受力变化。</a>
<a href="vision_grasp/学习手册.html"><b>03　阅读八章手册　↗</b>从第 00 章开始。第 04 章介绍运动规划，第 06 章讲解接触控制，第 07 章分析压力测试。</a>
<a href="vision_grasp/docs/压力测试诊断.html"><b>04　看 12 次未抓取的原因　↗</b>对比横移与偏航时两只手的误差曲线，了解提前触碰、规划未通过和视觉噪声的区别。</a>
<footer>已解压后可离线使用，无需 Python 或服务器连接。请保留整个目录。手册中的终端命令在完整工程环境里运行。外部参考资料需联网访问。</footer>
</body></html>"""
    with ZipFile(OUT,'w',compression=ZIP_DEFLATED,compresslevel=6) as z:
        z.writestr('index.html',index)
        z.writestr('README.txt','请完整解压缩到本地目录，用 Chrome、Edge 或 Firefox 打开 index.html。\n观看无需连接服务器。运行算法请使用完整工程的根目录。\n'.encode('utf-8-sig'))
        for path in sorted(files):
            z.write(path,path.relative_to(ROOT).as_posix())
    with ZipFile(OUT) as z:
        assert z.testzip() is None
        names=set(z.namelist())
        assert all(str(path.relative_to(ROOT)) in names for path in files)
        assert all(uri in names for uri in re.findall(r'href="([^"]*)"',index))
        assert len(names)==len(files)+2
        print(OUT,len(names),'files',OUT.stat().st_size,'bytes')
if __name__=='__main__':
    export()
