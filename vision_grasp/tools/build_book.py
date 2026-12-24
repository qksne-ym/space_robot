"""从 docs 下两位数字开头的 Markdown 生成独立离线手册。

.venv/bin/python -m pip install -r vision_grasp/tools/requirements-book.txt
.venv/bin/python vision_grasp/tools/build_book.py

KaTeX 在 QuickJS 中预渲染。第三方 KaTeX 发行文件和 MIT 授权见 tools/katex。
"""
import base64
from dataclasses import dataclass
import html
import mimetypes
import os
from pathlib import Path
import re
from urllib.parse import quote, unquote, urlsplit

from bs4 import BeautifulSoup
import markdown
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import TextLexer, get_lexer_by_name
from pygments.util import ClassNotFound
import quickjs


TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
DOCS = ROOT / "docs"
OUT = ROOT / "学习手册.html"
KATEX = TOOLS / "katex"
CODE_STYLE = HtmlFormatter(nowrap=True, style="monokai")
esc = html.escape

# 代码先于公式匹配。完整公式先替换成纯文本，以免 Markdown 解析下标和反斜杠。
MARKUP = re.compile(
    r"(?P<code>^[ ]{0,3}(?P<fence>`{3,}|~{3,})[^\n]*\n.*?^[ ]{0,3}(?P=fence)[ \t]*$"
    r"|(?P<ticks>`+)[^\n]*?(?P=ticks))"
    r"|\\\[(?P<brackets>.+?)\\\]"
    r"|\\\((?P<parens>.+?)\\\)"
    r"|(?<!\\)\$\$(?P<double>.+?)\$\$"
    r"|(?<!\\)\$(?!\$)(?P<single>[^\n$]+?)(?<!\\)\$",
    re.M | re.S,
)


def data_uri(path, mime=None):
    mime = mime or mimetypes.guess_type(path)[0] or "application/octet-stream"
    return "data:" + mime + ";base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def katex_styles():
    css = (KATEX / "katex.min.css").read_text(encoding="utf8")

    def embed(match):
        uri = data_uri(KATEX / "fonts" / match[1], "font/woff2")
        return f'src:url({uri}) format("woff2")'

    css, count = re.subn(r"src:url\(fonts/([-\w]+\.woff2)\)[^}]+", embed, css)
    if not count or "url(fonts/" in css:
        raise ValueError("KaTeX 字体未能全部嵌入")
    return css


class Math:
    def __init__(self):
        self.ctx = quickjs.Context()
        self.ctx.set_max_stack_size(4 * 1024**2)
        self.ctx.eval("var console={warn:function(){}}")
        self.ctx.eval((KATEX / "katex.min.js").read_text(encoding="utf8"))
        self.render = self.ctx.eval("""
            (tex,display)=>katex.renderToString(tex, {
                displayMode:display, strict:'ignore', throwOnError:true, trust:false
            })
        """)
        self.formulas = {}

    def protect(self, source, path):
        def replace(m):
            if m["code"]:
                return m[0]
            display = m["brackets"] is not None or m["double"] is not None
            formula = m[m.lastgroup].strip()
            key = f"VGBOOKFORMULA{len(self.formulas)}END"
            try:
                tex = self.render(formula, display)
            except quickjs.JSException as exc:
                line = source.count("\n", 0, m.start()) + 1
                raise ValueError(f"{path}:{line} 公式错误 {formula}\n{str(exc)[:300]}") from exc
            self.formulas[key] = f'<span class="equation">{tex}</span>' if display else tex
            return key

        return MARKUP.sub(replace, source)

    def restore(self, text):
        return re.sub(r"VGBOOKFORMULA\d+END", lambda m: self.formulas[m[0]], text)


@dataclass
class Chapter:
    path: Path
    body: BeautifulSoup
    number: str
    title: str
    anchor: str
    sections: list
    aliases: dict


def chapter(path, math):
    body = BeautifulSoup(markdown.markdown(
        math.protect(path.read_text(encoding="utf8"), path),
        extensions=["fenced_code", "tables", "sane_lists"],
    ), "html.parser")
    if len(body.find_all("h1")) != 1:
        raise ValueError(f"{path} 需要一个一级标题")
    number = path.name[:2]
    anchor = "chapter-" + number
    raw = body.h1.get_text(strip=True)
    title = re.sub(r"^(?:\d\d|第[一二三四五六七八九十0-9]+[讲章])[\s、·.：]*", "", raw)
    sections, aliases = [], {}
    for i, header in enumerate(body.find_all(re.compile("^h[1-6]$"))):
        label = header.get_text().strip()
        ident = f"{anchor}-{i}" if i else anchor
        for alias in (label, re.sub(r"[^\w\- ]", "", label.lower()).replace(" ", "-"), ident):
            aliases.setdefault(alias, ident)
        if not i:
            header.string = title
            continue
        header["id"] = ident
        if header.name == "h2":
            sections.append((ident, label))
        link = body.new_tag("a", href="#" + ident, attrs={"class": "permalink", "aria-label": "本节链接"})
        link.string = "#"
        header.append(link)
    for table in body.find_all("table"):
        table.wrap(body.new_tag("div", attrs={"class": "table-scroll"}))
    for pre in body.find_all("pre"):
        code = pre.find("code")
        if not code:
            continue
        lang = next((c[9:] for c in code.get("class", []) if c.startswith("language-")), "text")
        try:
            lexer = get_lexer_by_name(lang, stripnl=False, ensurenl=False)
        except ClassNotFound:
            lexer = TextLexer(stripnl=False, ensurenl=False)
        markup = highlight(code.get_text(), lexer, CODE_STYLE)
        # 必须在 pre 内解析，否则 HTML 解析器会把高亮片段间的缩进折叠成单个空格。
        wrapped = BeautifulSoup(f"<pre><code>{markup}</code></pre>", "html.parser")
        if wrapped.code.get_text() != code.get_text():
            raise ValueError(f"{path} 代码高亮改变了示例文本")
        code.replace_with(wrapped.code)
        box = pre.wrap(body.new_tag("div", attrs={"class": "highlight"}))
        box.insert(0, BeautifulSoup(
            f'<div class="bar">{esc(lang)}<button type="button" class="copy">复制代码</button></div>',
            "html.parser"))
    return Chapter(path, body, number, title, anchor, sections, aliases)


def update_links(ch, chapters):
    for tag in ch.body.find_all(["a", "img"]):
        attr = "src" if tag.name == "img" else "href"
        if attr not in tag.attrs:
            continue
        url = urlsplit(tag[attr])
        if url.scheme or url.netloc:
            if attr == "src" and url.scheme != "data":
                raise ValueError(f"{ch.path} 离线手册需要本地图片 {tag[attr]}")
            continue
        path = (ch.path.parent / unquote(url.path)).resolve() if url.path else ch.path
        if not path.exists():
            raise FileNotFoundError(f"{ch.path} 的链接 {tag[attr]} 指向的文件不存在")
        if attr == "src":
            tag[attr] = data_uri(path)
        elif path in chapters:
            dest = chapters[path]
            label = unquote(url.fragment)
            if label and label not in dest.aliases:
                raise ValueError(f"{ch.path} 无效章节锚点 {tag[attr]}")
            tag[attr] = "#" + (dest.aliases[label] if label else dest.anchor)
        else:
            tag[attr] = url._replace(path=quote(os.path.relpath(path, OUT.parent))).geturl()


def neighbor(ch, label):
    return f'<a href="#{ch.anchor}"><small>{label}</small>{ch.number}　{esc(ch.title)}</a>'


def build():
    math = Math()
    chapters = {p: chapter(p, math) for p in sorted(DOCS.glob("[0-9][0-9]*.md"))}
    ordered = list(chapters.values())
    if not ordered or len({ch.number for ch in ordered}) != len(ordered):
        raise ValueError("docs 下至少需要一章，且各章开头两位编号必须唯一")
    toc, content = [], []
    for i, ch in enumerate(ordered):
        update_links(ch, chapters)
        toc.append(f'<li><a class="chapter" href="#{ch.anchor}"><b>{ch.number}</b>{esc(ch.title)}</a><ol>')
        toc.extend(f'<li><a href="#{k}">{esc(title)}</a></li>' for k, title in ch.sections)
        toc.append("</ol></li>")
        prev = neighbor(ordered[i - 1], "← 上一章") if i else '<a href="#top">↑ 手册首页</a>'
        nxt = neighbor(ordered[i + 1], "下一章 →") if i + 1 < len(ordered) else '<a href="#top">↑ 返回目录</a>'
        content.append(
            f'<article id="{ch.anchor}"><div class="number">第 {ch.number} 章</div>{ch.body}'
            f'<nav class="ends">{prev}{nxt}</nav></article>'
        )
    style = katex_styles() + "\n" + CODE_STYLE.get_style_defs(".highlight") + "\n" + STYLE
    license_text = (KATEX / "LICENSE").read_text(encoding="utf8")
    book = f"""<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>视觉引导的空间双臂抓取 · 学习手册</title>
<!-- KaTeX
{license_text}
-->
<style>{style}</style></head>
<body id="top">
<header><a href="#top">空间机器人 <span>／ 学习手册</span></a>
<span class="desktop">自由漂浮双臂　·　视觉引导抓取</span>
<button id="menu" type="button" aria-expanded="false" aria-controls="toc">目录</button>
<div id="progress"></div></header>
<div class="layout">
<nav id="toc" aria-label="章节目录"><div class="caption">目录　/　{len(ordered)} 章</div>
<ol>{''.join(toc)}</ol></nav>
<main>
<section class="cover">
<div class="eyebrow">SPACE ROBOTICS　/　第一版与第二版</div>
<h1>视觉引导的空间双臂抓取</h1>
<p>跟随一帧视觉测量，理解双臂如何追踪、接近和抓稳。再从一次提前碰盘出发，学习怎样选择抓取时机和关节姿态。</p>
<small>正文、公式和插图可离线阅读。打开源码和实验文件时，请保留项目目录结构。</small>
</section>
{''.join(content)}
</main></div>
<script>{SCRIPT}</script></body></html>"""
    book = math.restore(book)
    ids = re.findall(r' id="([^"]+)"', book)
    refs = set(re.findall(r' href="#([^"]+)"', book))
    missing = refs.difference(ids)
    if len(ids) != len(set(ids)) or missing:
        raise ValueError(f"有重复或缺失的锚点 {missing}")
    OUT.write_text(book, encoding="utf8")
    print(f"{OUT} 共 {len(ordered)} 章，{len(math.formulas)} 个公式，{len(ids)} 个锚点，"
          f"{OUT.stat().st_size / (1024**2):.2f} MiB")


STYLE = """
:root{--ink:#172a41;--quiet:#536781;--teal:#006c68;--line:#d7e2e7;--muted:#edf5f6;--head:58px}
*{box-sizing:border-box}
html{scroll-padding-top:calc(var(--head) + 1.2rem)}
body{margin:0;background:#fafcfd;color:var(--ink);font:16px/1.95 system-ui,"PingFang SC","Noto Sans CJK SC","Microsoft YaHei",sans-serif}
a{color:var(--teal);text-decoration-thickness:1px;text-underline-offset:.2em}
a:hover{color:#a64908}button{background:none;border:0;color:inherit;font:inherit;cursor:pointer}
header{position:sticky;z-index:5;top:0;display:flex;justify-content:space-between;align-items:center;height:var(--head);
 background:#10273f;color:#f9fcff;padding:0 max(22px,calc((100vw - 1232px)/2));font-size:14px}
header a,header a:hover{font-weight:650;color:white;text-decoration:none;letter-spacing:.09em}
header a span,.desktop{font-weight:400;color:#c4d6e5}#menu{display:none}
#progress{position:absolute;bottom:0;left:0;width:0;height:3px;background:#3bcbbd}
.layout{max-width:1280px;margin:auto;padding:0 24px;display:grid;grid-template-columns:278px minmax(0,1fr);gap:36px}
nav a{text-decoration:none}nav ol{list-style:none;margin:0;padding:0}
#toc{position:sticky;top:var(--head);height:calc(100vh - var(--head));overflow:auto;scrollbar-width:thin;
 padding:24px 12px 64px 0;font-size:14px;line-height:1.55}
#toc .caption{font-size:13px;letter-spacing:.08em;color:#576d84;margin:0 0 16px 8px}
#toc a{display:flex;gap:10px;color:var(--ink);padding:7px 8px;border-radius:6px}
#toc .chapter{font-size:15px;font-weight:670;margin-top:10px}#toc b{color:var(--teal);font-weight:600}
#toc ol ol{border-left:1px solid var(--line);margin-left:16px;padding-left:9px}
#toc ol ol a{padding:5px 10px;color:var(--quiet);font-size:13px}
#toc a:hover,#toc a.active{color:var(--teal);background:#e2f2f0}
main{min-width:0;padding:28px 0 80px;overflow-wrap:anywhere}
article,.cover{background:white;padding:clamp(24px,4vw,54px);border:1px solid var(--line);border-radius:14px;margin-bottom:24px}
.cover{background:linear-gradient(120deg,#12304b,#0a4951);color:white;border:none}
.cover p{max-width:35em;color:#e2eff5;font-size:17px}
.cover small{color:#c5dce6;display:block;line-height:1.7}
.eyebrow,.number{font-size:13px;letter-spacing:.13em;font-weight:700;color:var(--teal)}
.eyebrow{color:#8eeade}
h1,h2,h3,h4{line-height:1.5;text-wrap:pretty}
h1{font-size:clamp(25px,3vw,34px);margin:.4em 0 .85em;letter-spacing:.02em}
.cover h1{font-size:clamp(26px,4vw,40px);margin:.3em 0}
h2{font-size:23px;margin:2em 0 .8em;padding-bottom:.4em;border-bottom:1px solid var(--line)}
h3{font-size:19px;margin:1.6em 0 .7em}
.permalink{opacity:0;margin-left:.5em;color:var(--teal);text-decoration:none;font-size:.8em}
:is(h2,h3,h4):hover .permalink,.permalink:focus{opacity:1}
article :is(ul,ol){padding-left:1.55em}article li+li{margin-top:.45em}
p{margin:.95em 0}hr{border:none;border-top:1px solid var(--line)}
blockquote{background:var(--muted);border-left:4px solid var(--teal);padding:.4em 1.15em;margin:1.2em 0}
pre,code,.bar{font-family:ui-monospace,"SFMono-Regular",Consolas,"Liberation Mono",monospace}
:not(pre)>code{background:var(--muted);padding:.16em .32em;border-radius:4px;color:#124962;font-size:.9em}
div.highlight{position:relative;background:#20272f;color:#f4f6fa;overflow:hidden;border-radius:9px;margin:1.2em 0}
.highlight .bar{display:flex;justify-content:space-between;align-items:center;background:#303d4b;color:#d4e1ee;
 font-size:13px;padding:.36em 16px}
.copy:hover{color:#92efdf}pre{font-size:14px;line-height:1.65;padding:16px 18px;margin:0;overflow:auto;tab-size:4}
pre code{font:inherit}img{max-width:100%;height:auto;vertical-align:middle;border-radius:5px}
.table-scroll{overflow:auto;margin:1.2em 0}table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.7}
td,th{border:1px solid var(--line);padding:.62em .8em;text-align:left;min-width:4em}
th{background:#e9f1f6}tbody tr:nth-child(even){background:#f7fafb}
.equation{display:block;overflow:auto;background:#f7fafc;padding:12px 16px;margin:18px 0;border-radius:8px}
.katex-display{margin:.4em auto;width:max-content;min-width:100%}.katex{font-size:1.1em;overflow-wrap:normal}
.ends{display:flex;gap:18px;justify-content:space-between;border-top:1px solid var(--line);margin-top:40px;padding-top:22px}
.ends a:last-child{text-align:right}.ends small{display:block;color:var(--quiet)}
@media(max-width:960px){
 .layout{display:block;padding:0 14px}main{padding-top:16px}
 .desktop{display:none}#menu{display:block}#toc{display:none}
 #toc.open{display:block;position:fixed;width:min(92vw,390px);left:0;padding:18px;z-index:3;
 background:#fafcfd;box-shadow:8px 12px 22px #122d4826}
}
@media(max-width:560px){
 .layout{padding:0}body{font-size:15px}article,.cover{padding:22px 16px;border:none;border-radius:0}
 pre{font-size:13px}h2{font-size:21px}.ends{font-size:14px}
}
@media print{
 header,.ends,#toc,.permalink,.copy{display:none}
 html,body,.layout,main{background:white;display:block;padding:0;margin:0;font-size:10.5pt}
 article,.cover{border:0;padding:0;margin:0;break-after:page}
 .cover,.cover p,.cover small,.eyebrow{background:white;color:#13273c}
 pre,.highlight,.highlight span,.highlight .bar{white-space:pre-wrap;background:white!important;
 color:black!important;overflow:visible;font-size:9pt;overflow-wrap:anywhere}
 h2,h3{break-after:avoid}img,tr,.equation{break-inside:avoid}.table-scroll,.equation{overflow:visible}
}
"""

SCRIPT = """
const toc = document.querySelector('#toc'), menu = document.querySelector('#menu');
function toggle(open) {
  toc.classList.toggle('open', open);
  menu.setAttribute('aria-expanded', String(open));
}
menu.onclick = () => toggle(!toc.classList.contains('open'));
document.addEventListener('keydown', e => { if (e.key === 'Escape') toggle(false); });
document.addEventListener('click', e => {
  if (e.target.closest('a') || (!toc.contains(e.target) && !menu.contains(e.target))) toggle(false);
});
const links = [...toc.querySelectorAll('a')];
const sections = links.map(a => document.getElementById(a.hash.slice(1)));
const progress = document.getElementById('progress');
let last = -1;
function update() {
  const max = Math.max(1, document.documentElement.scrollHeight - innerHeight);
  progress.style.width = (100 * scrollY / max) + '%';
  let idx = -1;
  for (const section of sections) {
    if (section.getBoundingClientRect().top > 105) break;
    idx++;
  }
  if (last === idx) return;
  if (last >= 0) links[last].classList.remove('active');
  if (idx >= 0) {
    const link = links[idx];
    link.classList.add('active');
    const y = link.getBoundingClientRect().top;
    if (y < 80 || y > innerHeight - 70) toc.scrollTop += y - innerHeight / 3;
  }
  last = idx;
}
addEventListener('scroll', update, {passive:true});
addEventListener('load', update);
addEventListener('resize', update);
document.querySelectorAll('.copy').forEach(btn => btn.addEventListener('click', async () => {
  const code = btn.closest('.highlight').querySelector('code').textContent;
  try {
    if (navigator.clipboard) await navigator.clipboard.writeText(code);
    else {
      const box = document.createElement('textarea');
      box.value = code;
      box.style.cssText = 'position:fixed;left:-9999px';
      document.body.append(box);
      box.select();
      const ok = document.execCommand('copy');
      box.remove();
      if (!ok) throw Error();
    }
    btn.textContent = '已复制';
  } catch { btn.textContent = '请手动复制'; }
  setTimeout(() => {btn.textContent = '复制代码';}, 1600);
}));
"""


if __name__ == "__main__":
    build()
