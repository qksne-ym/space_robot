"""Render a logged MuJoCo trajectory with independent cameras and measured loads.

This offline playback never supplies observations to a controller. Geometry is
recomputed from each recorded state; contact loads come from the recorded solve.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vision_grasp.sim.camera import DEFAULT_SCENE, _context

W, H = 1600, 900
TEXT = '#f4f7fa'
MUTED = '#adc0cf'
ACCENT = ('#45e3c8','#ffb35a')
PANEL = '#101e2a'
BG = '#08111b'
FONT = Path(__file__).parent/'fonts/usr/share/fonts/truetype/wqy/wqy-microhei.ttc'
STAGES = {
    'PLAN': '预测抓取窗口', 'SEARCH': '等待视觉确认', 'TURN': '双臂转腕', 'MATCH': '跟随抓取点',
    'SYNC': '速度同步', 'APPROACH': '低速接近', 'CLOSE': '三指闭合',
    'HOLD': '稳定夹持', 'LOST': '等待视觉恢复', 'RELEASE': '卸载',
    'RETREAT': '回撤', 'ABORT': '终止', 'DONE': '阶段结束',
}
MODES = {'mock':'模拟视觉', 'image':'RGB-D 图像识别', 'replay':'观测回放', 'zmq':'外部视觉流'}
SIDES = ('left', 'right')


@lru_cache(maxsize=32)
def font(size):
    return ImageFont.truetype(str(FONT), size)


def text(g, x, y, value, size=22, color=TEXT, anchor='lm'):
    g.text((x,y), value, font=font(size), fill=color, anchor=anchor)


class Views:
    """One GL context with a wide view and two tracking close-up views."""
    def __init__(self):
        m = self.m = mj.MjModel.from_xml_path(str(DEFAULT_SCENE))
        m.vis.global_.offwidth, m.vis.global_.offheight = 960, 580
        m.vis.quality.offsamples = 4
        m.vis.map.znear = .001
        m.vis.headlight.ambient[:] = .21
        m.vis.headlight.diffuse[:] = .38
        self.d = mj.MjData(m)
        self.gl = _context()
        self.gl.make_current()
        self.ctx = mj.MjrContext(m, mj.mjtFontScale.mjFONTSCALE_100.value)
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, self.ctx)
        self.scene = mj.MjvScene(m,maxgeom=2000)
        self.option = mj.MjvOption()
        self.option.sitegroup[:] = 0
        self.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
        self.camera = mj.MjvCamera()
        self.camera.type = mj.mjtCamera.mjCAMERA_FREE

    def view(self, w, h, center, distance, azimuth, elevation):
        c = self.camera
        c.lookat[:] = center
        c.distance, c.azimuth, c.elevation = distance, azimuth, elevation
        rect = mj.MjrRect(0, 0, w, h)
        rgb = np.empty((h,w,3),np.uint8)
        mj.mjv_updateScene(self.m,self.d,self.option,None,c,mj.mjtCatBit.mjCAT_ALL.value,self.scene)
        mj.mjr_render(rect,self.scene,self.ctx)
        mj.mjr_readPixels(rgb,None,rect,self.ctx)
        return Image.fromarray(np.ascontiguousarray(rgb[::-1]))

    def update(self, q):
        self.d.qpos[:] = q
        mj.mj_forward(self.m,self.d)
        self.disks = np.array([self.d.geom('target_'+s+'_capture_disk').xpos for s in SIDES])
        self.tips = np.array([self.d.site(s+'_grasp_center').xpos for s in SIDES])
        return np.linalg.norm(self.tips-self.disks,axis=1)*1000

    def views(self):
        main = self.view(960,580,(1.31,-.15,-.09),5.91,77.,-45.)
        clips = []
        for i,(disk,tip) in enumerate(zip(self.disks,self.tips)):
            # Include both wrist and disk throughout the swing; narrow smoothly.
            gap = np.linalg.norm(tip-disk)
            center = .5*(disk+tip) - np.array([.065,0.,0.])
            distance = .43 + gap*1.36
            azimuth = -67. if i==0 else 67.
            clips.append(self.view(552,282,center,distance,azimuth,-24.))
        return (main, *clips)

    def close(self):
        self.gl.make_current()
        self.ctx.free()
        self.gl.free()


def _frame(views, k, time, labels, loads, distance, cfg):
    image = Image.new('RGB',(W,H),BG)
    g = ImageDraw.Draw(image)
    t, end = time[k], time[-1]
    main, left, right = views.views()
    image.paste(main,(32,88))
    image.paste(left,(1016,88))
    image.paste(right,(1016,386))
    text(g,32,42,'自由漂浮双臂抓取',36)
    text(g,348,43,MODES.get(cfg.get('mode'),'轨迹回放')+'   /   MuJoCo',21,MUTED)
    stage = labels[k]
    text(g,1004,42,STAGES.get(stage,stage),28,ACCENT[0])
    text(g,1568,42,f'{t:05.2f}   /   {end:.2f} s',26,TEXT,'rm')
    g.rounded_rectangle((32,76,1568,79),2,fill='#2c4659')
    g.rounded_rectangle((32,76,32+1536*t/max(end,1e-6),79),2,fill=ACCENT[0])
    for y, name, color in ((88,'左臂',ACCENT[0]),(386,'右臂',ACCENT[1])):
        g.rounded_rectangle((1028,y+12,1112,y+48),7,fill=PANEL)
        text(g,1070,y+29,name,21,color,'mm')
    g.rounded_rectangle((32,688,992,874),16,fill=PANEL)
    g.rounded_rectangle((1016,688,1568,874),16,fill=PANEL)

    text(g,52,716,'夹爪参考点到盘中心的距离',23)
    for j, lab in enumerate(('左','右')):
        text(g,603+190*j,717,f'{lab}  {distance[k,j]:.1f} mm',22,ACCENT[j])
    # Use measured points up to the playback cursor. Vertical axis starts at 0.
    xmax = max(end,1e-6)
    ymax = max(100., np.ceil(distance.max()/100)*100)
    x, y0, width, height = 130, 837, 834, 90
    for a in (0, .5, 1):
        y = y0-a*height
        text(g,x-12,y,f'{a*ymax:.0f}',17,MUTED,'rm')
        g.line((x,y,x+width,y),fill='#294051',width=1)
    for a in np.arange(0,end+.01,5.):
        text(g,x+width*a/xmax,y0+20,f'{a:.0f} s',16,MUTED,'mm')
    xx = x+time[:k+1]*width/xmax
    for j in (1,0):
        yy = y0-distance[:k+1,j]*height/ymax
        if k>0:
            g.line(list(zip(xx,yy)),fill=ACCENT[j],width=3)
        g.ellipse((xx[-1]-4,yy[-1]-4,xx[-1]+4,yy[-1]+4),fill=ACCENT[j])

    text(g,1038,716,'指垫法向载荷',23)
    text(g,1544,716,'量条满刻度  5 N',19,MUTED,'rm')
    for j, label in enumerate(('左','右')):
        y = 782+j*56
        text(g,1042,y,label,21,ACCENT[j])
        for i in range(3):
            xx = 1090+i*155
            val = loads[k,j*3+i]
            if not j:
                text(g,xx+62,749,f'第 {i+1} 指',17,MUTED,'mm')
            text(g,xx+62,y-6,f'{val:.2f}',21,TEXT,'mm')
            g.rounded_rectangle((xx,y+13,xx+124,y+19),3,'#304759')
            if val>0:
                g.rounded_rectangle((xx,y+13,xx+124*min(val/5,1),y+19),3,ACCENT[j])
    return image


def render(directory, fps=24, output=None, preview=None):
    directory = Path(directory)
    target = Path(output) if output else directory/'capture.mp4'
    with np.load(directory/'trajectory.npz',allow_pickle=False) as a:
        times, q, load, stage = (a[k] for k in ('t','qpos','load','stage'))
    if (len(times)<2 or q.shape!=(len(times),40) or load.shape!=(len(times),6)
            or len(stage)!=len(times) or (np.diff(times)<=0).any() or fps<=0):
        raise ValueError('Invalid trajectory layout, timestamps or fps')
    summary = directory/'summary.json'
    cfg = json.loads(summary.read_text())['config'] if summary.exists() else {}
    # Select the nearest recorded step, including the final state.
    ts = np.arange(0,times[-1],1./fps)
    idx = np.searchsorted((times[:-1]+times[1:])*.5,np.r_[ts,times[-1]])
    views = Views()
    try:
        distance = np.array([views.update(q[i]) for i in idx])
        def frame(k):
            views.update(q[idx[k]])
            return _frame(views,k,times[idx],stage[idx],load[idx],distance,cfg)
        if preview is not None:
            dest = target.with_suffix('.png')
            frame(int(np.argmin(np.abs(times[idx]-preview)))).save(dest)
            return dest
        import imageio_ffmpeg as ff
        writer = ff.write_frames(str(target),(W,H),fps=fps,codec='libx264',pix_fmt_in='rgb24',
                                 pix_fmt_out='yuv420p',quality=None,macro_block_size=1,
                                 output_params=['-crf','18','-preset','veryfast','-threads','3',
                                                '-movflags','+faststart'])
        try:
            writer.send(None)
            for k in range(len(idx)):
                writer.send(frame(k).tobytes())
        finally:
            writer.close()
        if not target.is_file() or target.stat().st_size < 1024:
            raise RuntimeError('Video encoding failed')
        return target
    finally:
        views.close()


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir',required=True)
    p.add_argument('--fps',type=int,default=24)
    p.add_argument('--output',help='Override output location')
    p.add_argument('--preview',type=float,help='Render one PNG at simulation time in seconds')
    a=p.parse_args()
    print(render(a.dir,a.fps,a.output,a.preview))
