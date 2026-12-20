import threading, copy
import math, time, sys, ctypes as C
from collections import deque
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont
import glfw as g
from plant import Arm, lib, D, ROOT

MINT='#52e5cd'
GOLD='#ffb75a'
WHITE='#edf5ff'
FADE='#94abc4'
LINE='#27394e'
BG='#0e1827'

@lru_cache(maxsize=100)
def font(size,face):
    return ImageFont.truetype('C:/Windows/Fonts/'+face,size)

def sidebar(a,history,width,height,paused,active):
    img=Image.new('RGB',(width,height),BG)
    d=ImageDraw.Draw(img)
    k=min(width/420,height/920)
    def text(x,y,s,size=18,col=WHITE,face='msyh.ttc',anchor='lm'):
        d.text((round(x*k),round(y*k)),s,col,font(max(10,round(size*k)),face),anchor)
    def line(x,y,xx,yy,c=LINE,n=1):
        d.line((x*k,y*k,xx*k,yy*k),c,max(1,round(n*k)))
    def dot(x,y,r,c):
        d.ellipse(((x-r)*k,(y-r)*k,(x+r)*k,(y+r)*k),fill=c)
    def meter(y,label,v,limit,color):
        text(31,y,label,17,FADE)
        text(389,y,f'{v:+.3f} m' if limit==2 else f'{v:+.2f} N',19,color,'consola.ttf','rm')
        line(32,y+25,388,y+25,LINE,5)
        line(210,y+25,210+177*v/limit,y+25,color,5)
        line(210,y+18,210,y+32,WHITE)
    err=abs(math.degrees(a.x))
    stable=err<=2 and abs(a.w)<=.15 and abs(a.z)<=.05 and abs(a.v)<=.12
    status='已暂停' if paused else '外力干扰' if active else '直立保持' if stable else '自主起摆' if err>50 else '回稳中'
    tone=GOLD if active or paused else MINT
    line(0,0,0,height/k,LINE,2)
    dot(38,40,6,MINT)
    text(55,40,'LiquidMCU   /   0.7.0',18,MINT,'consolab.ttf')
    text(389,40,'AC  /  RAM',16,FADE,'msyh.ttc','rm')
    text(30,93,'单臂起摆',34,WHITE,'msyhbd.ttc')
    text(389,96,status,20,tone,'msyhbd.ttc','rm')
    text(32,138,f'ESP32-P4   ·   {a.board.port}   /   MuJoCo 4.0.1',17,FADE,'consola.ttf')
    line(31,166,389,166)
    text(32,198,'直立偏差',17,FADE)
    text(230,198,'角速度',17,FADE)
    text(30,242,f'{err:.2f}°',37,WHITE,'consolab.ttf')
    text(229,244,f'{a.w:+.2f}',29,WHITE,'consolab.ttf')
    text(389,246,'rad/s',15,FADE,'consola.ttf','rm')
    meter(300,'滑块推力',a.u,95,MINT)
    meter(366,'滑块位置',a.z,2,GOLD)
    line(31,426,389,426)
    text(31,458,'直立偏差',17,WHITE)
    text(388,458,'最近 8 秒',15,FADE,'msyh.ttc','rm')
    for y,s in [(496,'180°'),(552,'90°'),(608,'0°')]:
        line(76,y,388,y)
        text(66,y,s,15,FADE,'consola.ttf','rm')
    points=[((388-(len(history)-i-1)*312/800)*k,(608-112*v/180)*k) for i,v in enumerate(history)]
    if len(points)>1:d.line(points,MINT,max(1,round(2*k)))
    dot(388,608-112*err/180,3,MINT)
    text(31,649,f'{a.time:6.2f} s',17,WHITE,'consola.ttf')
    text(389,649,f'{a.board.count:,} 控制帧    {getattr(a.board,"ms",0):.1f} ms',16,FADE,'msyh.ttc','rm')
    line(31,679,389,679)
    text(31,714,'交互操作   ·   Actor-Critic',19,WHITE,'msyhbd.ttc')
    for i,(key,hint) in enumerate([('左键拖动','牵引摆锤，松开撤力'),('←  /  →','双向施力，Shift 加强'),('按住空格','拉至下垂，松开再起摆'),('右键 / 滚轮','旋转 / 缩放视角'),('H  /  P','还原视角 / 暂停')]):
        text(31,754+i*33,key,16,MINT)
        text(157,754+i*33,hint,16,WHITE)
    return img.transpose(Image.Transpose.FLIP_TOP_BOTTOM).tobytes()

def main(smoke=False, model="policy.ac7"):
    if not g.init():raise RuntimeError('GLFW init failed')
    g.window_hint(g.SAMPLES,4)
    g.window_hint(g.VISIBLE,False)
    mode=g.get_video_mode(g.get_primary_monitor()).size
    w,h=min(1760,int(mode.width*.90)),min(900,int(mode.height*.85))
    win=g.create_window(w,h,'LiquidMCU 0.7.0   |   单臂起摆   /   Actor-Critic   ·   ESP32-P4   ×   MuJoCo 4.0.1',None,None)
    if not win:raise RuntimeError('OpenGL window unavailable')
    g.set_window_pos(win,(mode.width-w)//2,(mode.height-h)//2-20)
    g.set_window_size_limits(win,940,620,g.DONT_CARE,g.DONT_CARE)
    g.set_window_aspect_ratio(win,88,45)
    g.make_context_current(win)
    g.swap_interval(0)
    a=Arm(model=model)
    lib.view()
    C.windll.winmm.timeBeginPeriod(1)
    paused=False
    history=deque([180.],maxlen=801)
    def key(win,key,scan,action,mods):
        nonlocal paused
        if action!=g.PRESS:return
        if key==g.KEY_ESCAPE:g.set_window_should_close(win,True)
        if key==g.KEY_P:paused=not paused
        if key==g.KEY_H:lib.home()
    g.set_key_callback(win,key)
    g.set_scroll_callback(win,lambda win,x,y:lib.turn(0,0,y))
    if not smoke:g.show_window(win)
    command=(0.,None,False)
    stop=threading.Event()
    errors=[]
    def control():
        deadline=time.perf_counter()+(.3 if smoke else .8)
        try:
            while not stop.is_set():
                now=time.perf_counter()
                if paused:
                    time.sleep(.01)
                    deadline=time.perf_counter()
                    continue
                if deadline>now:
                    time.sleep(max(0.,deadline-now-.0005))
                    continue
                force,spring,hold=command
                if smoke:
                    force=0.
                    spring=smoke_tip if 600<=a.board.count<614 else None
                    hold=1100<=a.board.count<1360
                a.tick(force,spring,hold)
                history.append(abs(math.degrees(a.x)))
                deadline=max(deadline+.01,now-.035)
        except Exception as e:
            errors.append(e)
            stop.set()
    worker=threading.Thread(target=control,daemon=True)
    tip=(D*2)()
    prev=None
    lib.snapshot()
    if smoke:
        assert lib.target(.09,.16,tip)
        smoke_tip=tuple(tip)
    worker.start()
    last_render=last_text=-1.
    oldsize=None
    saved=set()
    frames=0
    start=time.perf_counter()
    logged=-1
    try:
        while not stop.is_set() and not g.window_should_close(win):
            g.poll_events()
            now=time.perf_counter()
            width,height=g.get_framebuffer_size(win)
            if width<1 or height<1:
                g.wait_events_timeout(.1)
                command=(0.,None,False)
                continue
            side=min(round(height*420/920),int(width*.4))
            view=width-side
            mx,my=g.get_cursor_pos(win)
            ww,hh=g.get_window_size(win)
            mx*=width/max(ww,1)
            my*=height/max(hh,1)
            if prev and g.get_mouse_button(win,g.MOUSE_BUTTON_RIGHT):
                lib.turn((prev[0]-mx)*.27,(prev[1]-my)*.24,0)
            prev=(mx,my)
            pull=None
            if g.get_mouse_button(win,g.MOUSE_BUTTON_LEFT) and mx<view:
                if lib.target((mx-view*.5)/height,.5-my/height,tip):pull=tuple(tip)
            down=lambda key:g.get_key(win,key)==g.PRESS
            drop=down(g.KEY_SPACE)
            push=(down(g.KEY_RIGHT)-down(g.KEY_LEFT))*(15. if down(g.KEY_LEFT_SHIFT) or down(g.KEY_RIGHT_SHIFT) else 3.)
            if drop:pull=None
            if not g.get_window_attrib(win,g.FOCUSED):
                push,pull,drop=0.,None,False
            command=(push,pull,drop)
            if smoke:
                drop=1100<=a.board.count<1360
                pull=smoke_tip if 600<=a.board.count<614 else None
            now=time.perf_counter()
            snap=next((n for n in [0,198,604,1350,2100] if smoke and n<=a.board.count and n not in saved),None)
            if now-last_render>=.015 or snap!=None:
                last_render=now
                frames+=1
                with a.lock:
                    lib.snapshot()
                    frame=copy.copy(a)
                    frame.board=copy.copy(a.board)
                    frame.board.count=frame.frame_count
                    data=list(history)
                if frame.board.count//500>logged:
                    logged=frame.board.count//500
                    print(f't={frame.time:.2f} n={frame.board.count} err={math.degrees(frame.x):.4f} cart={frame.z:.4f} F={frame.u:.3f}',flush=True)
                lib.draw(view,height,frame.fx,frame.fz)
                if (side,height)!=oldsize or now-last_text>.075 or snap!=None:
                    panel=sidebar(frame,data,side,height,paused,drop or push or pull)
                    oldsize=(side,height)
                    last_text=now
                lib.panel(view,side,height,panel)
                if snap!=None:
                    buf=C.create_string_buffer(width*height*3)
                    lib.capture(width,height,buf)
                    img=Image.frombytes('RGB',(width,height),buf.raw).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                    img.save(ROOT/'results'/f'scene{snap}.png')
                    print('capture',snap,frame.time,frame.x,frame.w,frame.tau,tuple(tip))
                    saved.add(snap)
                    if snap==2100:break
                g.swap_buffers(win)
            wait=last_render+.016-time.perf_counter()
            if wait>0:time.sleep(wait)
        if errors: raise errors[0]
        if smoke:
            assert len(saved)==5 and abs(frame.x)<.035 and abs(frame.z)<.05
        print('frames',frames,'wall',time.perf_counter()-start,'sim',a.time)
    finally:
        stop.set()
        worker.join()
        C.windll.winmm.timeEndPeriod(1)
        a.close()
        g.destroy_window(win)
        g.terminate()
if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--smoke",action="store_true")
    ap.add_argument("--model",default="policy.ac7")
    args=ap.parse_args()
    main(args.smoke,args.model)
