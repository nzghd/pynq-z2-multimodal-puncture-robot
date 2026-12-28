"""本地生成离线演示。只有显式 --live 才访问 Jetson 相机。"""
import argparse,json,time,os,base64,sys
from pathlib import Path
import cv2
from collections import deque
from optics.display import Panel
from optics import demo,geometry,capture
ROOT=Path(__file__).resolve().parent

def pack(r,imgs):
    return dict(result=r,images=[base64.b64encode(cv2.imencode('.jpg',x,[cv2.IMWRITE_JPEG_QUALITY,88])[1]).decode() for x in imgs])

def write_page(rows,target):
    html=(ROOT/'ui'/'view.html').read_text(encoding='utf8')
    target.write_text(html.replace('/*DATA*/null',json.dumps(rows,ensure_ascii=False,allow_nan=False).replace('</','<\\/')),encoding='utf8')

def offline():
    output={};log={}
    for k,v in demo.SCENES.items():
        data,truth=demo.sample(k)
        r,im=geometry.process(**data,synthetic=True)
        r.update(demo.score(r,truth))
        output[v]=pack(r,im+[data['frame']['usb'],data['frame']['csi']])
        log[k]={x:y for x,y in r.items() if x not in ('uv','tracks')}
        print(v,r['code'],r['distance'])
    write_page(output,ROOT/'01_双相机本地预览.html')
    (ROOT/'本地验证.json').write_text(json.dumps(log,ensure_ascii=False,indent=2),encoding='utf8')
    for k,r in log.items():
        if k in ('multi','flat','layer'):
            assert r['error_mm']<.5,k
        else:assert r['distance'] is None,k

def open_window(name,windowed):
    cv2.namedWindow(name,cv2.WINDOW_NORMAL)
    cv2.resizeWindow(name,1024,600)
    if not windowed:cv2.setWindowProperty(name,cv2.WND_PROP_FULLSCREEN,cv2.WINDOW_FULLSCREEN)

def window_open(name):
    """GTK2 对不支持的 VISIBLE 属性始终返回 -1。此时再查窗口自身的属性。"""
    try:
        visible=cv2.getWindowProperty(name,cv2.WND_PROP_VISIBLE)
        if visible>=0:
            return visible>=1
        autosize=cv2.getWindowProperty(name,cv2.WND_PROP_AUTOSIZE)
        return autosize>=0 and cv2.getWindowProperty(name,cv2.WND_PROP_FULLSCREEN)>=0
    except cv2.error:
        return False

def replay(args):
    """本机全界面回放，不打开相机。"""
    win='Jetson Vision - Offline'
    panel=Panel()
    names=list(demo.SCENES)
    actions=deque()
    def mouse(event,x,y,flags,param):
        if event!=cv2.EVENT_LBUTTONDOWN:return
        if 54<=y<106:actions.append(49+min(3,x//256))
        elif y<54 and x>650:actions.append(113 if x>=920 else (110 if x>=790 else 112))
    i,tab,angle=0,1,.45
    old=None
    try:
        open_window(win,args.windowed)
        cv2.setMouseCallback(win,mouse)
        while True:
            if old!=i:
                data,_=demo.sample(names[i])
                r,im=geometry.process(**data,synthetic=True)
                old=i
            cv2.imshow(win,panel.page(r,im,tab,angle,False))
            key=cv2.waitKey(45)&255
            if actions:key=actions.popleft()
            if key in (27,113) or not window_open(win):break
            if 49<=key<=52:
                tab=key-48
                if tab==3:i=names.index('flat')
                elif tab==4 and names[i]=='flat':i=names.index('multi')
            if key in (110,112):
                i=(i+(1 if key==110 else -1))%len(names)
                if names[i]=='flat':tab=3
                elif tab==3:tab=4
            if key in (91,93):angle+=.16*(key-92)
    finally:
        cv2.destroyAllWindows()

def live(args):
    if not sys.platform.startswith('linux') or not os.getenv('DISPLAY'):raise RuntimeError('仅在 Jetson 图形桌面使用实拍模式')
    if not args.usb or not any(x['usb_id']=='0c45:1915' and x['device']==str(Path(args.usb).resolve()) for x in capture.usb_inventory()):
        raise RuntimeError('请指定核对过的 LRCP G720P 视频设备')
    if not any('GStreamer:' in s and 'YES' in s for s in cv2.getBuildInformation().splitlines()):
        raise RuntimeError('当前 OpenCV 未启用 GStreamer，请使用板上已验证的 Python 环境')
    cfg=json.loads(Path(args.profile).read_text(encoding='utf-8-sig')) if args.profile else None
    if args.profile:geometry.check_profile(cfg)
    if args.mode!='single' and (not args.static or not cfg):
        raise ValueError('使用毫米测量需要独立标定并确认静态假体。默认模式只预览像素。')
    if args.mode=='layer' and (args.depth is None or not 0<=args.depth<=15):
        raise ValueError('已知层测试缺少独立深度输入')
    if not 0<=args.seconds<=86400:raise ValueError('采集时长错误')
    opts=dict(mode=args.mode,static_confirmed=args.static,depth_mm=args.depth)
    cams=[capture.CameraStream('usb',dict(device=args.usb,width=1280,height=720,fps=25)),
          capture.CameraStream('csi',dict(sensor_id=0,width=1280,height=720,fps=30,flip=0))]
    win='Jetson Vision - USB + CSI'
    points=[];needle={};earlier=None;tab=1;frozen=None;start=time.monotonic()
    panel=Panel();actions=deque();angle=.45;prev_reason=None;image_size=None
    def click(event,x,y,flags,param):
        if event!=cv2.EVENT_LBUTTONDOWN:return
        if frozen is not None:
            if len(points)<3 and 16<=x<1008 and 42<=y<600:points.append(((x-16)/991,(y-42)/557))
            elif y<42:actions.append(99)
        elif 54<=y<106:actions.append(49+min(3,x//256))
        elif y<54 and x>=660:actions.append(113 if x>=920 else (98 if x>=790 else 114))
    try:
        open_window(win,args.windowed)
        cv2.setMouseCallback(win,click)
        for cam in cams:cam.thread.start()
        while not args.seconds or time.monotonic()-start<args.seconds:
            snapshots=[s.snapshot() for s in cams]
            for _,stat in snapshots:
                if stat['error']:raise RuntimeError(stat['error'])
            if any(a is None for a,b in snapshots):
                if time.monotonic()-start>12:raise RuntimeError('两路未就绪')
                if cv2.waitKey(20)&255 in (27,113) or not window_open(win):break
                continue
            a,b=[x[0] for x in snapshots]
            f=dict(usb=a[2],csi=b[2],seq=(a[0],b[0]),clock=(a[1],b[1]))
            now=time.monotonic()
            if geometry.timed_out(f['clock'],now):raise RuntimeError('采集超时，停止显示')
            shape=(a[2].shape,b[2].shape)
            if image_size!=shape:
                image_size=shape;needle={};earlier=None;frozen=None;points.clear()
            if earlier and f['clock'][0]-earlier['clock'][0]>=30:earlier=None
            if frozen is not None:
                canvas=panel.roi(frozen,points)
                if len(points)==3:
                    p,q,r=points
                    needle=dict(roi=[min(p[0],q[0]),min(p[1],q[1]),max(p[0],q[0]),max(p[1],q[1])],base=r,max_width=21,polarity=args.polarity)
                    frozen=None
            else:
                r,imgs=geometry.process(cfg,opts,f,earlier,needle,now)
                if geometry.timed_out(f['clock'],time.monotonic()):r,imgs=geometry.expire(args.mode,f)
                canvas=panel.page(r,imgs,tab,angle,True,earlier is not None)
                if r['code']!=prev_reason:print(r['code']);prev_reason=r['code']
            cv2.imshow(win,canvas)
            key=cv2.waitKey(10)&255
            if actions:key=actions.popleft()
            if key in (27,113) or not window_open(win):break
            if 49<=key<=52:tab=key-48
            if key==114:points.clear();frozen=geometry.rectify(b[2],cfg,'csi');needle={}
            if key==99:frozen=None;points.clear()
            if key in (91,93):angle+=.16*(key-92)
            if key==98 and frozen is None and args.mode=='multi':
                if abs(a[1]-b[1])<=.055 and not geometry.timed_out(f['clock'],time.monotonic()):
                    earlier=f
                else:print('参考帧时间差过大，未采纳');earlier=None
    finally:
        for cam in cams:cam.stop_event.set()
        for cam in cams:
            if cam.thread.ident is not None:cam.thread.join(3)
        cv2.destroyAllWindows()
        if any(c.thread.is_alive() for c in cams):print('采集线程尚未退出，需要复核设备占用')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    cmd=parser.add_mutually_exclusive_group()
    cmd.add_argument('--live',action='store_true')
    cmd.add_argument('--inventory',action='store_true')
    cmd.add_argument('--demo-window',action='store_true')
    parser.add_argument('--windowed',action='store_true')
    parser.add_argument('--usb');parser.add_argument('--profile')
    parser.add_argument('--mode',choices=['single','multi','plane','layer'],default='single')
    parser.add_argument('--static',action='store_true');parser.add_argument('--depth',type=float)
    parser.add_argument('--seconds',type=float,default=60)
    parser.add_argument('--polarity',choices=['bright','dark'],default='dark')
    args=parser.parse_args()
    if args.inventory:print(capture.usb_inventory())
    elif args.live:live(args)
    elif args.demo_window:replay(args)
    else:offline()
