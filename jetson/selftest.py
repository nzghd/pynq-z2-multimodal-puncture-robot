"""仅使用合成观测和模拟采集器。测试不打开真实设备，不需要图形桌面。"""
import argparse, json, sys, time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import cv2
import main
from optics import capture, geometry, demo, board
from optics.display import Panel

def evaluate():
    n=0
    def expect(cond,label):
        nonlocal n
        if not cond: raise AssertionError(label)
        n+=1
    out={}
    panel=Panel()
    for name in demo.SCENES:
        d,t=demo.sample(name)
        r,img=geometry.process(**d,synthetic=True)
        valid=name in ('multi','flat','layer')
        expect((r["distance"] is not None)==valid,name)
        if valid:
            err=demo.score(r,t)['error_mm']
            expect(err<.5 and r['flat']<=r['distance']+1e-8,name+' scoring')
        else:expect('tracks' not in r and 'Q' not in r and 'T' not in r,'no stale geometry')
        if name=='expired':expect(r['tip_state']=='STALE' and r['tip'] is None and not r['uv'] and not r['segments'],'expired')
        if name=='dark':expect(not r['segments'] and r['tip'] is not None,'dark USB')
        if name=='hidden':expect(r['tip'] is None and r['uv'],'hidden tip')
        for tab in range(1,5):
            im=panel.page(r,img,tab)
            expect(im.shape==(600,1024,3),name+' UI')
    # 近端与方码相连时重试，禁止在方码上造出新的尖端。
    for name in ('multi','hidden'):
        for x in (-2.05,-2.50):
            d,t=demo.sample(name,x=x)
            row,im=geometry.process(**d,synthetic=True)
            expect(row['fiducial_retry'],name+' marker retry')
            if name=='multi':
                expect(row['tip'] is not None and row['distance'] is not None and demo.score(row,t)['error_mm']<.75,'marker at shaft')
            else:
                expect(row['tip'] is None and row['distance'] is None,'occluded despite marker')
    d,t=demo.sample()
    blocked=np.zeros(d['frame']['csi'].shape[:2],np.uint8)
    tx,ty=np.rint(t['camera'].project([t['tip']])[0]).astype(int)
    blocked[ty+4:ty+10,tx:tx+4]=1
    expect(geometry.needle_cv.detect_needle(d['frame']['csi'],d['needle'],blocked)['tip'] is None,'ambiguous marker by distal end')
    r,im=geometry.process(**d)
    expect(r['distance'] is None,'synthetic profile not allowed on physical stream')
    for key,val in [('guide_usb_mm',[[0.]*3]*2),('spans_mm',[0.,40.])]:
        x=dict(d);x['profile']=dict(d['profile']);x['profile'][key]=val
        expect(geometry.process(**x,synthetic=True)[0]['distance'] is None,key)
    for cfg in [None,dict(d['profile'],kind='measured',verified=False,evidence=''),dict(d['profile'],kind='measured',verified='false',evidence='x')]:
        expect(geometry.process(**dict(d,profile=cfg))[0]['distance'] is None,'unmeasured')
    for mode in ['layer','multi','plane']:
        p=dict(d,options={'mode':mode,'static_confirmed':False})
        expect(geometry.process(**p,synthetic=True)[0]['distance'] is None,'static')
    prev=d['earlier']
    for clock in [(10.,10.),(100.,100.),(98.,96.)]:
        row=geometry.process(**dict(d,earlier=dict(prev,clock=clock)),synthetic=True)[0]
        expect(row['distance'] is None,'reference age')
    m=d['frame']['usb'];gray=cv2.cvtColor(m,cv2.COLOR_BGR2GRAY)
    for i in range(4):
        tags=board.detect(np.rot90(gray,i).copy())
        expect(set(tags)==set(range(12)), 'rotated board IDs')
    # 只模拟 I/O。真实采集方法接到内存中的替身，检查释放与错误清空。
    class Dummy:
        def __init__(self,a):self.a=a;self.closed=False;self.count=0
        def isOpened(self):return True
        def get(self,k):return 0
        def set(self,k,x):return True
        def release(self):self.closed=True
        def read(self):
            self.count+=1
            return (True,self.a) if self.count==1 else (False,None)
    for key in ('usb','csi'):
        source=Dummy(d['frame'][key])
        with patch.object(cv2,'VideoCapture',return_value=source) as factory:
            worker=capture.CameraStream(key,dict(width=1280,height=720,fps=25,device='dummy',sensor_id=0,flip=0))
            worker.run()
            expect(source.closed and worker.error and worker.latest is None,'release '+key)
            expect(factory.call_args.args[1]==(cv2.CAP_V4L2 if key=='usb' else cv2.CAP_GSTREAMER),'role '+key)
    # 下列返回值来自板端 GTK2 实测。VISIBLE 缺失时也要允许窗口继续运行。
    for values,opened in [([1],True),([0],False),([-1,0,1],True),([-1,0,0],True),([-1,-1],False),([-1,0,-1],False)]:
        with patch.object(cv2,'getWindowProperty',side_effect=values):
            expect(main.window_open("probe")==opened,'window properties '+str(values))
    with patch.object(cv2,'getWindowProperty',side_effect=cv2.error('closed')):
        expect(not main.window_open("closed"),'closed GUI')
    # 不创建真实窗口，只向程序发送本地按键。
    history=[]
    keys=iter([49,50,51,52,110,112,113])
    with patch.object(main,'open_window'),patch.object(cv2,'setMouseCallback'),patch.object(cv2,'getWindowProperty',return_value=1),patch.object(cv2,'destroyAllWindows'),patch.object(cv2,'waitKey',side_effect=lambda t:next(keys)),patch.object(cv2,'imshow',side_effect=lambda w,a:history.append(a.shape)):
        main.replay(argparse.Namespace(windowed=True))
    expect(history==[(600,1024,3)]*7,'desktop interaction')
    history.clear()
    keys=iter([49,50,51,52,113])
    props={cv2.WND_PROP_VISIBLE:-1,cv2.WND_PROP_AUTOSIZE:0,cv2.WND_PROP_FULLSCREEN:1}
    with patch.object(main,'open_window'),patch.object(cv2,'setMouseCallback'),patch.object(cv2,'getWindowProperty',side_effect=lambda name,k:props[k]),patch.object(cv2,'destroyAllWindows'),patch.object(cv2,'waitKey',side_effect=lambda t:next(keys)),patch.object(cv2,'imshow',side_effect=lambda w,a:history.append(a.shape)):
        main.replay(argparse.Namespace(windowed=False))
    expect(history==[(600,1024,3)]*5,'GTK2 visibility fallback 1-4')
    out['checks']=n
    out['physical_cameras']=False
    out['modes']={k:demo.SCENES[k] for k in demo.SCENES}
    return out

def trials(rounds,seed=83111):
    g=np.random.default_rng(seed)
    result={}
    for key in ('multi','flat','layer'):
        errors=[];reasons={};edge=0;recovered=0
        for i in range(rounds):
            d,t=demo.sample(key,seed=int(g.integers(0,999999)),x=g.uniform(-7,-2),baseline=g.uniform(9,15),height=g.uniform(10,15),depth=g.uniform(2,6),warp=g.uniform(-1,1),noise=g.uniform(1,4),ox=g.uniform(2,6),oz=g.uniform(-6,-3),style=g.uniform(-1,1))
            r,_=geometry.process(**d,synthetic=True)
            if r['distance'] is None:
                reasons[r['code']]=reasons.get(r['code'],0)+1
            else:
                errors.append(demo.score(r,t)['error_mm']);edge+=int(r['edge']);recovered+=int(r['fiducial_retry'])
        result[key]={'n':rounds,'valid':len(errors),'edge':edge,'via_fiducial_retry':recovered,'failures':reasons,'p95_abs_mm':float(np.percentile(errors,95)) if errors else None,'max_abs_mm':max(errors,default=None)}
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--rounds',type=int,default=0)
    p.add_argument('--report',type=Path)
    p.add_argument('--seed',type=int,default=83111)
    args=p.parse_args()
    with patch.object(cv2,'VideoCapture',side_effect=AssertionError('No hardware')):
        data=evaluate()
        if args.rounds:data['seed']=args.seed;data['randomized']=trials(args.rounds,args.seed)
    text=json.dumps(data,indent=2,ensure_ascii=False)
    print(text)
    if args.report:args.report.write_text(text,encoding='utf8')
