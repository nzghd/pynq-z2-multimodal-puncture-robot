"""同一台静态试验台的受控合成数据。渲染真值留给评分端，不传入视觉估计。"""
import cv2
import numpy as np
from . import board

SIZE=(1280,720)
KU=np.array([[930.,0,636.],[0,927.,357.],[0,0,1.]])
KF=np.array([[965.,0,643.],[0,960.,358.],[0,0,1.]])
ORIGIN=np.array([0.,36.,-17.])
DIRECTION=np.array([0.,-1.,1.])/np.sqrt(2.)
SCENES={
 "multi":"横移复测", "single":"单视图", "flat":"同平面验证", "layer":"已知靶层",
 "uncal":"没有标定", "dark":"USB 过暗", "hidden":"针尖遮挡", "lost":"标记缺失",
 "short":"横移不足", "late":"两路错时", "moved":"假体移动", "expired":"帧已过期"
}

def camera(center,look,K):
    C=np.asarray(center,float)
    unit=lambda v:v/np.linalg.norm(v)
    forward=unit(np.asarray(look,float)-C)
    right=unit(np.cross([0.,0.,1.],forward))
    down=np.cross(forward,right)
    R=np.array([right,down,forward])
    return board.Pose(K,R,C,np.eye(3),0.,0.,0)

def flat_board(cam,seed,noise=2.,tags=True):
    w,h=SIZE
    r=np.random.default_rng(int(seed))
    y,x=np.ogrid[:h,:w]
    image=(193-16*((x-w/2)/w)**2-23*((y-h/2)/h)**2+3*np.sin(x/33)+2*np.sin(y/17+x/130))
    image+=r.normal(0,noise,(h,w))
    im=np.clip(image,0,255).astype(np.uint8)
    if tags:
        for i in range(len(board.CENTERS)):
            corners=cam.project(board.xyz(board.tag_world(i)))
            x0,y0=np.maximum(0,np.floor(corners.min(axis=0)).astype(int)-3)
            x1,y1=np.minimum([w,h],np.ceil(corners.max(axis=0)).astype(int)+4)
            if x1-x0<2 or y1-y0<2:continue
            local=corners-[x0,y0]
            M=cv2.getPerspectiveTransform(((board.UNIT+.5)*196-.5).astype('f'),local.astype('f'))
            tile=np.repeat(np.repeat(board.FULL[i]*217+16,28,axis=0),28,axis=1)
            patch=cv2.warpPerspective(tile,M,(x1-x0,y1-y0),borderValue=255)
            cur=im[y0:y1,x0:x1]
            cur[patch!=255]=patch[patch!=255]
    return im

def branches(ox=4.,oz=-5.,depth=4.,warp=0.,style=0):
    paths=[]
    for j,(slope,extent) in enumerate([(-.61,-14.),(.64,-14.),(.035,24.)]):
        z=np.linspace(0,extent,100)
        x=ox+slope*np.abs(z)+.9*(1-np.cos(z*.22+style))*(z/20.)**2
        y= -depth+warp*np.sin(z/13)
        paths.append(np.column_stack((x,y,oz+z)))
    return paths

def tube_image(cam,paths,seed,noise=2.,tags=True,dark=False):
    im=flat_board(cam,seed,noise,tags)
    if dark:
        im[:]=np.random.default_rng(seed).integers(0,5,im.shape,dtype=np.uint8)
    else:
        absorption=np.zeros_like(im)
        for i,path in enumerate(paths):
            uv=cam.project(path)
            cv2.polylines(absorption,[np.rint(uv*16).astype(np.int32)],False,110,10 if i<2 else 12,cv2.LINE_AA,4)
        im=cv2.subtract(im,cv2.GaussianBlur(absorption,(19,19),3.3))
    return cv2.cvtColor(cv2.GaussianBlur(im,(5,5),.95),cv2.COLOR_GRAY2BGR)

def tip_image(cam,base,tip,seed,noise=2.,hide=False,tags=True):
    img=flat_board(cam,seed,noise,tags)
    a,b=cam.project([base,tip])
    u=b-a
    norm=np.array([-u[1],u[0]])/np.linalg.norm(u)
    width=5.3
    w=norm*width
    pts=[a-w,a+w,b-.16*u+w]
    pts.extend([b-.16*u-w] if hide else [b,b-.16*u-w])
    cv2.fillConvexPoly(img,np.rint(np.asarray(pts)*16).astype('i'),36,cv2.LINE_AA,4)
    cv2.line(img,tuple(np.int32(a+.03*u+norm*2.2)),tuple(np.int32(a+.81*u+norm*2.2)),65,1,cv2.LINE_AA)
    return cv2.cvtColor(cv2.GaussianBlur(img,(5,5),.85),cv2.COLOR_GRAY2BGR)

def cameras(x=-5.,yaw=0.):
    return camera([x,118.,1.],[x+yaw,0.,0.],KU),camera([72.,123.,39.],[0.,4.,0.],KF)

def rig(x=-5.,height=12.):
    base=ORIGIN+[x+2,0.,0.]
    return base,base+(36.-height)*np.sqrt(2.)*DIRECTION

def settings(cam,base):
    # 合成输入只模拟操作者圈选一片区域和点击针杆近端，不包含任何远端信息。
    p=cam.project([base])[0]+[1.,6.]
    x,y=p/np.subtract(SIZE,1)
    return dict(roi=[max(.03,x-.16),max(.045,y-.09),min(.97,x+.16),min(.96,y+.58)],
                base=[float(x),float(y)],polarity='dark',max_width=21,anchor_tolerance=25)

def sample(name="multi",seed=391,x=-5.,baseline=13.,height=12.,depth=4.,warp=.8,noise=2.,ox=4.,oz=-5.,style=0.,yaw=0.):
    if name not in SCENES:raise ValueError(name)
    if name=="flat": depth=warp=height=0.
    if name=="layer": warp=0.
    if name=="short": baseline=.28
    u,c=cameras(x,yaw)
    ref,_=cameras(x+baseline,yaw)
    base,tip=rig(x,height)
    paths=branches(ox,oz,depth,warp,style)
    guide=(np.array([base,base+56*DIRECTION])-u.C)@u.R.T
    def spec(K):
        return dict(K=K.tolist(),distortion=[0.]*5,size=list(SIZE))
    cfg=dict(version=2,kind="synthetic",evidence="VIRTUAL",spans_mm=[96.,54.],
             usb=spec(KU),csi=spec(KF),guide_usb_mm=guide.tolist())
    mode={"flat":"plane","layer":"layer","single":"single","uncal":"single","dark":"single",
          "lost":"layer","late":"layer","expired":"single","hidden":"layer"}.get(name,"multi")
    opts=dict(mode=mode,static_confirmed=mode in ("multi","plane","layer"),
              depth_mm=float(depth) if mode=="layer" else None)
    if name=="uncal":cfg=None
    now=100.
    frame=dict(usb=tube_image(u,paths,seed,noise,tags=name!="lost",dark=name=="dark"),
               csi=tip_image(c,base,tip,seed+1,noise,hide=name=="hidden"),seq=(4,5),
               clock=(now-(2 if name=="expired" else .018),now-(.18 if name=="late" else .015)))
    earlier=None
    if mode=="multi":
        rp=branches(ox,oz+(1.7 if name=="moved" else 0.),depth,warp,style)
        earlier=dict(usb=tube_image(ref,rp,seed+11,noise),csi=tip_image(c,*rig(x+baseline,height),seed+12,noise),
                     seq=(1,1),clock=(now-1.52,now-1.51))
    return dict(profile=cfg,options=opts,frame=frame,earlier=earlier,needle=settings(c,base),now=now),dict(
        tip=tip,paths=paths,camera=c,usb=u,ref=ref)

def score(result,truth):
    from .geometry import nearest
    T=truth['tip']
    d=nearest(truth['paths'],T)[0]
    out={'true_mm':float(d)}
    if result.get('distance') is not None:
        out['error_mm']=abs(result['distance']-d)
    return out

