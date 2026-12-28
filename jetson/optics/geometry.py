"""静态 Y 形假体。独立观测、平面映射、导轨约束和多视图测距。"""
import cv2,numpy as np
from . import fast_v3_core as core,board,needle as needle_cv

def nearest(paths,T):
    pairs=[(p[:-1],np.diff(p,axis=0)) for p in paths if len(p)>1]
    if not pairs: raise ValueError("中心线过短")
    a,u=map(np.vstack,zip(*pairs))
    r=((T-a)*u).sum(1)/np.maximum((u*u).sum(1),1e-12)
    p=a+u*r.clip(0,1)[:,None]
    ds=np.linalg.norm(p-T,axis=1)
    i=int(ds.argmin())
    return float(ds[i]),p[i]

def trace(gray,mask):
    # 从 Fast-v3 分割区域里沿行取暗带中心。只接受两支汇入一条主干的清晰结构。
    dark=cv2.subtract(cv2.GaussianBlur(gray,(0,0),17),gray)
    fg=((dark>28)&(mask>0)).astype('uint8')
    n,l,s,_=cv2.connectedComponentsWithStats(fg,connectivity=8)
    if n<2:return []
    a=1+np.argmax(s[1:,4])
    if s[a,4]<300 or s[a,3]<80:return []
    rows=[]
    for j in range(s[a,1],s[a,1]+s[a,3]):
        xx=np.where(l[j]==a)[0]
        runs=[p for p in np.split(xx,np.where(np.diff(xx)>1)[0]+1) if len(p)>=4]
        if len(runs) in (1,2):
            rows.append([[np.average(p,weights=dark[j,p].astype(float)),j] for p in runs])
    two=[p for p in rows if len(p)==2]
    if len(two)<25:return []
    last=two[-1][0][1]
    stem=[p[0] for p in rows if len(p)==1 and p[0][1]>last+14]
    if len(stem)<24:return []
    arms=[np.array([p[i] for p in two][:-4][::-1]) for i in (0,1)]+[np.array(stem)]
    fits=[np.polyfit(a[:40,1],a[:40,0],1) for a in arms]
    if fits[0][0]<.15 or fits[1][0]>-.15:return []
    y=(fits[1][1]-fits[0][1])/(fits[0][0]-fits[1][0])
    x=np.polyval(fits[0],y)
    if abs(x-np.polyval(fits[2],y))>6 or abs(y-last)>24:return []
    return [np.vstack(([x,y],a[::3])) for a in arms]

def vessel(im):
    raw=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    mask=np.zeros(raw.shape,np.uint8)
    if raw.mean()<15 or raw.std()<3:return mask,[]
    crop,(x,y,r,b)=core.get_roi(im)
    dbg=core.segment_fast(crop)
    mask[y:b,x:r]=cv2.resize((dbg['mask']>0).astype('uint8'),(r-x,b-y),interpolation=cv2.INTER_NEAREST)
    return mask,trace(raw,mask)

def rectify(img,profile,key):
    if not profile:return img.copy()
    p=profile[key]
    if list(img.shape[1::-1])!=p['size']:raise ValueError('分辨率不匹配')
    K=np.asarray(p['K'],float)
    d=np.asarray(p['distortion'],float)
    return cv2.undistort(img,K,d) if np.any(d) else img.copy()

def pose(img,cfg,key):
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    return board.locate(board.detect(gray),np.array(cfg[key]['K'],float),np.array(cfg['spans_mm'])/[96,54])

def fiducial_regions(shape,F,cfg):
    # 用其余可解码标记和独立检查点推算全部方码的轮廓，覆盖粘连后漏检的方码。
    exclude=np.zeros(shape[:2],np.uint8)
    scale=np.asarray(cfg['spans_mm'],float)/[96,54]
    for i in range(len(board.CENTERS)):
        box=F.project(board.xyz(board.tag_world(i,scale)))
        cv2.fillConvexPoly(exclude,np.rint(box).astype(np.int32),1)
    return cv2.dilate(exclude,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))

def triangulate(A,B,paths,prev):
    base=B.C-A.C
    if np.linalg.norm(base)<3:raise ValueError("横移不足")
    if abs(base[0])<.9*np.linalg.norm(base):raise ValueError("两次观测应为横向位移")
    out=[]
    for p,q in zip(paths,prev):
        d=A.rays(p);e=B.rays(q)
        # 当前视线与基线确定极平面，在对照图同一支上插值求交。
        normal=np.cross(base,d)
        normal/=np.linalg.norm(normal,axis=1)[:,None]
        gap=normal@e.T
        pts=[]
        for i,row in enumerate(gap):
            idx=np.where(row[:-1]*row[1:]<=0)[0]
            if i==0:
                if abs(row[0])>.003:raise ValueError("分叉不同名或目标移动")
                v=e[0]
            elif len(idx)==1:
                j=idx[0];a=row[j]/(row[j]-row[j+1]+1e-14)
                v=e[j]*(1-a)+e[j+1]*a
            else:continue
            m=np.column_stack((d[i],-v))
            t,_,_,sing=np.linalg.lstsq(m,base,rcond=None)
            if min(t)<=0 or sing[-1]<.028:raise ValueError("交会角不足")
            P=A.C+t[0]*d[i];Q=B.C+t[1]*v
            if np.linalg.norm(P-Q)>.55:raise ValueError("视线不一致")
            pts.append((P+Q)*.5)
        if len(pts)<7:raise ValueError('共同可见段太短')
        curve=np.array(pts)
        yy=curve[:,1].copy()
        for i in range(1,len(yy)):curve[i,1]=np.median(yy[max(1,i-3):i+4])
        if np.min(curve[:,1])< -15 or np.max(curve[:,1])>1.5 or np.max(np.linalg.norm(np.diff(curve,axis=0),axis=1))>7:
            raise ValueError("深度或中心线不连续")
        out.append(curve)
    return out

def check_profile(cfg,synthetic=False):
    if not cfg or cfg.get("version")!=2:
        raise ValueError("未加载匹配的双路标定")
    if synthetic:
        if cfg.get('kind')!='synthetic':raise ValueError('回放只接受合成相机配置')
    elif cfg.get('kind')!='measured' or cfg.get('verified') is not True or not str(cfg.get('evidence') or '').strip() or cfg.get('evidence')=='VIRTUAL':
        raise ValueError('缺少实测标定证明')
    spans=np.asarray(cfg.get('spans_mm'),float)
    if spans.shape!=(2,) or not np.isfinite(spans).all() or min(spans)<=0:
        raise ValueError('靶板尺寸不完整')
    for role in ('usb','csi'):
        p=cfg[role]
        size=np.asarray(p.get('size'),float)
        k=np.asarray(p.get('K'),float)
        d=np.asarray(p.get('distortion'),float)
        if size.shape!=(2,) or not np.isfinite(size).all() or np.any(size<64):
            raise ValueError('相机分辨率无效')
        if k.shape!=(3,3) or not np.isfinite(k).all() or min(k[0,0],k[1,1])<=0 or not np.allclose(k[2],[0,0,1]):
            raise ValueError('相机内参无效')
        if d.ndim!=1 or d.size not in (4,5,8,12,14) or not np.isfinite(d).all():
            raise ValueError('畸变参数无效')
    if cfg.get('guide_usb_mm') is not None:
        g=np.asarray(cfg['guide_usb_mm'],float)
        if g.shape!=(2,3) or not np.isfinite(g).all() or np.linalg.norm(g[0]-g[1])<1.e-4:
            raise ValueError('导轨标记无效')
    return True

def timed_out(stamps,now):
    return len(stamps)!=2 or any(not np.isfinite(k) or not 0<=now-k<=.8 for k in stamps)

def expire(mode,frame):
    usb,csi=frame['usb'].copy(),frame['csi'].copy()
    return dict(mode=mode,tip=None,tip_state='STALE',distance=None,code='帧已过期',uv=[],segments=0),[usb,csi,csi.copy()]

def process(profile,options,frame,earlier,needle,now,synthetic=False):
    if timed_out(frame['clock'],now):return expire(options['mode'],frame)
    cfg=profile
    issue=None
    try:
        if cfg:check_profile(cfg,synthetic)
        u=rectify(frame['usb'],cfg,'usb');c=rectify(frame['csi'],cfg,'csi')
    except (KeyError,AttributeError,ValueError,TypeError,cv2.error):
        cfg=None
        issue='标定与当前设备或分辨率不匹配'
        # 失去校正后，原矩形和近端锚点不再有效
        needle={}
        u=frame['usb'].copy();c=frame['csi'].copy()
    mask,paths=vessel(u)
    tip=needle_cv.detect_needle(c,needle)
    F=None
    retried=False
    if tip['state']=='NO_SHAFT' and cfg and needle.get('polarity','dark')=='dark':
        try:
            F=pose(c,cfg,'csi')
            exclude=fiducial_regions(c.shape,F,cfg)
            tip=needle_cv.detect_needle(c,needle,exclude)
            retried=True
        except (cv2.error,ValueError,np.linalg.LinAlgError):
            F=None
    res=dict(mode=options['mode'],tip=tip['tip'],tip_state=tip['state'],distance=None,code='',uv=[p.tolist() for p in paths],segments=int(mask.sum()),sequence=list(frame['seq']),delivery_ms=float(abs(np.subtract(*frame['clock']))*1000))
    res['fiducial_retry']=retried
    show=u.copy()
    # 浅绿表示 Fast-v3 初分割，亮线表示通过形状检查、用于测距的支段。
    idx=mask>0
    show[idx]=show[idx]*.76+np.array([120,240,22])*.24
    for arm in paths:
        curve=np.rint(arm).astype('i')
        cv2.polylines(show,[curve],False,(63,84,25),7,cv2.LINE_AA)
        cv2.polylines(show,[curve],False,(160,255,9),3,cv2.LINE_AA)
    if paths:cv2.circle(show,tuple(np.rint(paths[0][0]).astype('i')),13,(143,253,0),3,cv2.LINE_AA)
    right=c.copy()
    if tip['tip'] is not None:
        cv2.circle(right,tuple(np.rint(tip['tip']).astype(int)),12,(0,132,255),4)
    images=[show,right,right.copy()]
    try:
        if issue:raise ValueError(issue)
        if not mask.any():raise ValueError('USB 过暗或无可用结构')
        if tip['tip'] is None:raise ValueError('CSI 未选针杆或端点不可见')
        if abs(np.subtract(*frame['clock']))>.055:raise ValueError('两路画面到达时间差过大')
        if not cfg:raise ValueError('无实测标定，仅显示像素')
        if options['mode']=='single':raise ValueError('单视图缺少管路深度')
        if options.get('static_confirmed') is not True:raise ValueError('未确认静止条件')
        A=pose(u,cfg,'usb')
        if F is None:F=pose(c,cfg,'csi')
        if not paths:raise ValueError('未提取可靠 Y 形分叉')
        mode=options['mode']
        if mode=='plane':
            T=board.xyz(board.warp([tip['tip']],F.H))[0]
            tracks=[board.xyz(board.warp(a,A.H)) for a in paths]
        else:
            if mode=='layer':
                if options.get('depth_mm') is None:raise ValueError('未指定独立靶层')
                h=float(options['depth_mm'])
                if not 0<=h<=15:raise ValueError("靶层无效")
                tracks=[A.at(p,-h) for p in paths]
            elif mode=='multi' and earlier:
                age=frame['clock'][0]-earlier['clock'][0]
                if not 0<age<30 or not np.isfinite(earlier['clock']).all() or abs(np.subtract(*earlier['clock']))>.055:raise ValueError('参考帧失效')
                v=rectify(earlier['usb'],cfg,'usb')
                B=pose(v,cfg,'usb')
                old=pose(rectify(earlier['csi'],cfg,'csi'),cfg,'csi')
                if np.linalg.norm(old.C-F.C)>1.2 or np.linalg.norm(old.R-F.R)>.025:raise ValueError('固定视角变化')
                _,other=vessel(v)
                if not other:raise ValueError('对照图缺少分叉')
                tracks=triangulate(A,B,paths,other)
                res['reference']=B.report()
                res['baseline_mm']=float(np.linalg.norm(B.C-A.C))
            else:raise ValueError('需要随动相机的另一张静态对照图')
            if not cfg.get('guide_usb_mm'):raise ValueError('尚未标定导轨')
            a,b=A.C+np.asarray(cfg['guide_usb_mm'],float)@A.R
            d=b-a;r=F.rays([tip['tip']])[0]
            if np.linalg.norm(np.cross(d,r))<.15*np.linalg.norm(d):raise ValueError('导轨约束退化')
            t,l=np.linalg.lstsq(np.column_stack((d,-r)),F.C-a,rcond=None)[0]
            T=a+t*d
            if not 0<=t<=1 or l<=0 or np.linalg.norm(T-F.C-l*r)>.65:raise ValueError('端点偏离标定轨迹')
        dist,Q=nearest(tracks,T)
        flat,_=nearest([p[:,[0,2]] for p in tracks],T[[0,2]])
        if not np.isfinite(dist) or not np.isfinite(flat):raise ValueError("几何结果无效")
        if mode=='plane':
            # 平面标定只允许靶面范围内插值
            uv=np.array([T[::2],Q[::2]])
            if np.any(np.abs(uv)>np.array(cfg['spans_mm'])/2):raise ValueError('测量点在靶面标记范围外')
        res['edge']=bool(any(np.linalg.norm(p[-1]-Q)<.1 for p in tracks))
        mix=right.copy()
        for p in tracks:cv2.polylines(mix,[np.rint(F.project(p)).astype('i')],False,(102,247,0),5,cv2.LINE_AA)
        x,y=np.rint(F.project([T,Q])).astype(int)
        res['q_visible']=bool(0<=y[0]<mix.shape[1] and 0<=y[1]<mix.shape[0])
        cv2.line(mix,tuple(x),tuple(y),(255,88,33),3)
        cv2.circle(mix,tuple(y),9,(255,88,33),3)
        images[2]=mix
        res.update(distance=dist,flat=flat,T=T.tolist(),Q=Q.tolist(),tracks=[p.tolist() for p in tracks],
                   code={'plane':'同平面测距','multi':'横移多视角估计','layer':'按给定靶层估算'}[mode],usb=A.report(),csi=F.report())
    except (ValueError,KeyError,TypeError,cv2.error,np.linalg.LinAlgError) as exc:res['code']=str(exc)
    return res,images

