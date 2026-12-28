"""12 个非对称方码构成同一个参考平面。纯 OpenCV，无额外识别库。"""
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np

# 每个方码的 25 个内部单元，外加一圈黑边。字典不同方向之间最小差异为 8 位。
WORDS = (10471445,15877983,20787531,15107831,15593519,24013580,
         15027074,31685832,6389282,7613659,7492075,8687530)
CENTERS = np.array([(x,z) for z in (-27,27) for x in (-48,-16,16,48)]
                   +[(x,z) for x in (-48,48) for z in (-9,9)],np.float64)
HELD = frozenset((1,6,8,11))
SIDE = 8.4
UNIT = np.array([[-1,-1],[1,-1],[1,1],[-1,1]],float)*0.5
BITS = np.array([[(n>>i)&1 for i in range(25)] for n in WORDS],np.uint8).reshape(-1,5,5)
ROT = np.array([np.rot90(b,i) for b in BITS for i in range(4)])
FULL = np.pad(BITS,((0,0),(1,1),(1,1)))
BOX = np.array([[0,0],[56,0],[56,56],[0,56]],np.float32)-0.5

def make_svg(destination):
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="148mm" height="105mm" viewBox="0 0 148 105">',
             '<rect width="148" height="105" fill="white"/>',
             '<g fill="#111" font-family="sans-serif" font-size="3" text-anchor="middle">',
             '<text x="74" y="10">JV2   /   96 x 54 mm     •     PRINT AT 100%</text>',
             '<text x="74" y="94">X RIGHT    |    Z DOWN    |    Y ABOVE PLANE</text>',
             '<text x="74" y="101">SCALE CHECK    50 mm</text></g>',
             '<path d="M49 5 V2 M49 3.5 H99 M99 2 V5" fill="none" stroke="black" stroke-width=".16"/>']
    for i,(x,z) in enumerate(CENTERS):
        a,b=74+x-SIDE/2,52+z-SIDE/2
        lines.append(f'<rect x="{a}" y="{b}" width="{SIDE}" height="{SIDE}" fill="black"/>')
        u=SIDE/7
        for row,col in zip(*np.nonzero(FULL[i])):
            lines.append(f'<rect x="{a+col*u:.3f}" y="{b+row*u:.3f}" width="{u+.001:.3f}" height="{u+.001:.3f}" fill="white"/>')
        # 标号在外圈，避开中心测量区域。
        tx=74+x if i<8 else (13 if x<0 else 135)
        ty=(18 if z<0 else 88) if i<8 else 53+z
        lines.append(f'<text x="{tx}" y="{ty}" text-anchor="middle" font-family="sans-serif" font-size="2.4" fill="#555">{i:02d}</text>')
    Path(destination).write_text('\n'.join(lines+['</svg>']),encoding='utf8')

def detect(gray):
    """ID -> 有方向的四角。重复编号会让整块板失效。"""
    h,w=gray.shape[:2]
    # 二值轮廓只用于提出候选，白黑单元从校正后的灰度图独立解码。
    mask=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,39,14)
    contours=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[-2]
    out={}
    for contour in contours:
        area=cv2.contourArea(contour)
        if area<22**2 or area>.08*w*h: continue
        p=cv2.approxPolyDP(contour,.035*cv2.arcLength(contour,True),True)
        if len(p)!=4 or not cv2.isContourConvex(p): continue
        p=p.reshape(4,2).astype(np.float32)
        if p.min()<5 or p[:,0].max()>=w-5 or p[:,1].max()>=h-5: continue
        sides=np.linalg.norm(np.roll(p,1,axis=0)-p,axis=1)
        if sides.min()<20 or sides.max()>sides.min()*3.1: continue
        if cv2.contourArea(p,oriented=True)<0:p=p[::-1].copy()
        patch=cv2.warpPerspective(gray,cv2.getPerspectiveTransform(p,BOX),(56,56))
        avg=patch.reshape(7,8,7,8)[:,2:6,:,2:6].mean(axis=(1,3))
        low,high=np.percentile(avg,[12,90])
        if high-low<50:continue
        bits=avg>(low+high)/2
        if bits.sum()-bits[1:6,1:6].sum()>1:continue
        errors=np.count_nonzero(ROT!=bits[1:6,1:6],axis=(1,2))
        k=int(errors.argmin())
        if errors[k]>1: continue
        tag,turns=divmod(k,4)
        # 如果样本旋转了 k 个逆时针直角，世界左上角位于当前角序列的 -k 处。
        p=np.roll(p,turns,axis=0).copy()
        p=cv2.cornerSubPix(gray,p,(3,3),(-1,-1),(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,20,.025))
        if tag in out:
            if np.max(np.abs(out[tag]-p))>2:return {}
        out[tag]=p.astype(float)
    return out

def tag_world(tag,scale=(1.,1.)):
    return (CENTERS[tag]+SIDE*UNIT)*np.asarray(scale)

def xyz(xz,y=0.):
    v=np.asarray(xz,float).reshape(-1,2)
    return np.column_stack((v[:,0],np.full(len(v),y),v[:,1]))

def pairs(tags,ids,scale):
    return (np.vstack([tag_world(i,scale) for i in ids]),np.vstack([tags[i] for i in ids]))

def warp(points,H):
    a=np.asarray(points,float).reshape(-1,2)
    hom=np.column_stack((a,np.ones(len(a))))@H.T
    if np.any(np.abs(hom[:,2])<1e-9): raise ValueError("平面投影退化")
    return hom[:,:2]/hom[:,2:3]

@dataclass
class Pose:
    K: np.ndarray
    R: np.ndarray
    C: np.ndarray
    H: np.ndarray
    held_mm: float
    rms_px: float
    ntags: int
    def project(self,points):
        p=(np.asarray(points,dtype=float).reshape(-1,3)-self.C)@self.R.T@self.K.T
        if np.any(p[:,2]<1e-5): raise ValueError("点在光心后方")
        return p[:,:2]/p[:,2:3]
    def rays(self,pixels):
        xy=np.asarray(pixels,dtype=float).reshape(-1,2)
        rays=np.column_stack([xy,np.ones(len(xy))])@np.linalg.inv(self.K).T@self.R
        return rays/np.linalg.norm(rays,axis=1)[:,None]
    def at(self,pixels,level):
        d=self.rays(pixels)
        if np.any(d[:,1]>=-1e-4):raise ValueError("视线没有朝向靶面")
        return self.C+d*((level-self.C[1])/d[:,1:2])
    def report(self):
        return dict(center=self.C.tolist(),tags=self.ntags,hold=self.held_mm,rms=self.rms_px)

def locate(tags,K,scale):
    train=sorted(set(tags)-HELD);held=sorted(set(tags)&HELD)
    if len(train)<4 or len(held)<2:raise ValueError("可用标记不足，需至少 4 个拟合码和 2 个检查码")
    obj,img=pairs(tags,train,scale)
    if cv2.contourArea(cv2.convexHull(obj.astype('f')))<1250:raise ValueError("标记集中在同一侧")
    H,_=cv2.findHomography(img,obj,0)
    if H is None or not np.isfinite(H).all() or np.linalg.cond(H)>1e7:raise ValueError("平面标定退化")
    check,uv=pairs(tags,held,scale)
    err=float(np.max(np.linalg.norm(warp(uv,H)-check,axis=1)))
    if err>.60: raise ValueError("保留检查点偏差超过 0.60 mm")
    obj3=xyz(obj)
    ok,rv,t=cv2.solvePnP(obj3,img,K,None,flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:raise ValueError("相机位姿求解失败")
    R=cv2.Rodrigues(rv)[0]
    C=-(R.T@t).ravel()
    if not np.all(np.isfinite(C)) or C[1]<10:raise ValueError("靶面方向或光心位置异常")
    pose=Pose(K,R,C,H,err,0.,len(tags))
    dif=pose.project(xyz(np.vstack((obj,check))))-np.vstack((img,uv))
    pose.rms_px=float(np.sqrt(np.mean(np.sum(dif*dif,axis=1))))
    if pose.rms_px>1.6 or np.max(np.linalg.norm(dif,axis=1))>4:raise ValueError("标记重投影偏差过大")
    return pose

