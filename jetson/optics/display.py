"""1024 × 600 被动预览。中文固定文案以位图资源随包提供，无板端字体依赖。"""
from pathlib import Path
import cv2
import numpy as np
import json

BASE=Path(__file__).resolve().parents[1]/'ui'
ink=(56,47,23);sub=(114,105,81);green=(98,109,0);orange=(22,75,180)
line=(227,225,215);paper=(245,245,241);white=(255,255,255)
TABS=('01   分别识别','02   同图叠加','03   平面距离','04   三维距离')
WORDS=[
 'Jetson 双相机视觉台','静态假体 · 合成回放','USB + CSI · 实时采集',
 'R   选针杆','B   留参考','Q   退出','USB  随动相机 · 管路','CSI  固定相机 · 外露针尖',
 '分割像素 / px','针尖候选 / px','俯视 / mm','空间 / mm','平面 / mm',
 '同一画面中的投影','同平面点到线','可见中心线最近距离',
 '橙圈为针尖候选，绿色为管路中心线','只适用于同一平面上的两个目标',
 'T 为外露端点，Q 为中心线最近点','本页尚无有效测量','请先核对两路观测和标定',
 '当前画面未通过复核','已冻结 CSI　依次点选矩形两角，再点针杆近端。C 取消',
 '按 R 在 CSI 画面圈选针杆','像素显示 · 未启用空间测距','两路到达时间差',
 '静态假体 · 横移复测','独立给定深度 · 靶层估计','静态靶 · 共面测量','有参考图','无参考图',
 '最近点靠近视野边缘','诊断原因请查看终端','请使用共面靶模式','本次只测量共面距离',
 '旋转视图用左右方括号键','上一组','下一组','未启用相机','USB 过暗或无可用结构',
 'CSI 未选针杆或端点不可见','帧已过期','两路画面到达时间差过大','无实测标定，仅显示像素',
 '未提取可靠 Y 形分叉','未确认静止条件','单视图缺少管路深度','标定与当前设备或分辨率不匹配',
 '需要随动相机的另一张静态对照图','横移不足','分叉不同名或目标移动','未指定独立靶层',
 '参考帧失效','固定视角变化','对照图缺少分叉','尚未标定导轨','导轨约束退化','端点偏离标定轨迹',
 '可用标记不足，需至少 4 个拟合码和 2 个检查码',
 '同平面测距','横移多视角估计','按给定靶层估算','按 B 留参考图，不驱动机构',
 '间隔过长，请重新留参考图','当前画面过暗，请先检查照明','平面映射不适用悬空端点',
 *TABS
]
def draw_graph(canvas,r,az):
    ca,sa=np.cos(az),np.sin(az)
    def uv(p):
        x,y,z=np.array(p).T
        return np.rint(np.column_stack((343+9*(x*ca-z*sa),282+5.35*(x*sa+z*ca)-8.4*y))).astype('i')
    def stroke(p,color,w=1):
        cv2.polylines(canvas,[uv(p)],False,color,w,cv2.LINE_AA)
    canvas[118:447,18:667]=(243,241,234)
    for k in range(-20,21,5):
        stroke([[k,0,-20],[k,0,20]],(222,216,200))
        stroke([[-20,0,k],[20,0,k]],(222,216,200))
    for p in r['tracks']:stroke(p,green,4)
    A,B=uv([r['T'],r['Q']])
    for i in range(0,30,2):
        P=A+(B-A)*i/30
        Q=A+(B-A)*(i+1)/30
        cv2.line(canvas,tuple(P.astype(int)),tuple(Q.astype(int)),(156,70,34),2,cv2.LINE_AA)
    for pt,letter,col in ((A,'T',orange),(B,'Q',(156,70,34))):
        cv2.circle(canvas,tuple(pt),6,col,-1,cv2.LINE_AA)
        cv2.putText(canvas,letter,tuple(pt+[10,-3]),0,.62,col,2,cv2.LINE_AA)

class Panel:
    def __init__(self):
        self.legend=json.loads((BASE/'labels.json').read_text(encoding='utf8'))
        self.words=cv2.imdecode(np.frombuffer((BASE/'labels.png').read_bytes(),np.uint8),0)
    def text(self,c,s,x,y,col=ink,center=False):
        a,b,w,h=self.legend.get(s,self.legend['诊断原因请查看终端'])
        if center:x-=w//2
        alpha=self.words[b:b+h,a:a+w,None].astype(np.float32)/255
        img=c[y:y+h,x:x+w]
        if img.shape[:2]==(h,w):img[:]=img*(1-alpha)+np.array(col)*alpha
    def page(self,r,img,tab,angle=.45,live=False,has_reference=False,raw=None):
        c=np.full((600,1024,3),255,np.uint8)
        def label(s,x,y,col=ink,center=False):self.text(c,s,x,y,col,center)
        def num(s,x,y,scale=.78,color=green):
            cv2.putText(c,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,2 if scale>.56 else 1,cv2.LINE_AA)
        label('Jetson 双相机视觉台',18,13)
        label('USB + CSI · 实时采集' if live else '静态假体 · 合成回放',245,16,green)
        for x,s in zip([688,809,939],['R   选针杆','B   留参考','Q   退出'] if live else ['上一组','下一组','Q   退出']):
            label(s,x,17,sub)
        c[54:106,:]=paper
        for i,s in enumerate(TABS):
            if i==tab-1:
                c[54:104,i*256:i*256+256]=(239,246,238)
                c[103:106,i*256:i*256+256]=green
            label(s,i*256+128,69,green if i==tab-1 else sub,True)
        val=r['distance'];planar=r['mode']=='plane'
        note=r['code']
        mismatch=(tab==3 and not planar) or (tab==4 and planar)
        if tab==1 or val is None or mismatch:
            for j,s in enumerate(['USB  随动相机 · 管路','CSI  固定相机 · 外露针尖']):
                x=16+j*502
                label(s,x,128,orange if j else green)
                c[160:436,x:x+490]=cv2.resize(img[j],(490,276),interpolation=cv2.INTER_AREA)
            if mismatch and val is not None:note='请使用共面靶模式' if tab==3 else '本次只测量共面距离'
        else:
            if tab==4:draw_graph(c,r,angle)
            else:c[117:448,42:630]=cv2.resize(img[2],(588,331),interpolation=cv2.INTER_AREA)
            label(['','同一画面中的投影','同平面点到线','可见中心线最近距离'][tab-1],688,175,green)
            num(f'{val:.3f} mm',688,253,1.08)
            label(['','橙圈为针尖候选，绿色为管路中心线','只适用于同一平面上的两个目标','T 为外露端点，Q 为中心线最近点'][tab-1],688,284,sub)
            if r.get('edge'):label('最近点靠近视野边缘',688,327,orange)
            elif tab==4:label('旋转视图用左右方括号键',688,327,sub)
        c[459:543,:]=paper
        data=[(18,'分割像素 / px',str(r['segments'])),(229,'针尖候选 / px','%.1f, %.1f'%tuple(r['tip']) if r['tip'] else '--'),
              (585,'平面 / mm' if planar else '俯视 / mm','--' if val is None else '%.3f'%r['flat']),
              (804,'空间 / mm','--' if planar or val is None else '%.3f'%val)]
        for x,s,value in data:label(s,x,467,sub);num(value,x,525)
        if r['tip_state']=='SETUP_REQUIRED' and r['segments']:note='按 R 在 CSI 画面圈选针杆'
        label(note,18,560,orange if val is None or mismatch else green)
        if not live:label('未启用相机',865,560,sub)
        else:
            label('有参考图' if has_reference else '无参考图',555,560,sub)
            label('两路到达时间差',697,560,sub);num('%.1f ms'%r.get('delivery_ms',0),850,577,.55,sub)
        return c
    def roi(self,image,points):
        c=np.full((600,1024,3),255,np.uint8)
        c[42:600,16:1008]=cv2.resize(image,(992,558))
        self.text(c,'已冻结 CSI　依次点选矩形两角，再点针杆近端。C 取消',18,9,green)
        dots=[(round(x*991)+16,round(y*557)+42) for x,y in points]
        if len(dots)>=2:cv2.rectangle(c,dots[0],dots[1],(255,180,50),2)
        for p in dots:cv2.circle(c,p,7,(0,170,255),2)
        return c

