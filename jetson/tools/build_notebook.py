"""生成随包的独立 Notebook。仅打包这里列出的离线代码与显示资源。"""
from pathlib import Path
import base64, hashlib, json, zlib
root=Path(__file__).resolve().parents[1]
files=['main.py','ui/view.html','ui/labels.json','ui/labels.png']+[
    'optics/'+s+'.py' for s in ('__init__','board','capture','demo','display','fast_v3_core','geometry','needle')]
data={}
for name in files:
    raw=(root/name).read_bytes()
    data[name]=[hashlib.sha256(raw).hexdigest(),base64.b64encode(zlib.compress(raw,9)).decode('ascii')]

cells=[]
def add(text,md=False,hide=False):
    cell=dict(cell_type='markdown' if md else 'code',id='jv-%02d'%len(cells),metadata={},source=text.strip().splitlines(True))
    if not md:cell.update(execution_count=None,outputs=[])
    if hide:cell['metadata']['jupyter']={'source_hidden':True}
    cells.append(cell)

add("""
# Jetson 双相机视觉台　｜　静态假体
**随动 USB 看模拟血管，固定 CSI 看外露针尖。** 默认运行全部单元只做离线回放。无需联网、FPGA、桌面窗口或相机。

本文件内嵌运行源码和中文字图。在当前 Python 内核对应的环境中使用 NumPy、OpenCV 和 IPython。运行时只在独立临时目录展开代码和合成图，退出各步骤后自动清理。原程序不会被覆盖。完整源码也在复核版 ZIP 中。

**实机未验证**　模拟中的误差不能作为实机精度。这里没有任何电机控制或人体操作功能。
""",True)
add("""
## 1　内嵌源码与显示资源
按文件核对 SHA-256 后才运行。可用下一节中的 read_asset('main.py').decode('utf8') 查看入口代码。
""",True)
add("ASSETS = "+repr(data),hide=True)
add('''
import hashlib, base64, zlib, sys, subprocess, tempfile, os
from pathlib import Path
from contextlib import contextmanager
from IPython.display import display, Image

def read_asset(name):
    sha,encoded=ASSETS[name]
    raw=zlib.decompress(base64.b64decode(encoded,validate=True))
    if hashlib.sha256(raw).hexdigest()!=sha:
        raise ValueError("内嵌文件校验失败 "+name)
    return raw

@contextmanager
def stage():
    with tempfile.TemporaryDirectory(prefix='jetson_dual_') as work:
        root=Path(work).resolve()
        for name in ASSETS:
            path=(root/name).resolve()
            if root not in path.parents:
                raise ValueError("异常文件路径")
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(read_asset(name))
        yield root

def run_here(work,*args):
    # 用本内核的解释器另起进程，避免污染旧 Notebook 的模块。
    result=subprocess.run([sys.executable,'-B',*args],cwd=work,env=dict(os.environ,PYTHONUTF8='1'),
                          stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf8',errors='replace')
    if result.returncode:
        raise RuntimeError(result.stdout[-3500:])
    return result.stdout

for filename in ASSETS:
    read_asset(filename)
print('校验通过，共',len(ASSETS),'个文件')
''')
add("""
## 2　四项功能回放
默认“横移复测”从随动 USB 的两次不同视角恢复管路，固定 CSI 的候选端点需要导轨约束。第 3 页另用共面靶。试试把 SCENE 改为 'single'、'layer'、'hidden'、'dark' 或 'expired'。单视图没有管路深度，故空间距离留空。
""",True)
add("""
SCENE = 'multi'
render = '''
import cv2,sys
from unittest.mock import patch
with patch.object(cv2,'VideoCapture',side_effect=AssertionError('offline only')):
    from optics import demo,geometry
    from optics.display import Panel
    ui=Panel()
    for name,pages in [(sys.argv[1],(1,2,4)),('flat',(3,))]:
        inputs,truth=demo.sample(name)
        r,images=geometry.process(**inputs,synthetic=True)
        info=demo.score(r,truth)
        for page in pages:
            if not cv2.imwrite('panel%d.png'%page,ui.page(r,images,page)):
                raise RuntimeError('无法生成预览图')
        print('JV',demo.SCENES[name],r['code'],('距离 %.3f mm  真值 %.3f mm  绝对误差 %.3f mm'%(r['distance'],info['true_mm'],info['error_mm'])) if r['distance'] is not None else '距离未输出')
'''
with stage() as folder:
    log=run_here(folder,'-c',render,SCENE)
    print('\\n'.join(line[3:] for line in log.splitlines() if line.startswith('JV ')))
    for n in range(1,5):
        display(Image(data=(folder/('panel%d.png'%n)).read_bytes(),format='png',width=1024))
""")
add("""
## 3　可选的板端检查
只在 Jetson 已连接后手动开启。先将 LIST_DEVICES 改为 True，查看 LRCP G720P 的实际设备路径，优先使用 by-id 中的视频节点。列设备不打开摄像头。旧设备编号可能变化。
""",True)
add("""
LIST_DEVICES = False
if LIST_DEVICES:
    with stage() as folder:
        print(run_here(folder,'-c','from optics.capture import usb_inventory; print(usb_inventory())'))
else:
    print('未枚举设备')
""")
add("""
## 4　可选的 Jetson 桌面双相机预览
需要板端图形桌面、带 GStreamer 与窗口支持的 OpenCV、USB ID 0c45:1915 和 CSI 0 号传感器。设置 USB_DEVICE 后，再显式启用 RUN_LIVE。窗口在 **Jetson 桌面** 显示，默认 60 秒后关闭。按 R 在固定画面依次选择矩形两角及针杆近端，C 取消，Q 退出。1 至 4 只切换画面。

实机先保留 single，只显示像素。若要进行静态假体的毫米测量，需另外提供经复核的实测标定文件。plane 仅适用于确实共面的靶。multi 还需标定导轨，按 B 暂留参考帧，并满足静态分叉、不同视角等约束。layer 需要导轨和独立测得的靶层深度。不能套用演示的相机参数。
""",True)
add("""
RUN_LIVE = False
USB_DEVICE = ''
MODE = 'single'
STATIC_CONFIRMED = False
PROFILE = ''
DEPTH_MM = None
if RUN_LIVE:
    if not USB_DEVICE:
        raise ValueError('需要先核实 USB 设备路径')
    args=['main.py','--live','--usb',USB_DEVICE,'--seconds','60','--mode',MODE]
    if PROFILE:
        args += ['--profile',str(Path(PROFILE).expanduser().resolve(strict=True))]
    if STATIC_CONFIRMED:
        args += ['--static']
    if MODE=='layer' and DEPTH_MM is not None:
        args += ['--depth',str(float(DEPTH_MM))]
    with stage() as folder:
        print(run_here(folder,*args))
else:
    print('回放结束。两路相机均未开启。')
""")
notebook=dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':dict(name='python3',display_name='Python 3',language='python')},cells=cells)
(root/'Jetson_双相机_单文件.ipynb').write_text(json.dumps(notebook,ensure_ascii=False,indent=1),encoding='utf8')
