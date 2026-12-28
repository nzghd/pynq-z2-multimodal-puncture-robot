"""Jetson 原机只读检查工程，在 evidence 下生成测试证据。仅使用合成图像。"""
import argparse
from contextlib import redirect_stdout
from datetime import datetime
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

APP = Path(__file__).resolve().parents[1]
OUT = APP / "evidence"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(APP))
import cv2
import numpy as np

def save(name, report):
    report["time"] = datetime.now().astimezone().isoformat()
    report["hardware_cameras"] = False
    report["source"] = "static synthetic phantom"
    report["device"] = platform.node()
    report["machine"] = platform.machine()
    report["opencv"] = cv2.__version__
    report["numpy"] = np.__version__
    (OUT/name).write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))

def save_img(name, frame):
    assert frame.shape == (600, 1024, 3) and frame.dtype == np.uint8
    # 用 pathlib 读写文件，兼容 Windows 下包含中文的工程目录。
    target = OUT / name
    ok, encoded = cv2.imencode(".png", frame)
    if not ok:
        raise RuntimeError("无法编码验证画面")
    target.write_bytes(encoded.tobytes())
    check = cv2.imdecode(np.frombuffer(target.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    assert np.array_equal(check, frame)

def check_notebook():
    import nbformat
    from IPython import display
    source = APP / "Jetson_双相机_单文件.ipynb"
    nb = nbformat.read(str(source),as_version=4)
    nbformat.validate(nb)
    log = StringIO()
    pngs = []
    ctx = {"__name__":"__main__"}
    def record(picture):
        assert isinstance(picture,display.Image)
        img = cv2.imdecode(np.frombuffer(picture.data,np.uint8),cv2.IMREAD_COLOR)
        name="notebook_0%d.png" % (1+len(pngs))
        save_img(name,img)
        pngs.append(name)
    os.chdir(OUT)
    with redirect_stdout(log), patch.object(display,"display",side_effect=record):
        for cell in nb.cells:
            if cell.cell_type == "code":
                exec(compile(cell.source,"<notebook>", "exec"),ctx)
    assert len(pngs)==4 and not ctx["RUN_LIVE"] and not ctx["LIST_DEVICES"]
    assert not ctx["folder"].exists()
    assert len(ctx["ASSETS"])==12
    for name in ctx["ASSETS"]:
        assert ctx["read_asset"](name)==(APP/name).read_bytes(), name
    save("notebook.json",dict(notebook=source.name,sha256=sha256(source.read_bytes()).hexdigest(),
        assets=len(ctx['ASSETS']),frames=pngs,standalone_cells_run=True,log=log.getvalue().strip()))

def render():
    import main
    from optics import geometry, demo, fast_v3_core as core
    from optics.display import Panel
    ui=Panel()
    rows={}
    log={}
    result={}
    tests={"multi":[1,2,4],"flat":[3],"hidden":[1],"single":[4],"expired":[4]}
    for k,v in demo.SCENES.items():
        obs, truth=demo.sample(k)
        est,imgs=geometry.process(**obs,synthetic=True)
        est.update(demo.score(est,truth))
        if k in ("flat","multi","layer"):
            assert est["distance"] is not None and est["error_mm"]<.5
        else:
            assert est["distance"] is None and "Q" not in est and "T" not in est
        rows[v]=main.pack(est,imgs+[obs["frame"]["usb"],obs["frame"]["csi"]])
        log[k]={x:y for x,y in est.items() if x not in ("tracks","uv")}
        result[k]={x:est.get(x) for x in ("distance","error_mm","code")}
        for tab in tests.get(k,[]):
            save_img("jetson_%s_%d.png"%(k,tab),ui.page(est,imgs,tab))
    main.write_page(rows,OUT/"Jetson_Offline.html")
    (OUT/"scenes.json").write_text(json.dumps(log, ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    save("render.json",dict(details=result,optimizer=core.get_accel_backend(),cuda_devices=core.OPENCV_CUDA_DEVICES,
        count=len(result),resolution=[1024,600],valid=sum(s["distance"] is not None for s in result.values())))

def desktop():
    import main
    from optics.display import Panel
    hwnd="Jetson Vision - Offline"
    actual_wait=cv2.waitKey
    actual_show=cv2.imshow
    real_page=Panel.page
    tabs=[]
    shown=[]
    window_info=[]
    pressed=iter([ord("2"),ord("3"),ord("4"),ord("]"),ord("1"),ord("q")])
    def frame(self,r,img,tab,*a,**kw):
        tabs.append(tab)
        return real_page(self,r,img,tab,*a,**kw)
    def show(win,img):
        assert win==hwnd and img.shape==(600,1024,3)
        actual_show(win,img)
        shown.append({"tab":tabs[-1],"size":[img.shape[1],img.shape[0]]})
    def wait(_):
        actual_wait(420)
        vis=float(cv2.getWindowProperty(hwnd,cv2.WND_PROP_VISIBLE))
        shown[-1]["highgui_visible"]=vis
        if len(shown) in (1,2,3,4):
            probe=subprocess.run(["xwininfo","-name",hwnd],text=True,capture_output=True,timeout=3,env=dict(os.environ,LC_ALL="C"))
            if probe.returncode != 0: raise RuntimeError("dedicated app window missing: "+probe.stderr)
            info="\n".join(x.strip() for x in probe.stdout.splitlines() if any(k in x for k in ("Window id:","Width:","Height:","Map State:")))
            print(info)
            window_info.append(info)
            assert "IsViewable" in info,info
            # 仅抓取本应用的 X11 窗口，在独立的虚拟显示会话中核对实际渲染像素。
            if os.environ.get("JV_PRIVATE_DISPLAY")==os.environ.get("DISPLAY"):
                import struct
                xid=probe.stdout.split("Window id: ",1)[1].split()[0]
                raw=subprocess.check_output(["xwd","-silent","-id",xid],timeout=5)
                header=struct.unpack(">25I",raw[:100])
                size,version,fmt,depth,w,h,offset,order=header[:8]
                bpp,stride=header[11:13]
                ncol=header[19]
                assert version==7 and fmt==2 and bpp==32 and order==0 and offset==0 and (w,h)==(1024,600),(w,h,bpp,order)
                buf=np.frombuffer(raw,dtype=np.uint8,offset=size+12*ncol,count=stride*h)
                frame=buf.reshape(h,stride)[:,:4*w].reshape(h,w,4)[:,:,:3].copy()
                assert frame.std()>12
                save_img("x11_0%d.png"%tabs[-1],frame)
        return next(pressed,ord("q"))
    with patch.object(Panel,"page",frame),patch.object(cv2,"imshow",show),patch.object(cv2,"waitKey",wait):
        main.replay(SimpleNamespace(windowed=False))
    print("displayed",tabs,shown)
    assert tabs==[1,2,3,4,4,1],tabs
    assert len(window_info)==4
    save("desktop.json",dict(x11=os.environ["DISPLAY"],virtual_display=os.environ.get("JV_PRIVATE_DISPLAY")==os.environ["DISPLAY"],windows=window_info,tabs=tabs,frames=shown,
         closed_normally=True,events="internal navigation keys, actual OpenCV GUI and X11 mapping; no physical input"))

if __name__=="__main__":
    modes={"notebook":check_notebook,"render":render,"desktop":desktop}
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=modes)
    args=parser.parse_args()
    with patch.object(cv2,"VideoCapture",side_effect=AssertionError("offline check cannot open cameras")):
        modes[args.mode]()
