"""只在自建 1024×600 Xephyr 虚拟屏验证合成回放。结束时正常关闭所启动的进程。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import subprocess as sub
import time
import sys
import shutil

base=Path(__file__).resolve().parents[1]
os.chdir(base)
log=base/'evidence'
log.mkdir(exist_ok=True)
authdir=log.resolve()
assert (base/'main.py').is_file() and (base/'run_demo.sh').is_file()
for tool in ('Xephyr','xauth','xdpyinfo','xwininfo','xwd'):
    if not shutil.which(tool):
        raise SystemExit('缺少图形测试工具 '+tool)
def finish(proc):
    if proc.poll() is None:
        proc.terminate()
        try:proc.wait(timeout=7)
        except sub.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3)

with TemporaryDirectory(prefix='screen_',dir=authdir) as td:
    auth=Path(td)/'session'
    auth.touch(mode=0o600)
    n=next(i for i in range(92,146) if not Path('/tmp/.X11-unix/X%d'%i).exists() and not Path('/tmp/.X%d-lock'%i).exists())
    display=':%d'%n
    parent=dict(os.environ,DISPLAY=os.environ.get('DISPLAY') or ':0',LC_ALL='C.UTF-8')
    env=dict(parent,DISPLAY=display,JV_PRIVATE_DISPLAY=display,XAUTHORITY=str(auth))
    sub.run(['xauth','-f',str(auth)],input='add '+display+' MIT-MAGIC-COOKIE-1 '+os.urandom(16).hex()+'\n',text=True,check=True,timeout=5)
    server=sub.Popen(['Xephyr',display,'-auth',str(auth),'-noreset','-nolisten','tcp','-no-host-grab','-screen','1024x600','-title','Jetson vision offline validation'],env=parent,stdout=sys.stdout,stderr=sys.stdout)
    try:
        for i in range(70):
            if server.poll() is not None:
                raise RuntimeError("Nested screen failed")
            probe=sub.run(['xdpyinfo','-display',display],env=env,capture_output=True,text=True,timeout=2)
            if probe.returncode==0:break
            time.sleep(.1)
        else:raise RuntimeError("Display did not start")
        assert '1024x600 pixels' in probe.stdout
        print("Xephyr",display,'1024x600')
        sub.run([sys.executable,'-B','-u','tools/verify_board.py','desktop'],env=env,check=True,timeout=65)
        print('Checked 4 UI pages and normal replay exit')
        with (log/'launcher.log').open('w',encoding='utf8') as output:
            app=sub.Popen(['sh',str(base/'run_demo.sh')],env=dict(env,PYTHON=sys.executable),stdout=output,stderr=sub.STDOUT)
            try:
                visible=0
                for i in range(95):
                    if app.poll() is not None:
                        raise RuntimeError('Standalone launcher exited early')
                    proc=sub.run(['xwininfo','-name','Jetson Vision - Offline'],env=env,capture_output=True,text=True,timeout=3)
                    if proc.returncode==0 and 'IsViewable' in proc.stdout and 'Width: 1024' in proc.stdout and 'Height: 600' in proc.stdout:
                        visible+=1
                        if visible>=15:break
                    else:visible=0
                    time.sleep(.2)
                assert visible>=15
                print("Standalone run_demo.sh mapped 1024x600 for 15 checks")
            finally:finish(app)
    finally:
        finish(server)
print('Private screen closed')
