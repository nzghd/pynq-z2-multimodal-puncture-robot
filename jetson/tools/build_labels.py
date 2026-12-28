"""仅维护者修改固定文案时需要 Pillow。分发的界面直接使用预排好的标签。"""
import sys,json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from optics.display import WORDS,TABS
def build():
    font_path=next((Path(t) for t in ['C:/Windows/Fonts/msyh.ttc','/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'] if Path(t).exists()),None)
    if font_path is None:raise RuntimeError('仅在重建标签时需要中文字体')
    bitmap=Image.new('L',(1024,2600))
    d=ImageDraw.Draw(bitmap);table={}
    x=y=0
    for s in dict.fromkeys(WORDS):
        size=21 if s==WORDS[0] else 17 if s in TABS else 16
        font=ImageFont.truetype(str(font_path),size)
        left,top,right,bottom=d.textbbox((0,0),s,font=font)
        w=right-left+4
        if x+w>=1024:x=0;y+=32
        d.text((x-left+2,y-top+(26-bottom+top)//2),s,font=font,fill=255)
        table[s]=[x,y,w,26];x+=w+3
    bitmap.crop((0,0,1024,y+30)).save(root/'ui/labels.png')
    (root/'ui/labels.json').write_text(json.dumps(table,ensure_ascii=False),encoding='utf8')
if __name__=='__main__':build()
