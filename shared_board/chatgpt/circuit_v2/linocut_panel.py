"""Plot recorded ink only. No captures. Public tables are sufficient to cross-check hashes."""
from pathlib import Path
from hashlib import sha256
import os
import sys
import csv
sys.path.insert(0,str(Path(__file__).resolve().parent))
from linocut_run import cases,Sheet,cell,fit,code,motion,np,SUBJECTS
from PIL import Image,ImageDraw,ImageFont


def font(n,bold=False):
    for family in ("segoeuib.ttf" if bold else "segoeui.ttf","DejaVuSans-Bold.ttf"if bold else "DejaVuSans.ttf"):
        try:return ImageFont.truetype(family,n)
        except OSError:pass
    return ImageFont.load_default(size=n)


def make(i,verify):
    control=cell.Pen(fit(i)[0],i,"live")
    img=Image.new("RGB",(1100,1040),"#fbf9f4")
    page=ImageDraw.Draw(img)
    dark="#112943"
    page.text((48,28),"CIRCUIT V2.5     /     PEN STUDY",font=font(17,True),fill="#22736a")
    page.text((47,56),"What the simulated pen actually drew",font=font(42,True),fill=dark)
    page.text((49,120),"Twelve practised subjects at a new scale. The experiment supplied the object choice.",font=font(21),fill=dark)
    seen=0
    for j,c in enumerate(cases()):
        if c["family"]!="normal" or c["side"]!=1:continue
        k,(x,y,s)=c["scenes"][0]
        board=Sheet((x,y,s),c["start"])
        drive=np.eye(cell.WIDTH,dtype="f4")[k]
        world,dots,measure=motion(control,board,drive,False,False,(k+3)%12)
        ref=verify[j]
        assert ref["subject"]==k and ref["scene"]==code(c)
        assert all(ref[f]==measure[f]for f in ("stamp","drawing","snapshot"))
        seen+=1
        xx=172+(k%4)*252
        yy=290+(k//4)*264
        page.line((xx-105,yy-118,xx+105,yy-118),fill="#ccc9c2",width=2)
        for u,v in dots:
            a,b=xx+2*(u-x),yy+2*(v-y)
            page.rectangle((a,b,a+1,b+1),fill=dark)
        page.text((xx,yy+116),SUBJECTS[k].capitalize(),anchor="mm",font=font(21,True),fill=dark)
    assert seen==12
    page.line((48,970,1052,970),fill="#ccc9c2",width=2)
    page.text((48,989),f"LINOCUT    /    Seed {i}    /    Each dot represents a recorded ink pixel shown at twice its size.",
              font=font(18),fill="#3c5960")
    return img


def public(i):
    rows={}
    for f in (Path(__file__).resolve().parent/"metrics").glob("linocut_items_*.csv"):
        with f.open(encoding="utf8",newline="")as stream:
            for v in csv.DictReader(stream):
                if int(v["seed"])==i and v["arm"]=="live"and v["part"]=="0":
                    rows[int(v["idx"])]=dict(v,subject=int(v["subject"]))
    assert len(rows)==120
    return rows


if __name__=="__main__":
    assert not sys.flags.optimize and len(sys.argv)==2
    i=int(sys.argv[1])
    dest=Path(os.environ["CIRCUIT_V2_HOME"])/f"v2linocut{i}"/"ink.png"
    img=make(i,public(i))
    if dest.exists():assert Image.open(dest).convert("RGB").tobytes()==img.tobytes()
    else:
        dest.parent.mkdir(exist_ok=True)
        with dest.open("xb")as fp:img.save(fp,format="PNG")
    print("LINOCUT",i,sha256(dest.read_bytes()).hexdigest())
