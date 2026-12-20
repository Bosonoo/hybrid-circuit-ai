"""Private fixed-width simulator lessons and independent test contacts. No OS input."""
from pathlib import Path
from hashlib import sha256
import json
import os
import numpy as np
import PIL
from PIL import Image,ImageDraw,ImageFont

LEARN=("LTYPE.TTF","LTYPEB.TTF","OCRAEXT.TTF","msgothic.ttc")
HOLD=("mingliub.ttc","simsun.ttc")


def draw(inputs):
    x=[]
    meta=[]
    for file,size in inputs:
        p=Path(os.environ["WINDIR"])/"Fonts"/file
        font=ImageFont.truetype(str(p),size,index=0)
        pictures=[]
        widths=[]
        for char in map(chr,range(32,127)):
            cell=Image.new("L",(8,16))
            ImageDraw.Draw(cell).text((4,12),char,255,font=font,anchor="ms")
            pictures.append(np.asarray(cell))
            widths.append(font.getlength(char))
        a=np.stack(pictures)
        assert not a[0].any() and len(np.unique(a,axis=0))==95 and len(set(widths))==1
        x.append(a)
        meta.append(dict(family=Path(file).stem,collection=0,size=size,advance=widths[0],
                         sha256=sha256(p.read_bytes()).hexdigest(),distinct=95,digest=sha256(a.tobytes()).hexdigest()))
    return np.stack(x),meta


def save(root,name,raw):
    dest=root/name
    dest.mkdir(exist_ok=True)
    data,inputs=draw(raw)
    output=dest/"faces.npy"
    if not output.exists():
        with output.open("xb") as stream:
            np.save(stream,data,allow_pickle=False)
    assert np.array_equal(np.load(output,allow_pickle=False),data)
    doc=dict(shape=list(data.shape),sources=inputs,anchor="ms",row=12,column=4,pillow=PIL.__version__,
             numpy=np.__version__,sha256=sha256(data.tobytes()).hexdigest())
    ticket=dest/"settings.json"
    if not ticket.exists():
        with ticket.open("x",encoding="utf8") as stream:
            json.dump(doc,stream,sort_keys=True)
    assert doc==json.loads(ticket.read_bytes())
    print(name,doc["sha256"])


if __name__=="__main__":
    home=Path(os.environ["CIRCUIT_V2_HOME"])
    save(home,"v2lightboxrpractice",[(z,size) for z in LEARN for size in (12,13,14)])
    save(home,"v2lightboxrheld",[(z,14) for z in HOLD])
