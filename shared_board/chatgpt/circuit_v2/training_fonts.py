"""Produce a private simulator-only matrix for V2PRINTR. Requires local Pillow."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import PIL
from PIL import Image,ImageDraw,ImageFont


# Deliberately disjoint from every family used by the six original renderers.
SOURCES=("arial","arialbd","calibri","calibrib","times","timesbd","segoeui","segoeuib",
         "georgia","georgiab","verdana","verdanab","tahoma","tahomabd","trebuc","trebucbd",
         "constan","constanb","Candara","Candarab","corbel","corbelb","CENTURY","bahnschrift")


def build():
    root=Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    rows=[]
    info=[]
    for name in SOURCES:
        f=Path(os.environ["WINDIR"])/"Fonts"/(name+".ttf")
        digest=hashlib.sha256(f.read_bytes()).hexdigest()
        for size in (11,12,13):
            font=ImageFont.truetype(str(f),size)
            glyphs=[]
            for i in range(32,127):
                img=Image.new("L",(8,16))
                ImageDraw.Draw(img).text((4,12),chr(i),fill=255,font=font,anchor="ms")
                glyphs.append(np.asarray(img))
            rows.append(glyphs)
            info.append(dict(name=name,size=size,source=digest))
    a=np.asarray(rows)
    assert a.shape==(72,95,16,8)
    stamp=dict(shape=a.shape,version=PIL.__version__,faces=info,anchor=[4,12,"ms"],
               digest=hashlib.sha256(a.tobytes()).hexdigest())
    with (root/"practice_type.npy").open("xb") as f:
        np.save(f,a,allow_pickle=False)
    with (root/"practice_type.json").open("x") as f:
        json.dump(stamp,f,indent=2)
    print(stamp["shape"],stamp["digest"])


if __name__=="__main__":
    build()
