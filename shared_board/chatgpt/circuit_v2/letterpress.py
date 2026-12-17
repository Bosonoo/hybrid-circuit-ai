"""Make a private, simulator-only font atlas with a local Pillow install.

Run separately. The model does not load glyphs. Never publish this file's
binary output or distribute system fonts.
"""
from pathlib import Path
import os
import hashlib
import json
import numpy as np
import PIL
from PIL import Image,ImageDraw,ImageFont


def build():
    dest=Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    fonts=Path(os.environ["WINDIR"])/"Fonts"
    mask=[]
    info=[]
    for name,size in (("consola",14),("consolab",14),("cour",13),("lucon",13),
                      ("consola",12),("consola",13)):
        path=fonts/(name+".ttf")
        font=ImageFont.truetype(str(path),size)
        block=[]
        for char in map(chr,range(32,127)):
            a=Image.new("L",(8,16))
            ImageDraw.Draw(a).text((0,12),char,255,font=font,anchor="ls")
            block.append(np.asarray(a))
        test=np.stack(block)
        assert len(np.unique(test,axis=0))==95 and not test[0].any()
        mask.append(test)
        info.append({"font":name,"size":size,"sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
    matrix=np.stack(mask)
    data=dict(fonts=info,pillow=PIL.__version__,numpy=np.__version__,shape=matrix.shape,
              anchor="ls",row=12,ascii=[32,126],sha256=hashlib.sha256(matrix.tobytes()).hexdigest())
    with (dest/"letters.npy").open("xb") as fh:
        np.save(fh,matrix,allow_pickle=False)
    with (dest/"letters.json").open("x") as fh:
        json.dump(data,fh,indent=2)
    print(data)


if __name__=="__main__":
    build()
