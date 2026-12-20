"""Private held glyphs for the simulator. Requires local fonts and Pillow."""
from pathlib import Path
from hashlib import sha256
import json
import os
import numpy as np
import PIL
from PIL import Image,ImageDraw,ImageFont


def main():
    root=Path(os.environ["CIRCUIT_V2_HOME"])
    dest=root/"v2lightboxfaces"
    dest.mkdir(exist_ok=True)
    banks=[]
    inputs=[]
    for name,size in (("courbd",14),("lucon",14)):
        path=Path(os.environ["WINDIR"])/"Fonts"/(name+".ttf")
        face=ImageFont.truetype(str(path),size)
        glyphs=[]
        for char in map(chr,range(32,127)):
            pic=Image.new("L",(8,16))
            ImageDraw.Draw(pic).text((0,12),char,255,font=face,anchor="ls")
            glyphs.append(np.asarray(pic))
        data=np.stack(glyphs)
        banks.append(data)
        inputs.append(dict(family=name,size=size,distinct=len(np.unique(data,axis=0)),
                           sha256=sha256(path.read_bytes()).hexdigest()))
    pair=np.stack(banks)
    assert pair.shape==(2,95,16,8)
    d=dict(shape=list(pair.shape),sources=inputs,anchor="ls",row=12,pillow=PIL.__version__,
           numpy=np.__version__,sha256=sha256(pair.tobytes()).hexdigest())
    location=dest/"faces.npy"
    if not location.exists():
        with location.open("xb") as out:
            np.save(out,pair,allow_pickle=False)
    assert np.array_equal(np.load(location,allow_pickle=False),pair)
    ticket=dest/"settings.json"
    if not ticket.exists():
        with ticket.open("x") as out:
            json.dump(d,out,sort_keys=True)
    assert d==json.loads(ticket.read_bytes())
    print(d)


if __name__=="__main__":
    main()
