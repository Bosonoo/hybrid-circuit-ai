"""Training-only whole word mark for SPINE. Numerical bits, no strings saved."""
from bisect import bisect_right
from hashlib import sha256
from itertools import accumulate
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
from book_stream import read,CODE,ANSWER,digest
from book_pack import ALPHABET,ROOT


EDITION="40f93e1ae81355b20743ce140de816262b1cd1a7e5b97f71683c51dbb6b5061c"
SETS=("salon","fables","situations")
WORD=re.compile(rb"[a-z]+")
SKIP=frozenset(b"""
the a an which your their that there this those these and but for out into they then now like more
what where when why how have can not any its has had was were are ask make from here would could
will you use our give only about let may who should some would did said their has either keep than
than all old them new him her his does should also just few want must first last write draft list
please answer name question story word words tell short long give another before many both with
one two three right yes reply she very much each while never any later get over under between
""".split())


def labels(a,vocab):
    ids=(a&CODE).tolist()
    controls=np.flatnonzero((a&CODE)<8).tolist()
    out=np.zeros(len(ids),dtype=np.uint8)
    subject=set()
    for j,site in enumerate(controls):
        code=ids[site]
        if code==0:
            subject.clear()
        elif code in (1,2):
            stop=controls[j+1]
            if ids[stop]!=3 or int(a[stop])!=(3 if code==1 else 3+ANSWER):
                raise ValueError("turn")
            letters=[vocab[t] for t in ids[site+1:stop]]
            text=b"".join(letters)
            if code==1:
                subject.update(w for w in WORD.findall(text) if len(w)>=3 and w not in SKIP)
            elif subject:
                edges=list(accumulate(map(len,letters)))
                for m in WORD.finditer(text):
                    if m.group() in subject:
                        out[site+1+bisect_right(edges,m.start())]=1
        elif code!=3:
            raise ValueError("contact")
    if np.any(out.astype(bool)&(((a&CODE)<8)|((a&ANSWER)==0))):
        raise ValueError("non-answer mark")
    return out


def packet(folder,codec):
    pieces=[b""]*8+[codec.decode([j]).lower().encode("utf8") for j in range(4088)]
    for source in SETS:
        for j in range(3):
            name=source+"_"+format(j,"03d")
            a,pin=read(folder,name,ALPHABET)
            mask=labels(a,pieces)
            b=np.packbits(mask,bitorder="little").tobytes()
            print(name,len(a),int((a>=ANSWER).sum()),int(mask.sum()),pin,sha256(b).hexdigest(),flush=True)
            yield b


def main():
    from tokenizers import Tokenizer
    folder=ROOT/"edition1"
    assert digest(folder/"alphabet.json")==ALPHABET
    dest=ROOT/"spine"
    dest.mkdir(exist_ok=True)
    final=dest/"marks.bin"
    buf=b"".join(packet(folder,Tokenizer.from_file(str(folder/"alphabet.json"))))
    if final.is_file():
        if buf!=final.read_bytes():
            raise ValueError("inconsistent marks")
    else:
        with final.open("xb") as f:
            f.write(buf)
    print("marks",len(buf),digest(final),flush=True)


if __name__=="__main__":
    main()
