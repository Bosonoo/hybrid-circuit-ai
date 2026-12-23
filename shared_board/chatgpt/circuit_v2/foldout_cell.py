"""FOLDOUT optical front end. Only RGB and the currently held projection."""
import numpy as np
from keyway_cell import normal,line

ROWS=(68,224,248,272)
CUE=(43,125,179)
END=(186,65,14)
LIMIT=64


def letters(signal):
    return "".join(chr(32+int(y)) for y in signal)


def strip(rgb,y,maxwidth):
    ends=np.flatnonzero((rgb[y+17,78:667]==END).all(-1))
    if len(ends)!=4:return None
    length=(int(ends[0])-2)//8
    if not 0<=length<=maxwidth:return None
    x=2+length*8
    if int(ends[0])!=x or int(ends[-1])!=x+3:return None
    if not (rgb[y+17:y+20,x+78:x+82]==END).all():return None
    return length


def card(rgb):
    """Labelled practice control only. The display prints the canonical order."""
    signals=[]
    assert rgb.shape==(450,800,3)
    for y,n in ((310,64),(334,31)):
        assert strip(rgb,y,LIMIT)==n
        signals.append(rgb[y:y+16,80:80+n*8,1].reshape(16,n,8).transpose(1,0,2))
    one=normal(255-np.concatenate(signals))
    return np.concatenate((one,one),axis=0).T.copy()


def observe(weights,rgb):
    assert weights.shape==(129,190)
    if rgb.shape!=(450,800,3) or rgb.dtype!=np.uint8:return None
    if not (rgb[91,[61,708]]==CUE).all():return None
    if not (rgb[5,[16,700]]==(96,65,126)).all():return None
    sizes=[strip(rgb,y,LIMIT)for y in ROWS]
    # Require explicit end-marks even for all remaining empty lines. A
    # completely omitted line cannot silently become a shorter message.
    if None in sizes or not sizes[0]:return None
    msg=[]
    prev=LIMIT
    for y,n in zip(ROWS,sizes,strict=True):
        if n:
            if prev!=LIMIT:return None
            digits=line(weights,rgb,y)
            if digits is None or len(digits)!=n:return None
            msg.extend(digits)
        prev=n
    return letters(msg)


def tail(weights,frame):
    v=line(weights,frame,68)
    return None if v is None else letters(v)
