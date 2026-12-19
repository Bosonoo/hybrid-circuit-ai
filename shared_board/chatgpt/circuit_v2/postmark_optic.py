"""Shared short-range currents and left-to-right competition on a visual strip."""
import numpy as np


def read_bands(rgb):
    # RGB only. Two aligned optical strips with respective backgrounds.
    return np.stack([rgb[137:161,44:108,1],rgb[199:223,58:122,1]])


def levels(bands):
    scale=np.array([142,208],np.float32)
    bkg=np.array([243,255],np.float32)
    return (bkg[:,None,None]-bands.astype(np.float32))/scale[:,None,None]


def local(x,kernel,bias):
    # 1D convolution of full-height strips, same zero padding as training.
    n,k,l=kernel.shape
    wide=np.pad(x,((0,0),(0,0),(l//2,l//2)))
    windows=np.lib.stride_tricks.sliding_window_view(wide,l,axis=-1)
    return (windows.transpose(0,2,1,3).reshape(-1,k*l)@kernel.reshape(n,-1).T+bias).reshape(len(x),64,n).transpose(0,2,1)


def response(p,x):
    for layer in ("l1","l2","l3","l4"):
        x=local(x,p[layer+".weight"],p[layer+".bias"])
        if layer!="l4":
            x=np.maximum(x,0)
    return x


def contacts(z):
    """26 letter voltages per slot, plus padding. Suppress competing nearby peaks.

    A peak is a learned glyph onset. No alphabet codes are read out as strings.
    Padding count supplies the optical confirmation of a visible edit.
    """
    amp=1./(1.+np.exp(np.clip(-z[:,0],-40.,40.)))
    features=z[:,1:]
    hot=np.zeros((len(z),3,27),np.float32)
    hot[:,:,26]=1.
    overflow=np.zeros(len(z),bool)
    for k,a in enumerate(amp):
        t=np.pad(a,(1,1))
        places=np.flatnonzero((a>.40)&(a>t[:-2])&(a>=t[2:]))
        overflow[k]=len(places)>3
        for i,j in enumerate(places[:3]):
            b=features[k,:,j]
            b=np.exp(b-b.max())
            hot[k,i,:26]=b/b.sum()
            hot[k,i,26]=0.
    return hot,overflow


def align(p,light):
    return contacts(response(p,light))


def blank():
    a=np.zeros((3,27),np.float32)
    a[:,26]=1.
    return a
