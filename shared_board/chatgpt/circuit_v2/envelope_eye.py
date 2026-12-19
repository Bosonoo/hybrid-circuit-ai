"""Level currents to word contacts, with no answer or word vocabulary."""
import numpy as np

XY=((72,185),(72,234),(48,106))
WIDTH=576


def bands(rgb,question=False):
    strips=[]
    for i in ([2] if question else [0,1]):
        x,y=XY[i]
        background=243 if i==2 else 255
        box=rgb[y-20:y+20,x-8:x-8+WIDTH,1]
        strips.append((background-box.astype(np.float32))/(background-47.))
    return np.stack(strips)


def response(weights,x):
    for k in "abcd":
        kernel=weights[k+".weight"]
        n,m,h=kernel.shape
        a=np.pad(x,((0,0),(0,0),(h//2,h//2)))
        frame=np.lib.stride_tricks.sliding_window_view(a,h,axis=-1)
        flat=frame.transpose(0,2,1,3).reshape(-1,m*h)
        y=flat@kernel.reshape(n,m*h).T+weights[k+".bias"]
        x=y.reshape(len(x),-1,n).transpose(0,2,1)
        if k!="d":
            x=np.maximum(x,0.)
    return x


def gather(codes):
    # Compress contiguous lit columns. Blank spans are timing samples.
    signal=codes[(codes!=0)&(codes!=np.r_[0,codes[:-1]])]
    grid=np.zeros((14,10),np.uint8)
    row=col=0
    for c in signal:
        if c==30:  # visible space
            row+=int(col>0)
            col=0
            continue
        if c>=27 and col:
            row+=1
            col=0
        if row>=14 or col>=10:
            return np.zeros_like(grid)
        grid[row,col]=c
        col+=1
        if c>=27:
            row+=1
            col=0
    return grid


def sense(weights,rgb,question=False):
    field=response(weights,bands(rgb,question))
    return [gather(col) for col in field.argmax(1)]
