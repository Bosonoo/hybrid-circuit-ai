"""PIVOTGAIN. Exact gain at arbitrary horizons for inverse integer chances.

This calculation maintains triangular sums in the execution-count index.
No binomial tree is expanded. The last negative stretch is certified by
ODDSWIRE before using the analytic tail to bound all later horizons.
"""
from fractions import Fraction as F
from pathlib import Path
from time import monotonic
import sys
import argparse

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import table
from secondwire_opt import delta,digest

CHANCES=(4,5,6,8,10,12,13,15,16,20,24,25,32,40,50,64,80,100,128,160,
         200,256,320,400,512,640,800,1000,1024,1280,1600,2000,2048,3200,4096)


def convolution(b):
    """At step m return d^m E_m, q=1/b, d=b-1."""
    d=b-1
    bpow=dpow=1
    blocks=[]
    m=0
    while True:
        z=4*bpow-5*dpow-3*m*dpow//d
        value=bpow-2*dpow-min(z,0)
        for i,h in enumerate(blocks):
            x,r=divmod(h[-1],d**(i+1))
            assert not r
            value-=x
        yield value
        # h[j]=4*d^m sum_{l<m} C(m-1-l,j) g_i(l), j=0,...,i.
        while len(blocks)*4*dpow<z:
            blocks.append([0]*(len(blocks)+1))
        for i,h in enumerate(blocks):
            for j in range(i,0,-1):h[j]=d*(h[j]+h[j-1])
            h[0]=d*(h[0]+min(4*dpow,max(0,z-i*4*dpow)))
        dpow*=d
        bpow*=b
        m+=1


def gain(b,retain=None):
    assert b>=4
    d=b-1
    target=1+int(b>=13)
    marks=[]
    c=total=last=record=0
    den=b*b
    completed=False
    blocks=[]
    curve=convolution(b)
    end=12*b
    for m in range(end):
        t=m+2
        x=0 if completed else next(curve)
        if not completed and (b<=50 or m%max(1,b//6)==0 and b<=400):
            assert F(4*x,b**m)==delta(m,F(1,b))
        if x<0:
            if blocks and blocks[-1][1]+1==m:blocks[-1][1]=m
            else:blocks.append([m,m])
        elif x>0 and len(blocks)==target:
            completed=True
        c=d*c+max(0,-x)
        total=d*total+c
        g=4*total
        if retain is not None:retain[t]=F(g,den)
        if g>record:
            marks=[t]
            record=g
        elif g==record and g:marks.append(t)
        if completed and g<last:
            # Future gains have strictly decreasing successive ratios.
            # Convert just the maximum. The running record already uses den.
            kept=F(record,den)
            break
        last=g*b
        record*=b
        den*=b
    assert completed and g<last and len(blocks)==target and marks
    assert all(0<r<=m for _,r in blocks)
    second=blocks[1] if target>1 else [0,0]
    return dict(b=b,first=blocks[0][0],end=blocks[0][1],second=second[0],
                stop=second[1],left=marks[0],right=marks[-1],ties=len(marks)-1,
                checked=t,scaled=str(F(marks[0]-1,b)),floor12=kept*10**12//1,
                digest=digest(kept))


def main(args):
    begin=monotonic()
    rows=[]
    for b in sorted(CHANCES,reverse=args.reverse):
        rows.append(gain(b))
        if b>=1000:print(b,rows[-1]['left'],rows[-1]['floor12'],flush=True)
    table("pivotgain_chances",sorted(rows,key=lambda r:r["b"]),args.write)
    print("Checked in",round(monotonic()-begin,3),"s")


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Keep assertions")
    z=argparse.ArgumentParser(description=__doc__)
    z.add_argument("--write",action="store_true")
    z.add_argument("--reverse",action="store_true")
    main(z.parse_args())
