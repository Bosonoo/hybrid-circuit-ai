"""Offline reproduction of the three visual probes supplied with the owner's review.

Python 3.10+, NumPy. Optional --archive results/R3FIELDR/CPE1_test.json
checks every action against the original comparator on chatgpt-v1 at
908e219ba29856cef631a94bcffa863a65417a6e. The projection refers to
vision_circuit_lean.py at 874ce12ea421e9ce18e30a4e34d29fb76ba64bd0.
The drawing generator and fixed comparator derive from field_world,
ink_world, return_field and field_cell. This transcription has no fits.
"""
import argparse
from collections import Counter, deque
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import numpy as np

# Pinned public BLAKE2b deck fingerprints and SHA256 of the 96 flat tapes.
REFERENCE={
    "656357_open":("99f69a5c88f791d3b2f0d1a304494f4c",
        "64ee3b022a7a3d21d70584aa66c08c14" "ed67ca8e2c45e9e27638bce673ed016d"),
    "656357_box":("63a2ff31c399a928439f3e6c43a2ff15",
        "291dd64838075420bef6d04e9841ace1" "2b40ea78a36eae8d9609a766996270aa"),
    "656357_mixed":("7e2188754ec9a8dc0d8a4fbf3a8aea8e",
        "83ca99b84a52f29c81a67ab8ba2759cb" "a0b2e31e6a639138805430cbf90014ae"),
    "656357_detail":("4ac498f4d7f3b2ca39e3d7beaf95dad5",
        "4ef385aa22efc23170fa7126cd0a6d19" "0c72dcbc72ab7bd50b74ae12fdadedec"),
    "894067_open":("dd2120e0426c0a387a630e9fc6a1a485",
        "8b410ded84119c4fe2a46c965a769f06" "c4b638f2b4796188bb8a1abdac338314"),
    "894067_box":("0f8de4eac8e2ecf98f6be0742940a471",
        "8a8291ba27dd8945e2361c8e44e839f0" "88603f17534845b4ace653168d1d979b"),
    "894067_mixed":("0a90ba4190bb801e366b04d40b1dc3a7",
        "2a649e6ec2341630294adcf2dceb0100" "16b9b15a4944cc553abfb9c09a72ae8e"),
    "894067_detail":("9d38dfc9ad81637cf8d70d76882ba902",
        "94d56d1e3d4184899d4dd53e3a21a7ad" "f3afcb78465f9c5e07076edaac7d27f1")
}
STYLES=("open","box","mixed","detail")
DIRECTIONS=((1,0),(1,1),(0,1),(-1,1),(-1,0),(-1,-1),(0,-1),(1,-1))
SIDE=48


def spatial_lanes(p,crossed=True):
    """The 32 spatial inputs only. A new reader is needed if these change."""
    p=np.asarray(p)
    assert p.shape[-2:]==(32,32)
    a=p.reshape(*p.shape[:-2],16,2,16,2).sum(axis=(-3,-1))
    x,y=a.sum(-2),a.sum(-1)
    if not crossed:
        return np.concatenate((x,y),axis=-1)
    grid=np.arange(16,dtype=float)/15
    mixed=(a*np.outer(grid,grid)).sum((-2,-1))
    return np.concatenate((x,y[...,:15],mixed[...,None]),axis=-1)


def pairing_test(emit):
    groups={k:Counter() for k in ("old","8bit_product","float32_product")}
    points=list(itertools.product(range(16),repeat=2))
    for (x,y),(u,v) in itertools.combinations(points,2):
        marg=(x,u,min(y,v),max(y,v))
        product=(x*y+u*v)/450
        groups["old"][marg]+=1
        groups["8bit_product"][marg+(round(255*product),)]+=1
        groups["float32_product"][marg+(np.float32(product),)]+=1
    for k,c in groups.items():
        n=sum(c.values())
        emit("two_peaks",k,"maps",n)
        emit("two_peaks",k,"distinct_codes",len(c))
        emit("two_peaks",k,"maps_with_a_collision",sum(v for v in c.values() if v>1))
        emit("two_peaks",k,"best_exact_uniform_decode_pct",100*len(c)/n)
    assert len(groups["old"])==18240 and len(groups["float32_product"])==32640

    def example(coords):
        p=np.zeros((32,32))
        for x,y in coords:
            p[2*y,2*x]=1/len(coords)
        return p

    a,b=example([(1,1),(14,14)]),example([(14,1),(1,14)])
    assert np.array_equal(spatial_lanes(a,False),spatial_lanes(b,False))
    assert not np.array_equal(spatial_lanes(a),spatial_lanes(b))
    a,b=example([(0,1),(1,2),(2,0)]),example([(0,2),(1,0),(2,1)])
    assert np.allclose(spatial_lanes(a),spatial_lanes(b))
    emit("three_peaks","constructed","same_code",1)


def shape(r,kind,cx,cy):
    a,b=r.randint(5,8),r.randint(5,8)
    if kind=="box":
        vs=[(-a,-b),(a,-b),(a,b),(-a,b),(-a,-b)]
    elif kind=="curve":
        vs=[(round(a*math.cos(t)),round(b*math.sin(t))) for t in np.linspace(0,2*math.pi,97)]
    elif kind=="open":
        vs=([(-a,b),(-a,-b),(0,-b),(0,b),(a,b),(a,-b)] if r.random()<.5
            else [(-a,-b),(-a,0),(0,b),(a,0),(a,-b)])
    else:
        vs=([(-a,-b),(a,b),(-a,b),(a,-b),(-a,-b)] if r.random()<.5
            else [(-a,0),(0,0),(0,-b),(0,b),(0,0),(a,0)])
    k=r.randrange(8)
    def transform(x,y):
        if k>=4:
            x=-x
        for _ in range(k%4):
            x,y=-y,x
        return x,y
    vs=[transform(*v) for v in vs]
    out=[vs[0]]
    for (x,y),(u,v) in zip(vs,vs[1:]):
        n=max(abs(u-x),abs(v-y))
        out.extend((round(x+(u-x)*i/n),round(y+(v-y)*i/n)) for i in range(1,n+1))
    return [(x+cx,y+cy) for x,y in out]


def deck(salt,kind):
    r=random.Random(948703+salt+2027*("open","box","mixed","blur","detail").index(kind))
    count=2+np.arange(96,dtype="<i8")%3
    layers=np.zeros((96,4,SIDE,SIDE),np.uint8)
    loop=np.zeros((96,4),bool)
    for i,n in enumerate(count):
        for j,q in enumerate(r.sample(range(4),int(n))):
            x,y=12+(q%2)*24+r.randint(-1,1),12+(q//2)*24+r.randint(-1,1)
            style=kind if kind!="mixed" else ("curve" if j==0 else r.choice(("open","box","curve")))
            for u,v in shape(r,style,x,y):
                layers[i,j,v,u]=1
            loop[i,j]=style in ("box","curve")
    starts=np.array([(r.randrange(48),r.randrange(48)) for _ in range(48)]*2,dtype="<i8")
    targets=layers.max(1)
    h=hashlib.blake2b(digest_size=16)
    for v in [targets.astype("<f4"),starts,layers,count,loop]:
        h.update(v.tobytes())
    return targets,starts,h.hexdigest()


def refine(img,side=4):
    """Means first, followed by raw mixed tiles. Count transmitted values."""
    if img.shape!=(48,48) or not np.all((img==0)|(img==1)):
        raise ValueError("Expected a clean 48 by 48 binary picture")
    cells=48//side
    tiles=img.reshape(cells,side,cells,side).transpose(0,2,1,3)
    level=tiles.mean(axis=(2,3))
    select=(level>0)&(level<1)
    coarse=np.broadcast_to((level>.5)[:,:,None,None],tiles.shape).copy()
    restored=coarse.copy()
    restored[select]=tiles[select]
    def restore(t):
        return t.transpose(0,2,1,3).reshape(48,48)
    return restore(restored),level.size+int(select.sum())*side**2,restore(coarse),int(select.sum())


def neighbours(i):
    y,x=divmod(i,SIDE)
    return tuple(i+dx+SIDE*dy if 0<=x+dx<SIDE and 0<=y+dy<SIDE else -1 for dx,dy in DIRECTIONS)


ADJ=[neighbours(i) for i in range(SIDE*SIDE)]


def backtrack(fresh,wet,around):
    # Shortest wet path, retaining the original 24-step cutoff.
    dist={w:1 for w in wet if any(p in fresh for p in ADJ[w])}
    q=deque(dist)
    while q:
        w=q.popleft()
        if dist[w]<24:
            for p in ADJ[w]:
                if p in wet and p not in dist:
                    dist[p]=dist[w]+1
                    q.append(p)
    return min(((dist[p],idx) for idx,p in enumerate(around) if p in dist),default=None)


def flat(img,xy):
    """Sparse replay of the fixed, untrained R3FIELDR comparator."""
    fresh=set(map(int,np.flatnonzero(img)))
    wet=set()
    x,y=map(int,xy)
    cur=first=y*SIDE+x
    down=False
    out=[]
    for _ in range(384):
        near=ADJ[cur]
        if down:
            action=next((i for i,p in enumerate(near) if p in fresh),None)
            if action is None:
                assisted=backtrack(fresh,wet,near) if fresh else None
                action=(assisted[1] if assisted is not None else
                        near.index(first) if first in near else 9)
        elif not fresh:
            break
        else:
            gy,gx=divmod(min(fresh),SIDE)
            y,x=divmod(cur,SIDE)
            vec=((gx>x)-(gx<x),(gy>y)-(gy<y))
            action=DIRECTIONS.index(vec) if vec!=(0,0) else 8
        out.append(str(action))
        if action<8:
            cur=near[action]
            assert cur>=0
        elif action==8:
            down=True
            first=cur
        else:
            down=False
        if down:
            wet.add(cur)
            fresh.discard(cur)
    return "".join(out).ljust(384,"x")


def appearance_map(values,cursor_xy):
    """Isolated local contrast in either direction. Never permits a click."""
    a=np.asarray(values,float)
    assert a.shape==(32,32)
    v=np.pad(a,2,mode="reflect")
    dif=np.stack([a-v[:-4,2:-2],a-v[4:,2:-2],a-v[2:-2,:-4],a-v[2:-2,4:]])
    local=np.maximum(0,np.maximum(dif.min(0),(-dif).min(0)))
    x,y=cursor_xy
    yy,xx=np.indices(a.shape)*4+1.5
    local[(xx-x)**2+(yy-y)**2<8**2]=0
    return local


def gaze_test(emit,seed=40271):
    """One optional patch, 1,000 stationary pairs per setting."""
    rng=np.random.default_rng(seed)
    stats={k:[] for k in ("grey","inverted","low_contrast","distractors")}
    for _ in range(1000):
        windows=[]
        for _ in range(int(rng.integers(2,6))):
            x,y=rng.integers(0,112,2)
            w,h=rng.integers(16,61,2)
            windows.append((x,y,w,h,rng.random()))
        cursor=rng.uniform(2,125,2)
        cx,cy=np.rint(cursor).astype(int)
        while True:
            tx,ty=rng.integers(1,123,2)
            if np.linalg.norm(cursor-[tx+1.5,ty+1.5])>=24:
                break
        decoys=[]
        while len(decoys)<6:
            qx,qy=rng.integers(1,123,2)
            if abs(qx-tx)>=6 or abs(qy-ty)>=6:
                decoys.append((qx,qy))
        for mode,records in stats.items():
            dark=mode=="inverted"
            base=np.full((128,128),.12 if dark else .5)
            for x,y,w,h,u in windows:
                base[y:y+h,x:x+w]=.02+.38*u if dark else .2+.6*u
            if mode=="distractors":
                for x,y in decoys:
                    base[y:y+4,x:x+4]=.05
            base[cy-1:cy+2,cx-1:cx+2]=.95
            frame=base.copy()
            place=frame[ty:ty+4,tx:tx+4]
            if mode=="low_contrast":
                place-=.07
            else:
                place[:]=.8 if dark else .05
            def pool(f):
                return f.reshape(32,4,32,4).mean((1,3))
            score=appearance_map(pool(frame),cursor)
            y,x=np.unravel_index(np.argmax(score),score.shape)
            covered=bool(4*x-6<=tx and tx+3<=4*x+9 and 4*y-6<=ty and ty+3<=4*y+9)
            records.append((covered,score[y,x],appearance_map(pool(base),cursor).max()))
    for mode,records in stats.items():
        data=np.array(records)
        emit("gaze",mode,"n_pairs",len(records))
        for t in (.01,.02,.04,.08,.16):
            name=f"{mode}_threshold_{t:.2f}"
            watch=data[:,1]>=t
            emit("gaze",name,"gated_crop_contains_target_pct",100*(data[:,0]*watch).mean())
            emit("gaze",name,"inspect_target_scene_pct",100*watch.mean())
            emit("gaze",name,"inspect_twin_without_target_pct",100*(data[:,2]>=t).mean())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv",type=Path)
    parser.add_argument("--archive",type=Path)
    args=parser.parse_args()
    archive=json.loads(args.archive.read_text())["panels"] if args.archive else None
    rows=[]
    def emit(task,test,metric,value):
        rows.append((task,test,metric,round(float(value),7)))
    pairing_test(emit)
    gaze_test(emit)
    all_stats=[]
    seen=set()
    for salt,kind in itertools.product((656357,894067),STYLES):
        key=f"{salt}_{kind}"
        imgs,starts,proof=deck(salt,kind)
        assert proof==REFERENCE[key][0], (key,proof)
        tapes=[]
        summary=[]
        for img,xy in zip(imgs,starts,strict=True):
            recon,n,coarse,mixed=refine(img)
            assert np.array_equal(img,recon)
            windows=np.lib.stride_tricks.sliding_window_view(np.pad(img,1),(3,3))
            codes=windows.reshape(-1,9)@(1<<np.arange(9))
            uniq=np.unique(codes)
            seen.update(uniq.tolist())
            summary.append([n,mixed,len(uniq),int(img.sum()),int((coarse & img).sum()),
                            refine(img,2)[1],refine(img,8)[1]])
            tapes.append(flat(recon,xy))
        code=hashlib.sha256("".join(tapes).encode("ascii")).hexdigest()
        assert code==REFERENCE[key][1],(key,code,REFERENCE[key][1])
        if archive is not None:
            assert proof==archive[key+"_flat"]["proof"] and tapes==archive[key+"_flat"]["actions"]
        emit("replay",key,"matching_flat_tapes",len(tapes))
        all_stats.extend(summary)
        print(key,"input + 96 flat tapes verified")
        for j,title in [(0,"mean_scalars_4x4"),(2,"mean_distinct_patches"),(3,"mean_ink_pixels")]:
            emit("tiles",key,title,np.mean(np.array(summary)[:,j]))
    a=np.array(all_stats)
    emit("tiles","all","pictures",len(a))
    for j,side in [(5,2),(0,4),(6,8)]:
        emit("tiles","all",f"mean_scalars_{side}x{side}",a[:,j].mean())
        emit("tiles","all",f"percent_of_dense_{side}x{side}",100*a[:,j].mean()/2304)
    emit("tiles","all","mean_mixed_tiles_4x4",a[:,1].mean())
    emit("tiles","all","maximum_mixed_tiles_4x4",a[:,1].max())
    emit("tiles","all","mean_distinct_3x3",a[:,2].mean())
    emit("tiles","all","unique_3x3_union",len(seen))
    emit("tiles","all","mean_ink_pixels",a[:,3].mean())
    emit("tiles","all","coarse_threshold_ink_recall_pct",100*a[:,4].sum()/a[:,3].sum())
    checker=np.indices((48,48)).sum(0)%2
    assert np.array_equal(refine(checker)[0],checker)
    emit("tiles","checkerboard","scalars_4x4",refine(checker)[1])
    for row in rows:
        if row[1] not in REFERENCE:
            print(*row)
    if args.csv:
        args.csv.parent.mkdir(exist_ok=True,parents=True)
        with args.csv.open("w",newline="",encoding="utf-8") as f:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(["experiment","condition","metric","value"])
            w.writerows(rows)


if __name__=="__main__":
    main()
