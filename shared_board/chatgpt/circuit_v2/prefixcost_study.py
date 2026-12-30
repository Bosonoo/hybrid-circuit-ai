"""PREFIXCOST. Solve and replay the exploratory prefix-budget comparisons.

Python and NumPy only. Print the time for the checks. Use --write only for
initial export, then run in the opposite order without --write.
"""
from pathlib import Path
import argparse
import shutil
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prefixcost_support as sg
import prefixcost_price as price
import freedonor_core as opt
import freedonor_verify as read
import factortable_layout as io

SIZE = 23
CUT = 224
NODES = 3200
PINC = 'd672639995bb61026e1bb9613c7d81ee0ada56c0f6812b4755317b1ca6dfc59b'


def exact(a, x, y, singles, forbidden):
    """For edges outside the support, delete the option at each endpoint.
    For a prohibited combination give that matrix entry cost 530. Every
    feasible answer costs at most 300, and a perfect matching is feasible.
    """
    z = np.array(a, dtype=np.int32)
    if forbidden:
        z[tuple(zip(*forbidden))] = SIZE*SIZE+1
    left,right = [[np.array([j for j in d if j in singles]) for d in u] for u in (x,y)]
    assert all(len(v) for v in left+right)
    opt.tighten(z,left,right)
    tables, graph = opt.factors(z,left,right)
    seq = opt.order(graph,list(map(len,left+right)))
    assert seq is not None
    val,k,l = opt.bucket(z,left,right,tables,seq)
    assert val <= SIZE*SIZE and opt.value(a,k,l)==val
    assert all((s,t) not in forbidden for s in k for t in l)
    return val,k,l


def make(h, b):
    p,r,e,x,y = read.inputs(h)
    m = list(e)
    assert all(e[cell]==i for i,cell in enumerate(m))
    assert sorted({(i,j) for i,j,_ in p+r} | set(m)) == [
        (i,j) for i in range(SIZE) for j in range(SIZE)]
    q = np.array(b,dtype=int)
    a = np.zeros(q.shape,dtype=np.int32)
    for i,j,z in p:
        u = np.ix_(x[i],y[j])
        a[u] = q[u]==z
    return p,r,e,m,x,y,a


def calculate(h, b, earlier, graph, tick, limit=NODES):
    p,r,e,m,x,y,a = make(h,b)
    head = dict(table=h[0],seed=h[1])
    v, ban, meta = graph
    def witness(mode, low, got, u, w, nodes=0, proof=""):
        count = sg.score(p,r,m,b,u,w,ban if mode=="pair" else None)
        how,wp,wr = count
        assert wp==opt.value(a,u,w) and wr <= 16
        assert 0 <= low <= got
        if mode=="budget":
            assert wp <= CUT and how==got
        else:
            assert got==wp
        missing = sum((i,j) in ban or i not in v or j not in v
                      for i0,j0,_ in p+r for i,j in [(u[i0],w[j0])])
        return dict(**head, mode=mode, low=low, high=got, uncertified=got-low,
            w_p=wp,w_r=wr,prefixes=how,unsupported=len((set(u)|set(w))-v),
            unseen_pairs=missing,rows=io.code([m[i][1] for i in u]),
            cols=io.code([m[i][0] for i in w]),nodes=nodes,proof=proof)

    results = []
    first = int(earlier["low"])
    assert first==int(earlier["high"])
    if first<=CUT:
        xm = [e[i,c] for i,c in enumerate(read.unpack(earlier["rows"]))]
        ym = [e[c,i] for i,c in enumerate(read.unpack(earlier["cols"]))]
        low,best,nodes,proof = price.search(a,x,y,CUT,(xm,ym),limit,96,tick=tick)
        d,value,l,q = best
        assert value<=CUT and value==opt.value(a,l,q)
        results.append(witness("budget",SIZE+max(1,low),SIZE+d,l,q,nodes,proof))

    last = first
    for label,off in (("edge",set()),("pair",ban)):
        score,l,q = exact(a,x,y,v,off)
        assert score>=last
        last = score
        results.append(witness(label,score,score,l,q))
    return results


def main():
    opts=argparse.ArgumentParser(description=__doc__)
    opts.add_argument("--write",action="store_true")
    opts.add_argument("--reverse",action="store_true")
    opts.add_argument("--elapsed",type=float,default=0)
    args=opts.parse_args()
    assert __debug__ and args.elapsed>=0 and not (args.write and args.reverse)
    t=time.monotonic()

    def tick():
        use = time.monotonic()-t
        assert use+args.elapsed < 3*3600
        assert shutil.disk_usage(HERE).free > 17*2**30
        return round(use,3)

    tick()
    assert io.pin("free_extrema")==PINC
    def main_key(k):
        return k[2:]==('permute','8000','physical')
    original = {read.key(z):z for z in io.load('free_extrema')
                if main_key(read.key(z)) and z['panel']=='p' and z['side']=='min'}
    grid = {h:b for h,b in read.grids() if main_key(h)}
    assert len(original)==len(grid)==9
    results,summary={},{}
    graph={}
    for h in sorted(grid,reverse=args.reverse):
        m = list(read.inputs(h)[2])
        if h[0] not in graph:
            graph[h[0]]=sg.filters(SIZE,m,True)
            summary[h[0]]=dict(table=h[0],**graph[h[0]][2])
        out=calculate(h,grid[h],original[h],graph[h[0]],tick)
        results[h]=out
        print(h[:2],[(v['mode'],v['low'],v['high'],v['w_p'],v['prefixes'],
              v['nodes']) for v in out],tick(),flush=True)
    rows=[q for h in sorted(grid) for q in results[h]]
    assert len(rows)==23 and len(summary)==3
    io.save("prefix_graph",[summary[k] for k in sorted(summary)],args.write)
    io.save("prefix_budget",rows,args.write)
    print("Elapsed",tick(),flush=True)


if __name__=="__main__":
    main()
