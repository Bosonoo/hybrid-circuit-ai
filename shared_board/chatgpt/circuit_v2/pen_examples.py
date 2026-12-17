"""Read-only audit of the first available traces. Never imported into the policy."""
from pathlib import Path
import argparse
import json
import os
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import wave_school as school


def trail(row):
    pos=np.array([row["start"],*row["positions"]],dtype=np.float32)
    ink=set()
    by_tick=[]
    stop=row["up"][-1]+1
    for i in range(stop):
        if row["levels"][i]:
            p,q=pos[i:i+2]
            for frac in np.arange(13,dtype=np.float32)/12:
                point=tuple(int(x) for x in np.rint(p+frac*(q-p)))
                if point not in ink:
                    by_tick.append([i,*point])
                    ink.add(point)
    stored={(x,y) for y,x in row["pen"]}
    assert stored==ink and len(ink)==row["pixels"],(row["index"],stored^ink)
    # Anchor is the actual free-hand cursor at frame zero. No unit change.
    j=school.NAMES.index(row["shape"])
    k=school.WIDTHS.index(row["size"])
    outline=school.reference(j,k)+pos[0]
    error=float(np.linalg.norm(outline[-1]-pos[stop]))
    assert abs(error-row["end_error"])<1.e-4
    xy=np.asarray(sorted(ink))
    distances=np.linalg.norm(xy[:,None,:]-outline[None,:,:],axis=-1)
    for r,suffix in ((1,"1"),(3,"")):
        assert np.isclose((distances.min(0)<=r).mean(),row["coverage"+suffix])
        assert np.isclose((distances.min(1)>r).mean(),row["stray"+suffix])
    return dict(index=row["index"],shape=row["shape"],size=row["size"],height=school.SIZES[k],
                colour=row["visit"]["after"],previous=row["visit"]["before"],prompt=row["reading"]["heard"],
                passed=row["complete"],miss=row["miss"],coverage=round(100*row["coverage"],1),
                fine=round(100*row["coverage1"],1),error=round(error,3),ink=by_tick,up=stop-1,
                down=row["down"],path=outline.round(3).tolist(),
                pen=pos[1:stop+1].astype(float).round(3).tolist())


def read(root,origin):
    result={}
    hashes=[]
    for arm in ("parent1","base1","base2","base3"):
        name="v2cardr"+arm
        panel=json.loads((root/name/f"postcard_{origin}.json").read_bytes())
        rows=panel["rows"]
        hashes.append(panel["layout"])
        result[arm]={str(i):trail(rows[i]) for i in (*range(8),*range(32,40))}
        assert len({r["shape"] for r in result[arm].values()})==8
    assert all(x==hashes[0] for x in hashes)
    for key in result["base1"]:
        assert len({(a[key]["shape"],a[key]["colour"],a[key]["prompt"]) for a in result.values()})==1
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--origin",type=int,default=12110107,choices=[12110107,12130109])
    cli.add_argument("--json",action="store_true")
    args=cli.parse_args()
    data=read(Path(os.environ["CIRCUIT_V2_HOME"]),args.origin)
    if args.json:
        print(json.dumps(data,separators=(",",":"),allow_nan=False))
    else:
        for key,rows in data.items():
            print(key,len(rows),"pixel tapes, endpoints and overlap measures reproduced",
                  "release failures",[(i,r["shape"],r["error"]) for i,r in rows.items() if r["miss"]])
