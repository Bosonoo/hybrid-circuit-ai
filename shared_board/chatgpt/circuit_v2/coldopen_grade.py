"""COLDOPEN. Verify the original replay and the independent assignment before releasing a count."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from coldopen_deck import verify,sha,pin,GROUPS
from coldopen_counts import verify as recount,codes,total,ARMS,rows,RATINGS
from report import output


def grade(home,i,group):
    assert GROUPS==ARMS and (group,i)in RATINGS
    # Each group gets its own pack. Do not re-export old data on a later read.
    index=list(rows("index","coldopen"))
    items=list(rows("items","coldopen"))
    cards,records,stamp=verify(home,i,group)
    ratings=codes(group,i)
    assert stamp==RATINGS[group,i][0]and len(cards)+1==len(ratings)
    n=sum(x["present"]+x["long"]for x in records)
    fresh=dict(bundle=group,seed=i,n=len(records),shown=n,unique=len(cards),copies=n-len(cards),
               deck=stamp,items=pin(records),marks=pin(ratings),script=sha(Path(__file__).with_name("coldopen_deck.py")))
    matches=[r for r in index if (r["bundle"],r["seed"])==(group,i)]
    if matches:
        assert matches==[fresh]
        assert [r for r in items if (r["bundle"],r["seed"])==(group,i)]==records
    else:
        index.append(fresh)
        items.extend(records)
    export=dict(index=index,items=items,**total(index,items))
    for k,d in export.items():
        for off in range(0,len(d),480):output(f"coldopen_{k}_{1+off//480:03d}.csv",d[off:off+480])
        assert d==list(rows(k,"coldopen")),k
    recount()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    grade(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
