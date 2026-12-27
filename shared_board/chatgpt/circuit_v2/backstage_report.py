"""BACKSTAGE. Score free answers against each writer's own emitted text."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import backstage_counts as count
import backstage_run as test
from backstage_cases import DRAFTS,PHASES,pin,QUESTIONS
from brocade_report import answer
from brocade_verify import Lexicon
from report import output
from backstage_run import rows,read,sha,LIMIT


def sampled(record,k,lex):
    # Unlike ordinary greedy output, a legal random sample can differ from the
    # legal maximum. Count raw restricted maxima and actual pieces separately.
    ids=record["tape"]["ids"][k]
    raw=record["attempt"][k]
    best=record["best_legal"][k]
    routes=record["routes"][k]
    n=sum(x>=0 for x in ids)
    assert all(len(u)==len(ids) and u[n:]==[-1]*(len(u)-n)for u in (ids,raw,best,routes))
    assert 1<=n<=LIMIT and 3 not in ids[:n-1]
    assert n==LIMIT or ids[n-1]==3
    assert all(0<=x<4096 and 0<=y<4096 and 0<=z<4096 and lex.legal[y]and lex.legal[z]and
               (x==z or not lex.legal[x])for x,y,z in zip(raw[:n],ids[:n],best[:n],strict=True))
    assert ids[64:]==best[64:]
    blocked=sum(a!=b for a,b in zip(best[:n],raw[:n],strict=True))
    changed=sum(a!=b for a,b in zip(best[:n],ids[:n],strict=True))
    assert blocked==record["tape"]["bad"][k]
    done=ids[n-1]==3
    pieces=ids[:n-int(done)]
    assert all(x>=8 for x in pieces)
    return (lex.decode(pieces),pieces,done,raw[:n],routes[:n],blocked),changed


def collect(home,i):
    root=test.folder(home,i)
    x,y=[read(root/(q+".json"))for q in ("exam","repeat")]
    p=x["proof"]
    assert p==y["proof"]and pin(p)==x["stamp"]==y["stamp"]
    assert p["source"]==test.scripts()and p["limit"]==LIMIT and p["seed"]==i
    assert p["probes"]==pin(QUESTIONS)
    ref,mark=test.original(home,i)
    assert mark["model"]==p["model"]and mark["exam"]==p["base"]
    table=[q for q in rows("answers","playhouse")if q["seed"]==i and q["arm"]==test.ARM]
    lex=Lexicon(home,i)
    result=[]
    for j in range(48):
        k=j%12
        block=p["results"][str(j-k)]
        base=ref["records"][str(j-k)]["both"]
        t=block["trials"]
        assert block["origin"]==base["origin"]and set(t)==set(PHASES)
        assert t["greedy"]["story"]==base["branches"]["story"]["log"]
        assert t["greedy"]["mark"]==base["branches"]["story"]["end"]
        assert t["greedy"]["bank"]==t["draw"]["bank"]
        def get(row):return answer(row,k,lex,LIMIT)
        opening=[get(v)for v in base["opening"]]
        faulty=sum(z[5]for z in opening)+int(opening[0][3][0]!=3)
        before={a:get(t["initial"][a])for a in ("now","thanks","later")}
        for a in DRAFTS:
            u=t[a]
            if a=="draw":draft,changes=sampled(u["story"],k,lex)
            else:draft,changes=get(u["story"]),0
            following={key:get(u[key])for key in (*QUESTIONS,"later")}
            row=count.judge(i,j,a,table[j],draft,following,before,changes,faulty)
            row.update(start=base["origin"],state=u["mark"],memory=u["bank"],
                       evidence=pin([draft,following,before]))
            result.append(row)
    return dict(seed=i,author=p["model"],exam=p["base"],questions=pin(QUESTIONS),source=pin(p["source"]),
                trials=pin(result),first=pin(p),repeat=sha(root/"repeat.json"),ticks=p["ticks"],
                ms=round(1000*x["seconds"]),again_ms=round(1000*y["seconds"]),peak=max(x["peak"],y["peak"]),
                warm=max(x["warm"],y["warm"])),result


def publish(home):
    runs=[];trials=[]
    for i in (1,2,3):
        if not (test.folder(home,i)/"repeat.json").is_file():continue
        t,items=collect(home,i)
        runs.append(t)
        trials+=items
    for k,v in dict(runs=runs,items=trials,**count.total(runs,trials)).items():
        for j in range(0,len(v),96):output(f"backstage_{k}_{j//96+1:03d}.csv",v[j:j+96])
    count.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    publish(Path(sys.argv[1]))
