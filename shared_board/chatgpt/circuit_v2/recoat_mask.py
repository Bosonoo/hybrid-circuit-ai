"""RECOAT. Read returned pieces in a shuffled deck without weights, arm labels or scores."""
from pathlib import Path
import hashlib,json,sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from recoat_cases import deck,pin,WRITERS,STYLES,ORDER,history
from brocade_verify import Lexicon
from brocade_counts import content
from quarry_mask import overlaps
from brocade_events import SCENES

REFERENCE=tuple((key,j)for key in sorted(SCENES)for j in range(3))


def verify(home,i):
    assert i in (1,2,3)
    checked={}
    for a in WRITERS:
        rec,=[r for r in rows("runs","recoat")if r["seed"]==i and r["arm"]==a]
        d=home/"v2recoat28"/(a+str(i))
        assert d.resolve()==d
        x=(d/"exam.json").read_bytes()
        y=(d/"repeat.json").read_bytes()
        assert rec["repeat"]==hashlib.sha256(y).hexdigest()
        p=json.loads(x)["proof"]
        assert p==json.loads(y)["proof"]and rec["exam"]==pin(p)
        assert p["model"]==rec["model"]and p["deck"]==pin(deck())and p["limit"]==128
        assert (p["seed"],p["arm"])==(i,a)
        checked[a]=p["logs"]
    return checked


def message(log,k,lex):
    seq=log["tape"]["ids"][k]
    used=[u for u in seq if u>=0]
    assert used and len(used)<=128 and seq==used+[-1]*(len(seq)-len(used))
    end=used[-1]==3
    tokens=used[:-1]if end else used
    assert all(t>=8 and lex.legal[t]for t in tokens)
    return lex.decode(tokens),tokens,int(end)


def mask(home,i):
    logs=verify(home,i)
    lex=Lexicon(home,i)
    index=buckets([z for z in rows("items","recoat")if z["seed"]==i],"arm","style","j")
    entries=[]
    catalog={}
    for a in WRITERS:
        s=logs[a]["story"]["visits"]
        for style in STYLES:
            replies=s[style]["replies"]
            for j in range(36,48):
                trial=history(j,style)
                assert trial["panel"]=="story"
                t=ORDER["story"].index("story")
                text,ids,end=message(replies[t-1],j%12,lex)
                data=index[a,style,j]
                r=data[t]
                assert r["name"]=="story"and r["piece"]==pin(ids)and r["ended"]==end
                roles=trial["roles"]
                item,name,place=roles[0]
                screen=content(text,roles,False,(set(),set()),bool(end))
                assert (screen["fields"],screen["story"])==(r["names"],r["right"])
                prompt=trial["lines"][t]
                stamp=pin([prompt,roles[0],text])
                card=dict(prompt=prompt,facts=[name,item,place],story=text)
                assert catalog.setdefault(stamp,card)==card
                used=overlaps(text,item,0,REFERENCE)
                entries.append(dict(seed=i,arm=a,style=style,j=j,stamp=stamp,piece=r["piece"],ended=end,
                      fields=r["names"],story=r["ok"],prior=int(all(v["ok"]for v in data[:t])),
                      later=int(data[-1]["ok"]),blocked=r["blocked"],**used))
    keys=sorted(catalog)
    random.Random(87714001+i).shuffle(keys)
    assert len(entries)==72
    for q in entries:q["blind"]=keys.index(q["stamp"])+1
    return [catalog[k]for k in keys],entries


if __name__=="__main__":
    view,entries=mask(Path(sys.argv[1]),int(sys.argv[2]))
    print("Reviewed set",pin(view),len(view))
    if len(sys.argv)>3:
        for j in range(int(sys.argv[3]),min(len(view),int(sys.argv[4]))+1):
            row=view[j-1]
            print(j,"/".join(row["facts"]),json.dumps(row["prompt"],ensure_ascii=True),json.dumps(row["story"],ensure_ascii=True))
