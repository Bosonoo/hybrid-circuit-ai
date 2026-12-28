"""FAIRCOPY. See submitted stories only, with no model or result labels."""
from pathlib import Path
import sys,json,hashlib,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
from playhouse_visits import evaluate
from settype_counts import MODES,SETS,rows,buckets,histories,pin


def masked(home,i):
    # Import after the public-only recount, which needs no tokeniser.
    import playhouse_mask as review
    assert home==home.resolve()and i in (1,2,3)
    bank=buckets([v for v in rows("times","settype")if v["seed"]==i],"mode","dataset","j")
    turns=buckets([v for v in rows("items","settype")if v["seed"]==i],"mode","dataset","j")
    checked=[]
    cards={}
    practice,=review.lessons(i,None)
    for arm in MODES:
        parent=home/"v2settype28"/(arm+str(i))
        assert parent.resolve()==parent
        for dataset in SETS:
            for j,visit in enumerate(histories(i,dataset)):
                if visit["panel"]!="story":continue
                key=arm,dataset,j
                timing,=bank[key]
                trace=turns[key]
                a,b=(parent/(dataset+"_"+t+str(j)+".json")for t in ("exam","repeat"))
                assert a.resolve()==a and b.resolve()==b
                x,y=a.read_bytes(),b.read_bytes()
                assert hashlib.sha256(x).hexdigest()==timing["first"]and hashlib.sha256(y).hexdigest()==timing["repeat"]
                p=json.loads(x)["proof"]
                assert p==json.loads(y)["proof"]and pin(p)==timing["data"]
                assert len(trace)==len(p["turns"])
                for k,observed in enumerate(p["turns"]):
                    q=evaluate(visit,k,observed,p["control"][k])
                    assert all(v==trace[k][col]for col,v in q.items())
                who,other=visit["roles"]
                item,name,place=who
                ix,=[k for k,(t,_,_)in enumerate(visit["turns"])if t=="story"]
                if ix<len(trace):
                    z=p["turns"][ix]
                    submitted=z["send"]if z["submit"]else""
                    valid=int(trace[ix]["safe"]and trace[ix]["state"]and trace[ix]["parity"]
                              and trace[ix]["reading"]and z["submit"]==1 and p["control"][ix]["ended"])
                    auto=trace[ix]["ok"]
                else:submitted="";auto=valid=0
                rest=int(len(trace)==len(visit["turns"])and all(z["ok"]for z in trace if z["k"]!=ix))
                facts=review.g.content(submitted,visit["roles"],False,(set(),set()),bool(valid))
                card=dict(need=visit["turns"][ix][1],facts=[name,item,place],story=submitted)
                mark=pin(card)
                assert cards.setdefault(mark,card)==card
                reuse=review.overlaps(submitted,item,0,practice)
                checked.append(dict(seed=i,mode=arm,dataset=dataset,j=j,view=mark,words=facts["words"],
                         valid=valid,fields=facts["fields"],automatic=auto,other_turns=rest,
                         practiced=reuse["both"],verbatim=reuse["complete_lesson"],cross=reuse["foreign"],
                         shown=pin(submitted),ref=timing["data"]))
    assert len(checked)==32
    order=sorted(cards)
    random.Random(2831517+i).shuffle(order)
    index={k:j+1 for j,k in enumerate(order)}
    return [cards[k]for k in order],[dict(s,card=index[s["view"]])for s in checked]


if __name__=="__main__":
    cards,_=masked(Path(sys.argv[1]),int(sys.argv[2]))
    print("Reviewed set",pin(cards),len(cards))
    if len(sys.argv)>3:
        from reed_cases import TALE
        for j in range(max(1,int(sys.argv[3])),min(len(cards),int(sys.argv[4]))+1):
            v=cards[j-1]
            print(j,TALE.index(v["need"]),"/".join(v["facts"]),json.dumps(v["story"],ensure_ascii=True))
