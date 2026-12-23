"""Independent arithmetic check of anonymised DRAMATURGY results."""
import sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_stagecraft_public import index

SITES=(("common",2,1),("common",10,2),("common",18,3),("novel",4,0),("novel",12,3),("novel",20,2))
ARMS=("off","learned","scrambled","exchange")
READ=("legible","physical","situation","reason","ending","original")
NUM=("verb","phrase","consequence","facts","applied","original","consistent","checked",
     "job","item","signal","twin_checked","twin_applied","twin_facts","lines","practised","spans","shared")


def recount():
    assert not sys.flags.optimize
    pull=lambda group,*cols:index("dramaturgy",group,cols)
    trials=pull("stories","author","seed","arm","form","j","change")
    scores=pull("summary","author","seed","arm","form")
    proofs=pull("seals","seed")
    assert set(proofs)=={("1",),("2",),("3",)}
    assert len({z["order"] for z in proofs.values()})==3
    assert len({z["sites"] for z in proofs.values()})==1
    done=set(k[:2]for k in scores)
    assert len(trials)==len(done)*768 and len(scores)==8*len(done)
    for who,i in sorted(done):
        for arm in ARMS:
            for form in ("common","novel"):
                k=(who,i,arm,form)
                group=scores[k]
                totals=defaultdict(int)
                for j in range(24):
                    for turn in range(4):
                        row=trials[k+(str(j),str(turn))]
                        assert len(row["content"])==64
                        o={m:int(row[m])for m in NUM}
                        assert all(o[m] in (0,1) for m in NUM[:-4])
                        assert o["applied"]==o["facts"]*o["verb"]
                        assert o["checked"]==o["consistent"]*o["verb"]
                        assert o["checked"]<=o["applied"]<=o["facts"]<=o["job"]*o["item"]*o["signal"]
                        assert o["consistent"]<=o["original"]<=o["facts"]
                        assert o["facts"]+o["twin_facts"]<=1
                        assert o["twin_checked"]<=o["twin_applied"]<=o["twin_facts"]
                        assert 0<=o["practised"]<=o["lines"] and 0<=o["shared"]<=o["spans"]
                        for m in NUM:totals[m]+=o[m]
                assert int(group["n"])==96
                assert all(int(group[m])==totals[m]for m in NUM)
    reader=pull("reader","seed","site","blind")
    delta=pull("comparisons","seed","against")
    large=sorted(i for who,i in done if who=="onceballadlarge")
    assert len(reader)==len(large)*24 and len(delta)==len(large)*3
    ok=[]
    for i in large:
        totals={}
        for site,(form,j,turn)in enumerate(SITES):
            same={}
            for b in range(4):
                line=reader[i,str(site),str(b)]
                author="onceballadlarge"
                arm=line["arm"]
                assert line["author"]==author and (line["form"],int(line["j"]),int(line["change"]))==(form,j,turn)
                item=trials[author,i,arm,form,str(j),str(turn)]
                assert line["content"]==item["content"]
                ratings=tuple(int(line[m])for m in READ)
                assert all(s in range(3)for s in ratings)
                assert same.setdefault(line["content"],ratings)==ratings
                assert (site,arm)not in totals
                totals[site,arm]=sum(ratings)
                assert int(line["total"])==sum(ratings)
        passed=True
        for ref in ("off","scrambled","exchange"):
            diffs=[totals[n,"learned"]-totals[n,ref] for n in range(6)]
            row=delta[i,ref]
            wins=sum(x>0 for x in diffs)
            assert (wins,sum(x<0 for x in diffs),diffs.count(0),sum(diffs))==tuple(
                int(row[k])for k in ("fixed","lost","same","delta"))
            if ref!="exchange":
                passed=passed and wins>=4
                for form in ("common","novel"):
                    count=lambda a:int(scores[author,i,a,form]["checked"])
                    passed=passed and 10*(count("learned")-count(ref))>=96
        ok.append(passed)
    print("Recounted",len(trials),"stories and",len(reader),"reader observations",
          "eligible",bool(len(ok)==3 and all(ok)))


if __name__=="__main__" and "--public" in sys.argv:
    recount()
