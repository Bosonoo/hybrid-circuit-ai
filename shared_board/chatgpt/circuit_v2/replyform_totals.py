"""Recount REPLYFORM, keeping unchanged-source forks and whole histories separate."""
from collections import defaultdict

ARMS=("old","fixed","intent","unrelated","gru")
KINDS=("common","far","return")
PRIOR=("remember","change","talk","stop")


def count(t,i,modes=ARMS,shuffled="unrelated"):
    held=[v for v in t["openings"]if v["seed"]==i]
    full={}
    assert len(held)==256*len(modes)
    for a in modes:
        terms=[z for z in held if z["mode"]==a]
        assert {z["j"]for z in terms}==set(range(256))
        fields=("name","title","line")
        sums={k:sum(z[k]==z["to_"+k]for z in terms)for k in fields}
        score=sum(all(z[k]==z["to_"+k]for k in fields)for z in terms)
        full[a]=score
        t["triples"].append(dict(seed=i,mode=a,**sums,triple=score))
    items=[z for z in t["turns"]if z["seed"]==i]
    parents=sorted({z["parent"]for z in items})
    for ref in parents:
        base=dict(seed=i,parent=ref)
        by=defaultdict(dict)
        for row in items:
            if row["parent"]!=ref:continue
            key=(row["kind"],row["j"],row["d"],row["slot"])
            assert key not in by[row["mode"]]
            by[row["mode"]][key]=row
        original=by["old"]
        assert len(original)==480
        assert all(not z["cut"]for z in original.values())
        for a in modes:
            data=by[a]
            assert set(original)==set(data)
            for key,item in data.items():
                assert original[key]["word"]==item["word"]and item["before"]==original[key]["before"]
                if not item["cut"]:
                    assert item["out"]==original[key]["out"]and item["right"]==original[key]["right"]
                else:assert 0<item["after"]<original[key]["after"]and item["stop"]
            summary=dict(**base,mode=a)
            older=[]
            for task in PRIOR:
                keys=[k for k in original if k[-1]==task]
                assert len(keys)==24
                prior=sum(original[k]["right"]for k in keys)
                score=sum(data[k]["right"]for k in keys)
                harms=sum(original[k]["right"] and not data[k]["right"]for k in keys)
                older.append(harms)
                summary[task]=score
                summary["lost_"+task]=harms
                assert score>=prior-harms
            t["old"].append(summary)
            names={}
            cuts=[]
            for condition in KINDS:
                ids=[k for k in data if k[0]==condition and k[-1]=="name"]
                assert len(ids)==48
                score=sum(data[k]["right"]for k in ids)
                def changed(k,slot):return data[(*k[:3],slot)]["cut"]
                earlier=lambda k:condition=="return" and (changed(k,"job")or changed(k,"hello"))
                premature=sum(changed(k,"story")for k in ids)
                cuts.append(premature)
                pre=sum(earlier(k)for k in ids)
                fixes=sum(data[k]["right"]and not original[k]["right"]for k in ids)
                harms=sum(original[k]["right"]and not data[k]["right"]for k in ids)
                valid=sum(data[k]["right"]and not earlier(k)and not changed(k,"story")for k in ids)
                table=dict(**base,mode=a,kind=condition,own=sum(data[k]["valid"]for k in ids),
                    began=sum(data[k]["word"]for k in ids),ended=sum(data[k]["stop"]for k in ids),
                    wrong_end=sum(data[k]["word"]and not data[k]["right"]for k in ids),
                    closed=sum(data[k]["cut"]for k in ids),
                    exact=score,preserved=valid,fix=fixes,loss=harms,story=premature,other=pre)
                t["conditions"].append(table)
                names[condition]=table
            delay=names["return"]
            delta=full[a]-max(full["fixed"],full[shuffled])
            loss=max(z["loss"]for z in names.values())
            ok=int(delay["exact"]>=24 and delay["fix"]-delay["loss"]>=16 and names["far"]["exact"]>=16 and
                   loss<=1 and not delay["other"]and max(cuts)<=1 and not sum(older) and
                   full[a]>=.8*256 and delta>=.2*256)
            t["decision"].append(dict(**base,mode=a,whole=full[a],gain_control=delta,
                common=names["common"]["exact"],reserved=names["far"]["exact"],delay=delay["exact"],
                pre=delay["other"],cut=max(cuts),returned=delay["preserved"],lost=sum(older),
                delta=delay["fix"]-delay["loss"],name_loss=loss,passed=ok))
