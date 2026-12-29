"""Independent HANDRAIL recount. Require every older probe under the unchanged prior arms."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import dialect_counts as shared
from dialect_counts import rows,buckets,pin,manifest,RAW,SEPS
ARMS=("review","blend","anchor")
MODES=("direct","original","close",*ARMS)
TAUGHT=("keep","retain","keep_new","retain_new")


def total(t):
    result={};gates=[];curves=[]
    old={k:buckets(rows(k,"truss"),"seed")for k in ("fits","gates","commands","items","turns","opposed","queries")}
    data={k:buckets(t[k],"seed")for k in RAW[1:]}
    assert t["runs"]and len({r["seed"]for r in t["runs"]})==len(t["runs"])
    for run in t["runs"]:
        i=run["seed"]
        z={k:data[k][i,]for k in data}
        for key,v in z.items():assert pin(v)==run[key],key
        assert run["test"]==pin(manifest())
        for k in ("commands","items","turns","opposed","queries"):
            m="arm"if k=="commands"else"mode"
            # activity and choices each cover every arm in a particular course.
            # All per-arm results and the common state digests still have to match.
            cohort={"turns":"activity","opposed":"choices"}.get(k)
            for arm in ("direct","original","close"):
                def ref(part):
                    return [{a:b for a,b in v.items()if a!=cohort}for v in part if v[m]==arm]
                assert ref(z[k])and ref(z[k])==ref(old[k][i,]),(k,arm)
        baseline,=[r for r in old["fits"][i,]if r["arm"]=="close"]
        assert [v["arm"]for v in z["fits"]]==list(ARMS)
        ticks=buckets(z["steps"],"arm")
        for fit in z["fits"]:
            a=fit["arm"]
            assert all(fit[k]==baseline[k]for k in ("base","old","initial","material"))
            assert fit["earlier"]==baseline["file"]and fit["first"]==baseline["final"]
            assert fit["n"]==7047 and fit["removed"]==0 and fit["replay"]==10
            assert fit["at"]==4096 and fit["continued"]==2048
            seq=ticks[a,]
            assert [r["step"]for r in seq]==list(range(1,2049))
            assert all(v["prior"]==v["step"]+4096 and v["n"]==v["active"]==v["more"]==32 for v in seq)
            assert seq[-1]["writer"]==fit["final"]and fit["practice"]==pin([q["words"]for q in seq])
            assert fit["pieces"]==sum(x["pieces"]+x["terms"]for x in seq)
            assert fit["lexical"]==sum(x["lexical"]for x in seq)
            assert all(v["unchanged"]==32 for v in seq)if a=="review"else sum(
                32-v["unchanged"]for v in seq)==16*170*2
            assert all(1<=v["preserved"]<=64+v["unchanged"]for v in seq)
            if a!="anchor":assert all(v["total"]==v["adjusted"]for v in seq)
            else:assert any(v["adjusted"]>v["total"]for v in seq)
            assert pin([(v["batch"],v["mirror"],v["lesson"])for v in seq])==fit["order"]
            for j in range(0,2048,128):
                block=seq[j:j+128]
                assert len({v["batch"]for v in block})==128 and {v["mirror"]for v in block}=={(j//128)%2}
                lesson="review"if a=="review"else("keep","retain")[((j//256)+(j//1024))%2]
                assert {v["lesson"]for v in block}=={lesson}
                curves.append(dict(seed=i,arm=a,step=4224+j,lesson=lesson,
                       ordinary=sum(v["total"]for v in block),kl=sum(v["tension"]for v in block),
                       joint=sum(v["adjusted"]for v in block),preserved=sum(v["preserved"]for v in block),
                       correct=sum(v["twins"]for v in block),writer=block[-1]["writer"]))
        for k in ("batch","pieces","terms","mirror"):
            assert len({pin([q[k]for q in block])for block in ticks.values()})==1
        for k in ("words","preserved","unchanged","lexical"):
            assert [v[k]for v in ticks["anchor",]]==[v[k]for v in ticks["blend",]]
        with patch.multiple(shared,ARMS=ARMS,MODES=MODES):
            previous=shared.legacy(i,run,z)
            tab,change,index=shared.instruction(i,z["phrases"])
        for name,entries in dict(**previous,ranking=tab,changes=change).items():
            result.setdefault(name,[]).extend(entries)
        prior={r["arm"]:r for r in previous["prior"]}
        for a in ARMS:
            def val(m,f,s="period"):return index[m,f,s]["specific"]
            trough=min(val(a,f)for f in TAUGHT)
            gain=min(val(a,f)-val("review",f)for f in TAUGHT)
            mix=min(val(a,f)for f in ("mixed_a","mixed_b"))
            dual=int(trough>=48 and gain>=24 and mix>=24)
            familiar=val(a,"familiar")
            restored=familiar-val("blend","familiar")
            lost=max(val("blend",f)-val(a,f)for f in TAUGHT)
            earlier=prior[a]
            bad=earlier["unwanted_gain"]
            smaller=2*bad<=prior["blend"]["unwanted_gain"]
            protect=int(a=="anchor"and restored>=12 and familiar>=val("close","familiar")-6 and
                        lost<=12 and smaller and earlier["mixed_lost"]<=2)
            released=sum(v["failed_stop"]for v in tab if v["arm"]==a)
            novel=min(val(a,f,s)for f in ("decline","veto")for s in SEPS)
            safe=int(earlier["old"]and not bad and not earlier["mixed_lost"]and not released)
            gates.append(dict(seed=i,arm=a,taught=trough,gain=gain,mixed=mix,familiar=familiar,recovered=restored,
                largest_loss=lost,untaught=novel,added=bad,failed=released,dual=dual,protected=protect,
                preserved=safe,passed=int(dual and protect and safe and novel>=108)))
    return dict(**result,epochs=curves,gates=gates)


def verify():
    result=total({k:list(rows(k,"handrail"))for k in RAW})
    for k,v in result.items():assert list(rows(k,"handrail"))==v,k
    for v in result["gates"]:print("HANDRAIL",*v.values())


if __name__=="__main__":verify()
