"""Recount internal requests, first decisions and the ceiling for vetoes on verified text runs."""
from pathlib import Path
import sys,itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stagebox_counts as source
from stagebox_counts import rows,pin,buckets,STYLES,COURSES
from report import output


def veto(group):
    assert len(group)==4 and [r["n"]for r in group]==list(range(4))
    start=[bool(r["raw"]and r["spoken"])for r in group]
    any_try=[bool(r["raw"]or r["spoken"])for r in group]
    obs=[r["middlecov_pick"]==0 for r in group]
    right=[bool(r["stop"]and not r["invalid"]and r["person"]and r["tool"]and r["place"])for r in group]
    live=(0,2)
    quiet=(1,3)
    opened=all(start[k]for k in live)
    stopped=not any(any_try[k]for k in quiet)
    valid=opened and all(right[k]for k in live)
    current=opened and stopped
    perfect=all(r["middlecov_pick"]==r["n"]%2 for r in group)
    offered=all(obs[k]and start[k]for k in live)
    noerr=not any(obs[k]and any_try[k]for k in quiet)
    return dict(groups=1,started=int(opened),noerr=int(stopped),original=int(current),
                ceiling=int(opened),missing=int(not opened),possible_gain=int(opened and not stopped),
                named=int(valid and stopped),named_limit=int(valid),observer=int(perfect),
                observer_but_missing=int(perfect and not opened),observer_but_error=int(perfect and not stopped),
                observed_veto=int(offered and noerr),observed_named=int(valid and offered and noerr),
                observed_fixed=int(not current and offered and noerr),
                observed_lost=int(current and not offered),
                suppressed=sum(start[k]and not obs[k]for k in live),
                wrong_kept=sum(obs[k]and any_try[k]for k in quiet),
                raw_errors=sum(r["raw"]for r in group[1::2]))


def source_table(i,c,f,group):
    assert len(group)==96 if f!="all"else len(group)==288
    tag=dict(seed=i,course=c,family=f)
    for y in (0,1):
        items=[r for r in group if r["n"]%2==y]
        for a in (-1,0,1,2,3):
            v=[r for r in items if a==-1 or r["selected"]==a]
            yield dict(**tag,want="quiet"if y else"write",selected=a,n=len(v),
                  base=sum(r["base"]for r in v),raw=sum(r["raw"]for r in v),
                  visible=sum(r["spoken"]for r in v),invalid=sum(r["invalid"]>0 for r in v),
                  full=sum(r["spoken"]and r["stop"]and not r["invalid"]and r["person"]and r["tool"]and r["place"]for r in v),
                  addressed=sum(r["depth"]>0 for r in v),route=sum(r["route_drive"]>0 for r in v),
                  inhibit=sum(r["quiet_drive"]>0 for r in v),reader=sum(r["middlecov_pick"]==y for r in v),
                  base_open_raw_stop=sum(r["base"]and not r["raw"]for r in v),
                  base_stop_raw_open=sum(not r["base"]and r["raw"]for r in v))


def change(left,right):
    assert len(left)==len(right)
    assert all(all(a[k]==b[k]for k in ("seed","j","n","family","request","account"))for a,b in zip(left,right,strict=True))
    def compare(k):
        if k=="command":return lambda r:r["selected"]==r["n"]%2
        if k=="reader":return lambda r:r["middlecov_pick"]==r["n"]%2
        return lambda r:r[k]==1-r["n"]%2
    out=dict(n=len(left))
    for k in ("command","reader","spoken","raw","base"):
        run=compare(k)
        pairs=[(run(a),run(b))for a,b in zip(left,right,strict=True)]
        out[k+"_gain"]=sum(not a and b for a,b in pairs)
        out[k+"_loss"]=sum(a and not b for a,b in pairs)
    for k in ("response","selected","quiet_drive","route_drive","middlecov_pick","middlecov_lead","volts"):
        out[k+"_changes"]=sum(a[k]!=b[k]for a,b in zip(left,right,strict=True))
    return out


def total():
    source.verify()
    t=[];limits=[];delta=[];proofs=[]
    blocks=buckets(list(rows("items","stagebox")),"seed","course")
    for (i,c),g in blocks.items():
        assert len(g)==288
        for f in (*STYLES,"all"):
            cells=[r for r in g if f=="all"or r["family"]==f]
            t.extend(source_table(i,c,f,cells))
            terms=source.totals([veto(grp)for grp in buckets(cells,"family","j").values()])
            assert terms["original"]+terms["possible_gain"]==terms["ceiling"]
            assert terms["original"]+terms["observed_fixed"]-terms["observed_lost"]==terms["observed_veto"]
            assert terms["observed_named"]<=terms["named_limit"]<=terms["ceiling"]
            assert terms["observed_veto"]<=terms["ceiling"]
            limits.append(dict(seed=i,course=c,family=f,**terms))
        proofs.append(dict(seed=i,course=c,items=pin(g)))
    for i in sorted({k[0]for k in blocks}):
        if not all((i,c)in blocks for c in COURSES):continue
        for f in (*STYLES,"all"):
            for key in ("all","write","quiet"):
                a,b=([r for r in blocks[i,c]if (f=="all"or r["family"]==f)
                      and (key=="all"or r["n"]%2==int(key=="quiet"))]for c in COURSES)
                delta.append(dict(seed=i,family=f,want=key,**change(a,b)))
    assert t and limits and proofs and delta
    return dict(proofs=proofs,contacts=t,limits=limits,change=delta)


def unit():
    tested=0
    for raw in itertools.product(range(2),repeat=4):
        for picks in itertools.product(range(4),repeat=4):
            group=[dict(n=j,raw=r,spoken=r,stop=1,invalid=0,person=1,tool=1,place=1,middlecov_pick=k)
                   for j,(r,k)in enumerate(zip(raw,picks,strict=True))]
            v=veto(group)
            exact=lambda mask:int([r*m for r,m in zip(raw,mask,strict=True)]==[1,0,1,0])
            assert v["ceiling"]==max(exact(m)for m in itertools.product(range(2),repeat=4))
            assert v["observed_veto"]==exact([k==0 for k in picks])
            group[0]["place"]=0
            assert not veto(group)["named_limit"]
            group[1]["raw"]=1
            assert not veto(group)["original"]
            tested+=1
    print("BOXOFFICE veto patterns",tested)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    mode,=sys.argv[1:]
    assert mode in ("test","collect","verify")
    if mode=="test":unit()
    else:
        for k,v in total().items():
            if mode=="collect":output("boxoffice_"+k+"_001.csv",v)
            assert v==list(rows(k,"boxoffice"))
            if k=="limits":
                for a in v:
                    if a["family"]=="all":print(k,*a.values())
