"""Recompute the combined manuscript displays from five public source sets.

Use -I -B -S. Run from the public sources with no path arguments, or pass
--u, --v, --x, --y and --z for the corresponding exported directories. No new
training, new estimates of sampling error, or re-selection of models.
"""
import argparse
from pathlib import Path
import json
import subprocess
import sys

HERE=Path(__file__).resolve().parent


def reader(source,name,*flags):
    base=HERE if source is None else source.resolve(strict=True)/"study"
    path=base/(name+"_tables.py")
    text=subprocess.check_output([sys.executable,"-I","-B","-S","-X","utf8",
                                  str(path),"--json",*flags],cwd=base)
    return json.loads(text)


def route(rows,labels):
    out={k[0]:k[1:]for k in rows}
    assert len(out)==len(rows)==len(labels) and set(out)==set(labels)
    return out


def names(tables):
    return [t+str(i)for t in tables for i in (1,2,3)]


def first(a):
    fits=names("DEF")
    past={}
    for label,step,*z in a["ubefore"]:
        assert step in (8,32) and (label,step) not in past
        past[label,step]=z
    assert len(past)==18
    history=[]
    for tag in names("ABC"):
        row=[tag]
        for stage in (8,32):
            f,w,b,c,ws,cs,y,best,ceil=past[tag,stage]
            assert f<=w<=b<=23 and y<=114 and best<=ceil<=114
            row.extend((f,c,y,best))
        history.append(row)
    raw=route(a["ufresh"],fits)
    rule=route(a["uordinary"],fits)
    exclusion=route(a["ustrict"],fits)
    audit=route(a["uaudit"],fits)
    masks=route(a["upattern"],fits)
    result,removed=[],[]
    for tag in fits:
        f,w,b,c,d,old,_,_=raw[tag]
        xl,xr,x0,yl,yr,y0,ymax,ybound,count=rule[tag]
        assert f<=w<=b<=23 and d==f-c and old<=c
        assert x0<=min(xl,xr) and y0<=min(yl,yr) and ymax<=ybound<=114
        result.append([tag,f,w,b,c,d,yl,yr,y0,ymax])
        never,some,always,ever,strict,least,best,rival,gap,_=exclusion[tag]
        assert never+some+always==23 and gap==strict-rival and best<=ever<=23
        assert strict<=least<=best and strict<=f and best<=b
        hits,clean,part,bad,support,free,total=audit[tag]
        assert clean+part+bad==hits==f and support==hits-bad
        assert masks[tag].count(2)==clean==strict
        assert masks[tag].count(1)==f-clean and len(masks[tag])==23
        removed.append([tag,f,clean,part,bad,free,total,least,best,rival])
    return dict(whistory=history,wfirst=result,wcopy=removed,upattern=a["upattern"])


def second(v):
    fits=names("GHI")
    raw=route(v["vmain"],fits)
    rule=route(v["vintact"],fits)
    strict=route(v["vstrict"],fits)
    full=route(v["vcontrol"],fits)
    order=route(v["vorder"],fits)
    partial=route(v["vpartial"],fits)
    dist=route(v["vdist"],fits)
    joint,orders,details=[],[],[]
    for tag in fits:
        f,w,b,c,d,p,q,t,other,d4=raw[tag]
        assert f<=w<=b<=24 and d==f-c and d4==p-other and p<=q<=t<=6
        assert 4*q<=w<=18+q and 4*t<=b<=18+t
        assert 4*p<=f
        common,x0,yl,yr,y0,_,ymax,upper=rule[tag]
        assert y0<=min(yl,yr) and ymax<=upper
        den,T,L,S,gap,rival,_,_,_=order[tag]
        assert 0<=L<=S<=T and S-L==gap
        T2,L2,S2,U,R,E,_,_,_=partial[tag]
        assert (T,L,S)==(T2,L2,S2) and gap==R+E and U==T-4*L
        n,*bins=dist[tag]
        assert den==n==sum(bins) and sum(i*v for i,v in enumerate(bins))==L
        assert q==min(i for i,z in enumerate(bins) if z)
        assert t==max(i for i,z in enumerate(bins) if z)
        joint.append([tag,f,w,b,c,p,q,t,other,y0,ymax])
        orders.append([tag,n,T,L,S,R,E,rival])
        a,bb,cc,_,_,_,fs,ws,cs,ps,qs,os=strict[tag]
        assert a+bb+cc==24 and fs<=f and ws<=w and ps<=p and qs<=q
        assert full[tag][:2]==[c,other] and full[tag][4:6]==[cs,os]
        details.append([tag,full[tag][2],full[tag][3],fs,ws,cs,ps,qs,os,bins[0]])
    return dict(wsecond=joint,wevidence=orders,wadditional=details,vswitch=v["vbuild"][:1])


def later(source,development,pools):
    """Read the two cohorts independently, then verify the nested estimands."""
    dev=(HERE if development is None else development.resolve(strict=True)/"study")
    older=reader(source,"fourcornersr","--development",str(dev))
    fresh=reader(source,"fourcornersr")
    y=reader(pools,"scorepool")
    tags=names("GHIJKL")
    counts=older["xrate"]+fresh["xrate"]
    pooled=y["ydominance"]
    by=route(y["yindividual"],tags)
    assert [v[0] for v in counts]==[v[0] for v in pooled]==tags
    compact=[]
    robust=route(y["yrobust"],tags)
    for a,b in zip(counts,pooled,strict=True):
        tag,n,bs,mb,at,ma,h,u,ratio,clean=a
        _,n0,b8,a8,m8,h8,u8,r8,c8=b
        assert n0==n and a8<=at<=n and m8<=ma and b8<=bs<=6
        assert h8<=h<=u<=6*n and h8<=u8<=u
        comp,some,individual,den,_=by[tag]
        assert h8<=some<=comp and 8*h8<=individual<=den==8*comp
        rn,br,ar,mr,hr,ur,met=robust[tag]
        assert rn==n and br<=b8 and ar<=a8 and mr<=m8 and hr<=h8 and ur<=u8
        compact.append([tag,comp,some,individual,den,by[tag][-1],ar,mr])
    from collections import Counter
    import csv
    base=HERE if source is None else source.resolve(strict=True)/"study"
    number={}
    for name,_,table,_,_,ix,trial in fresh["xdraw"]:
        number[table]=name
        number[trial]=str(ix)
    hits={tag:Counter()for tag in names("JKL")}
    for f in sorted((base/"metrics").glob("factortable_fourcornersr_patterns_*.csv")):
        with f.open(encoding="utf8",newline="") as handle:
            for r in csv.DictReader(handle):
                if (r["decay"],r["split"],r["mode"])!=("1","physical","paired"):
                    continue
                tag=number[int(r["table"])]+number[int(r["seed"])]
                b=int(r["complete"])
                assert b==int(r["pattern"]).bit_count() and 0<=b<=6
                hits[tag][b]+=int(r["matches"])
    prev=[]
    for row,x in zip(fresh["xearlier"],fresh["xrate"],strict=True):
        tag=row[0]
        c=hits[tag]
        assert tag==x[0] and c.total()==x[1]
        assert min(c)==row[6] and max(c)==row[7]
        prev.append(row+[c[0]])
    return dict(wxrate=counts,wxprev=prev,wydom=pooled,
                wychk=compact)


def worked(source):
    """D2 cell 11. Verify the ranks and outcomes behind the worked example."""
    from functools import cache
    base=HERE if source is None else source.resolve(strict=True)/"study"
    sys.path.insert(0,str(base))
    import factortable_layout as io
    import rulepatchr_cases as r
    table,start=r.TABLES[0],r.STARTS[1]
    assert (table,start)==(3768262094,4132075078)
    def rows(name):
        return [x for x in io.load("rulepatchr_"+name)if int(x["table"])==table
                and int(x["seed"])==start and x["split"]=="physical"]
    example,=[x for x in rows("cases")if x["cell"]=="11" and x["decay"]=="1"]
    keys="row col rule left right support copied paired strict".split()
    assert [int(example[k])for k in keys]==[19,21,12,10,9,25,10,25,15]
    edges=[t[:2] for t in r.full(table)[300:415]]
    options={i:sorted(y for x,y in edges if x==i)for i in range(23)}
    order=sorted(options,key=lambda i:(len(options[i]),i))
    @cache
    def tails(mask):
        if not mask:
            return 1
        j=order[23-mask.bit_count()]
        return sum(tails(mask^(1<<y))for y in options[j] if mask>>y&1)
    def choose(k):
        mask=(1<<23)-1
        assert 1<=k<=tails(mask)==862773
        taken=[]
        for x in order:
            for y in options[x]:
                if not mask>>y&1:
                    continue
                new=mask^(1<<y)
                amount=tails(new)
                if k<=amount:
                    taken.append(edges.index((x,y)))
                    mask=new
                    break
                k-=amount
            else:
                raise ValueError("no such assignment")
        assert mask==0 and k==1
        e,=[i for i in taken if edges[i][0]==19]
        f,=[i for i in taken if edges[i][1]==21]
        return e,f
    letters=rows("letters")
    runs=rows("runs")
    out=[]
    for k in (1,835061):
        e,f=choose(k)
        raw,answer=[],[]
        for arm in ("left","right"):
            src,=[x for x in runs if x["arm"]==arm]
            blocks=sorted((x for x in letters if x["arm"]==arm),key=lambda x:int(x["stripe"]))
            parts=[r["choices"]for r in blocks]
            assert r.signature(parts)==src["digest"]
            line="".join(parts).replace(".","")
            assert len(line)==115**2 and line[::116]==src["monitor"].replace(".","")
            raw.extend(ord(line[j*116])-97 for j in (e,f))
            answer.append(ord(line[115*e+f])-97)
        assert answer==[10,9]
        out.append([k,*edges[e],*edges[f],*raw,*answer])
    tails.cache_clear()
    return {"wexample":out}



def certificate(state,pool):
    """G1. Check both the full rectangle and the conflicting incomplete pairs."""
    import struct
    from functools import cache
    base=HERE if state is None else state.resolve(strict=True)/"study"
    more=HERE if pool is None else pool.resolve(strict=True)/"study"
    sys.path.insert(0,str(base))
    import factortable_layout as io
    import fourcorners_cases as c
    table,start=c.TABLES[0],c.STARTS[0]
    assert (table,start)==(3053555259,2041420963)
    def rows(name,where):
        return [x for x in io.load(name,folder=where/"metrics") if
                int(x["table"])==table and int(x["seed"])==start and
                x.get("split","physical")=="physical" and x["arm"] in ("left","right")]
    edges=[t[:2] for t in c.full(table)[300:415]]
    options={i:sorted(y for x,y in edges if x==i)for i in range(23)}
    order=sorted(options,key=lambda i:(len(options[i]),i))
    @cache
    def tails(mask):
        if not mask:
            return 1
        j=order[23-mask.bit_count()]
        return sum(tails(mask^(1<<y))for y in options[j] if mask>>y&1)
    def choose(k):
        mask=(1<<23)-1
        assert 1<=k<=tails(mask)==5356252
        taken=[]
        for x in order:
            for y in options[x]:
                if not mask>>y&1:
                    continue
                new=mask^(1<<y)
                amount=tails(new)
                if k<=amount:
                    taken.append(edges.index((x,y)))
                    mask=new
                    break
                k-=amount
            else:
                raise ValueError("no such assignment")
        assert mask==0 and k==1
        return taken
    assignment=choose(1177500)
    compared=[(n,choose(n))for n in (2260832,4607278)]
    tails.cache_clear()
    values={}
    for r in rows("scorepool_first_logits",more):
        key=r["arm"],int(r["index"])
        assert key not in values
        values[key]=[struct.unpack(">f",int(r[f"p{i}"]).to_bytes(4,"big"))[0] for i in range(23)]
    assert len(values)==230
    choices={}
    lines=rows("fourcorners_letters",base)
    fits=rows("fourcorners_runs",base)
    for arm in ("left","right"):
        src,=[r for r in fits if r["arm"]==arm]
        seg=sorted([r for r in lines if r["arm"]==arm],key=lambda r:int(r["stripe"]))
        parts=[r["choices"] for r in seg]
        assert c.signature(parts)==src["digest"]
        answers="".join(parts).replace(".","")
        assert len(answers)==115**2 and answers[::116]==src["monitor"].replace(".","")
        choices[arm]=answers
    ix,l,r,groups=c.assignment(table)
    out=[]
    for j in groups[0]:
        x,y,_=c.full(table)[j]
        e,=[i for i in assignment if edges[i][0]==x]
        f,=[i for i in assignment if edges[i][1]==y]
        for arm,w in (("left",l),("right",r)):
            goal=w[ix.index(j)]
            u,v=values[arm,e],values[arm,f]
            other=max((k for k in range(23) if k!=goal),key=lambda k:min(u[k]-u[goal],v[k]-v[goal]))
            assert min(u[other]-u[goal],v[other]-v[goal])>1e-6
            ans=ord(choices[arm][115*e+f])-97
            assert goal==ans
            out.append([x,y,arm[0].upper(),goal,other,*[f"{a:.3f}" for a in
                        (u[goal],u[other],v[goal],v[other])],ans])
    assert len(out)==8
    compare=[]
    for rank,selected in compared:
        bits=[[],[]]
        srcrows={}
        srccol={}
        for j in groups[1]:
            x,y,_=c.full(table)[j]
            e,=[i for i in selected if edges[i][0]==x]
            f,=[i for i in selected if edges[i][1]==y]
            assert srcrows.setdefault(x,e)==e and srccol.setdefault(y,f)==f
            ans=[choices[name]for name in ('left','right')]
            taught=(l[ix.index(j)],r[ix.index(j)])
            hit=all(ord(z[115*e+f])-97==v for z,v in zip(ans,taught,strict=True))
            copy=any(ord(z[116*k])-97==v for z,v in zip(ans,taught,strict=True)for k in (e,f))
            bits[0].append(str(int(hit)))
            bits[1].append(str(int(hit and not copy)))
        assert list(srcrows)==[10,18] and list(srccol)==[2,6]
        def location(k):
            return "(%d, %d)"%tuple(edges[k])
        compare.append([rank,*map(location,srcrows.values()),*map(location,srccol.values()),
                        *["".join(v)for v in bits]])
    assert [v[-2:]for v in compare]==[["1101","1100"],["0111","0111"]]
    return dict(wproof=out,wtwoex=compare)


def pairs(source,data):
    raw=reader(source,"twomatch")
    tags=names("GHIJKL")
    paired=route(raw['zpaired'],tags)
    strict=route(raw['zstrict'],tags)
    panel=route(data['wxrate'],tags)
    older=route(data['wevidence'],tags[:9])
    result=[]
    for tag,n,x,y,k,u,v,t,met,won in raw['zall']:
        assert n==panel[tag][0]==paired[tag][0]==strict[tag][0]
        assert [x,y,k]==[paired[tag][i] for i in (1,2,7)]
        assert [u,v,t]==[strict[tag][i] for i in (1,2,7)]
        if tag in older:
            assert 0<paired[tag][6]<=older[tag][4]
        for mode,values,count in (('paired',paired[tag],k),('strict',strict[tag],t)):
            certs=[c for c in raw["zproof"]if c[:2]==[tag,mode]]
            assert len(certs)==len({r[2]for r in certs})==count
            assert values[3]<=values[4]+values[5]==values[1]<=3*n*(n-1)
        if tag=="G1":
            for mode,kbits in (("paired",-2),("strict",-1)):
                example,=[c for c in raw["zproof"]if c[:3]==[tag,mode,2]]
                assert example[3:7]==[r[0]for r in data["wtwoex"]]+[r[kbits]for r in data["wtwoex"]]
        assert met==int(x>0 and u>0)
        assert won==int(met and x>y and u>v)
        result.append([tag,n,x,y,k,u,v,t])
    assert [r[0]for r in result]==tags
    return dict(wtwo=result)


def check(output,figures):
    used=set()
    def normal(rows):
        return [[str(v).replace(",","")for v in row]for row in rows]
    for display in figures.values():
        if "checked" not in display:
            continue
        key=display["checked"]
        a=output[key]
        b=display["data" if "heads" in display else "values"]
        assert normal(a)==normal(b),key
        used.add(key)
    assert used==set(output),set(output)-used


if __name__=="__main__":
    if not __debug__ or not sys.flags.isolated:
        raise RuntimeError("use isolated Python with assertions")
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--u",type=Path)
    cli.add_argument("--v",type=Path)
    cli.add_argument("--x",type=Path)
    cli.add_argument("--y",type=Path)
    cli.add_argument("--z",type=Path)
    cli.add_argument("--check",type=Path)
    cli.add_argument("--json",action="store_true")
    args=cli.parse_args()
    data={**worked(args.u),**first(reader(args.u,"rulepatchr")),**second(reader(args.v,"profile"))}
    data.update(later(args.x,args.v,args.y))
    data.update(certificate(args.v,args.y))
    data.update(pairs(args.z,data))
    if args.check:
        check(data,json.loads(args.check.read_bytes()))
    if args.json:
        print(json.dumps(data,sort_keys=True))
    else:
        for key,rows in data.items():
            print(key,len(rows))
            for row in rows:
                print(*row)
