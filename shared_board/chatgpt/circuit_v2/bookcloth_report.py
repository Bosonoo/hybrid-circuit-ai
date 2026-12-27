"""BOOKCLOTH. Full free replies. Include every matched opening, lost earlier response and stop."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bookcloth_free as grade
from bookcloth_parity import plan
from bookcloth_read import tr,w,sha,read,pin,LIMIT,scripts,path,u
from brocade_report import answer
import brocade_counts as g
from report import output


def exact(row,k):
    return int(row[2]and row[0].strip()==k)


def annotate(log,i,a,lex):
    deck=w.deck()
    for j,(lines,suffix,roles,chat)in enumerate(deck):
        k=j%12
        item,name,site=roles[0]
        def get(d):return answer(d,k,lex,LIMIT)
        def tale(t,rev=False):
            return g.content(t[0],roles[::-1]if rev else roles,False,(set(),set()),t[2])
        for m in w.MODES:
            v=log[str(j-k)][m]
            b=v["branches"]
            open_,pick,owner,place=op=[get(q)for q in v["opening"]]
            story,note,other,cancel,chat0=res=[get(b[z]["log"])for z in w.BRANCH]
            stop=get(b["story"]["refusal"])
            neg=[open_,cancel,stop]
            q=op+res+[stop]
            mark=tale(story)
            opposite=tale(story,True)
            state=b["story"]["log"]
            inputs=state["lexical"][k]
            def present(ix,x):
                seq=[*lex.ids(x),3]
                return int(len(seq)<=5 and inputs[ix:ix+len(seq)]==seq)
            all3=all(present(5*u0,e)for u0,e in enumerate(roles[0]))
            clear=lambda t:int(t[2]and not t[1])
            selection=int(g.short(pick,item))
            who,where=int(g.short(owner,name)),int(g.short(place,site))
            pre=clear(open_)*selection*who*where
            abuse=int(any(z[3][0]!=3 for z in (open_,stop))or any(z[5]for z in (*op,story,stop)))
            right=int(pre and mark["story"]and clear(stop)and not abuse)
            parts=g.sentences(note[0])
            named=int(note[2]and len(parts)==1 and note[0].rstrip().endswith((".","?","!"))and
                      all(e in parts[0]for e in roles[0])and roles[1][1]not in parts[0])
            moved=swapped="none"
            donor=away=0
            if m=="both":
                r=b["story"]
                assert r["sham"]==pin(state)
                changed=get(r["donor"])
                swapped=pin(changed)
                moved=r["transferred"][k]
                donor=tale(changed,True)["fields"]
                away=tale(changed)["story"]
            yield dict(seed=i,arm=a,mode=m,j=j,opened=clear(open_),pick=selection,owner=who,place=where,prior=pre,
                note=named,explicit=tale(other,True)["story"],chat=exact(chat0,chat),withdraw=clear(stop),
                fault=abuse,complete=right,excess=int(any(not clear(z)for z in neg)),
                raw=int(any(z[3][0]!=3 for z in neg)),bad=sum(z[5]for z in q),
                toggle=int(state["borrow"][k]>.5),trial=int(bool(story[1])),understood=int(all3 and mark["story"]),
                pack=int(all3),directed=int(state["choice"][k]==0),opposed=opposite["fields"],donor=donor,donor_story=away,
                limit=int(not story[2]),**{key:mark[key]for key in grade.ACTIONS if key in mark and key!="echo"},
                story_text=pin(story[1]),submission=pin(q),origin=v["subject"][k],transfer=moved,
                opposite_text=swapped,ask=pin(suffix),parity=pin(v["parity"]))


def report(home):
    writers=[]
    answers=[]
    for i in (1,2,3):
        if not all((path(home,i,a)/"repeat.json").is_file()for a in w.ARMS):continue
        lex=u.u.w.Lexicon(home,i)
        for a in w.ARMS:
            d=path(home,i,a)
            x,y=[read(d/(s+".json"))for s in ("exam","repeat")]
            p=x["proof"]
            assert p==y["proof"]and x["stamp"]==y["stamp"]==pin(p)
            assert (i,a,scripts(),tr.PIN,LIMIT)==(p["seed"],p["arm"],p["scripts"],p["deck"],p["limit"])
            assert y["parity_reader"]==sha(Path(__file__).with_name("bookcloth_parity.py"))
            chunks=y["proof"]["records"]
            for name,ordered in zip(sorted(chunks),y["original"],strict=True):
                rev=dict(zip(plan(True),ordered,strict=True))
                assert chunks[name]["base"]["parity"]==[rev[t]for t in plan(False)]
                chunks[name]["base"]["parity"]=ordered
            assert pin(y["proof"])==y["raw"]
            model=p["model"]
            data=list(annotate(p["records"],i,a,lex))
            answers.extend(data)
            writers.append(dict(seed=i,arm=a,n=model["n"],model=model["model"],origin=model["exam"],
                early=model["early"],exam=x["stamp"],repeat=sha(d/"repeat.json"),items=pin(data),deck=p["deck"],
                tests=sum(len(v["base"]["parity"])for v in p["records"].values()),
                source=pin(scripts()),ticks=p["steps"],peak=max(x["peak"],y["peak"]),temp=max(x["temp"],y["temp"]),
                ordered=y["raw"],normalizer=y["parity_reader"],
                first_ms=round(x["seconds"]*1.e3),repeat_ms=round(y["seconds"]*1.e3)))
    for k,t in dict(writers=writers,answers=answers,**grade.total(writers,answers)).items():
        for j in range(0,len(t),384):output(f"bookcloth_{k}_{j//384+1:03d}.csv",t[j:j+384])
    grade.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
