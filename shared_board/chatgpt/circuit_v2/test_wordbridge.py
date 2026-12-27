"""WORDBRIDGE. Independent checks of the counterfactual design and strict scorer."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wordbridge_counts as score
from wordbridge_counts import t


def path(msgs,source):
    links=[]
    for m in msgs:
        for link in m.split("."):
            if not link.strip():continue
            a,x,b,c,article,y=link.split()
            assert (a,b,c,article)==("The","is","in","the")
            links.append((x,y))
    edges=dict(links)
    assert len(edges)==len(links)
    traversed=[source]
    while traversed[-1]in edges:
        goal=edges[traversed[-1]]
        assert goal not in traversed
        traversed.append(goal)
    return traversed


def check():
    data=[]
    unique=set()
    for panel,j,d,noun,worlds,text in t.deck():
        for k,(msgs,end)in enumerate(worlds):
            row=path(msgs,noun)
            unique.add(tuple(msgs))
            assert (len(row)==d+1 and row[-1]==end)if k<2 else row==[noun]and end is None
            data.append(dict(panel=panel,j=j,k=k,d=d,history=t.pin(msgs),ask=t.pin(text),
                copy=1,repeat_mode=2,repeat_site=1,repeat_word=1,meaning=5,site=1,both=1,
                choice=5 if k<2 else 1,answer=int(k<2),hops=d if k<2 else 0,stay=int(k==2),
                right=1,exact=int(k<2),withdrew=1,cancel=1,opening=1,success=1))
    assert len(unique)==288
    panels,ok,quiet=score.judge({},data)
    assert sum(ok)==sum(quiet)==192 and sum(v["correct"]for v in panels)==384
    # Examples of copying a missing term, answering a withdrawal and
    # getting an answer in one world but its paired alternative wrong.
    data[2].update(choice=2,answer=1,right=0,meaning=2,both=0,success=0)
    data[3].update(withdrew=0,cancel=0,success=0)
    data[7].update(right=0,exact=0,success=0)
    panels,new,changed=score.judge({},data[::-1])
    assert score.contrast(new,ok)==(0,3)and score.contrast(changed,quiet)==(0,1)
    assert panels[0]["unsupported"]==panels[0]["denied"]==panels[0]["echo"]==1
    for i in (1,2,3):
        for course in t.FIT:
            events={}
            for j in range(t.COUNT):
                cards=t.batch(i,j,course=="independent")
                assert len(cards)==48 and len(cards[16:])==32
                for n in range(16,48,2):
                    msgs,ask,target,pos=cards[n]
                    term=t.a.WORD.findall(ask)[pos-1]
                    d=len(path(msgs,term))-1
                    assert d in (0,1,2)and target in (2,5)
                    cancel,negative,quiet,empty=cards[n+1]
                    assert msgs==cancel and quiet==1 and empty==-1
                    assert negative.startswith(ask+" ")and negative!=ask
                    clause=ask.split(".")[0].replace(term,"~")+"."
                    events.setdefault(clause,set()).add(target)
            assert len(events)==32 and all(len(v)==(1 if course=="attached"else 2)for v in events.values())
    for panel,j,d,noun,ws,questions in t.deck():
        intro,=[x for x in (*sum(t.LEAD,()),*t.NEW_LEAD)if questions[0].startswith(x.replace("~",noun)+" ")]
        assert all(u.startswith(intro.replace("~",noun))for u in questions)
        if panel.endswith("new"):assert intro in t.NEW_LEAD
        else:
            h,=[p for p,q in enumerate(t.LEAD)if intro in q]
            for k,forms in enumerate((t.ECHO,t.END)):
                assert any(questions[k].startswith(intro.replace("~",noun)+" "+u)for u in forms[1-h%2::2])
    print("WORDBRIDGE graph, shift, coverage, practice and gate checks passed")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    check()
