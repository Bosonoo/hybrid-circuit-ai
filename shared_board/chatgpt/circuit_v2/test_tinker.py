"""TINKER examiner and exposure controls. Uses the existing local alphabet only."""
from pathlib import Path
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tinker_read as r
from tinker_read import c,d,w,blue,s,Tokenizer
from test_tinker_public import summary


def main(home):
    assert c.audit()==d.EXAM
    tok=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    legal=w.read(home/"v2seafoldcourse1"/"queries.json")["legal"]
    ids=blue.b.encoder(home)

    def fake(words):
        seq=[[*ids(v),3]if v else [3]for v in words]
        L=max(map(len,seq))
        return dict(start="0"*64,end="1"*64,ids=[q+[-1]*(L-len(q))for q in seq],bad=[0]*len(words))

    visits=[]
    for group in c.PANELS:
        for z in range(2):
            seen=r.cards(group,z,ids)
            batch=c.panel(group,z)
            def col(field):return [q[field] for q in batch]
            assert len({tuple(line) for line in seen[0][1]["story"][0]})==12
            for item,line in zip(batch,seen[0][1]["story"][0]):
                assert line==[0,1,*ids(item["story"][1]),3,2]
                assert item["worker"] in item["story"][1] and item["tool"] in item["story"][1]
            names,tools=fake(col("worker")),fake(col("tool"))
            child="Pip"
            prose=[]
            for j,item in enumerate(batch):
                a,b={"familiar":(0,2),"left":(2,3),"right":(3,2)}[group]
                scene=c.u.scene(item["task"],a,b)
                tale,_=c.text.render(random.Random(314+j),scene,child,item["worker"],0)
                prose.append(tale)
            record=dict(brief=[names,tools],long=dict(first=None,
                story=[fake(prose),fake(col("total")),fake([child]*12),names],
                discuss=[fake([""]*12),tools,names]))
            ok=r.recount(group,z,record,seen,tok,legal)
            for q in ok:
                assert all(q[k] for k in ("worker","item","clean","specific","complete")),q
            visits.extend(ok)
            changed=r.recount(group,1-z,record,r.cards(group,1-z,ids),tok,legal)
            assert not any(q["worker"]or q["clean"]or q["complete"] for q in changed)
            if group!="familiar":
                other="left" if group=="right" else "right"
                cross=r.recount(other,z,record,r.cards(other,z,ids),tok,legal)
                assert all(q["rival"]and q["broken"]and not q["clean"]for q in cross)
    held=[q for q in visits if q["mode"]!="familiar"]
    row,_=summary(held)
    assert row["clean"]==row["specific"]==48 and row["all_complete"]==12
    print("TINKER 72 grader fixtures, reversed workers and tool mismatches verified. No fitted scores.")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    main(Path(sys.argv[1]))
