"""Development consistency checks. No supplied answer is used in real trials."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import calico_read as r
from calico_read import c,b,w,d
import test_calico_public as t


def trial(home,i):
    tok=r.Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    ids=b.encoder(home)
    mask=w.read(home/f"v2seafoldcourse{i}"/"queries.json")["legal"]
    _,_,_,aux=d.load(home,i,"plain")
    assert aux.shape==(512,10,4)
    fields,action=r.prepare(i,ids)
    assert len(fields)==16
    tests=[]
    for j,(kind,group)in enumerate(r.panels(i)):
        assert r.cues(group,ids)==action[j]
        both=[]
        for k in range(2):
            words=[list(ids(row["wanted"][k]))+[3]for row in group]
            words+=[words[0]]*(12-len(words))
            width=max(map(len,words))
            assert width<=24 and all(mask[v]for line in words for v in line)
            both.append(dict(ids=[s+[-1]*(width-len(s))for s in words],bad=[0]*12,
                        start=w.stamp([j,k,"begin"]),end=w.stamp([j,k,"end"])))
        before=w.stamp([j,"pre"])
        tests.append(dict(prior=before,common=[dict(end=before)],exits=both))
    for swapped in (0,1):
        rows=r.grade_writing(tests,i,tok,mask)
        scores=t.describe(dict(seed=i,arm="fixture"),t.answers(rows))
        assert scores[0]["full"]==(0 if swapped else 48)
        assert scores[5]["full"]==(0 if swapped else 24)
        assert scores[5]["rival"]==swapped*192
        for v in tests:v["exits"].reverse()
    print("CALICO INPUTS",i,len(tests),w.stamp([fields,action]),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for seed in (1,2,3):trial(Path(sys.argv[1]),seed)
