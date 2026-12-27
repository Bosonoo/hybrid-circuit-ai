"""Interim checks of a returned endpoint, including task retention and story.
No fitting, selection or new metrics. Pure read of receipts for progress reports.
The final study scorers also rehash the complete 52M return. Run those separately.
python -I -B arrival_recount.py TRIALS homeroom 2/review
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import homeroom_scores as h


def counts(trials,study,fit):
    idx,a=fit.split("/")
    i=int(idx)
    assert i in (1,2,3) and study in ("homeroom","breakwater")
    if study=="breakwater":import breakwater_pack as p
    else:import homeroom_pack as p
    assert a in p.ALLOW
    d=trials/f"v2{study}{i}"
    folder,=[v for v in (d/a,*d.glob(f"leased_{a}_*"))if(v/"return.json").is_file()]
    assert folder==folder.resolve() and folder.is_relative_to(trials)
    doc=p.header((folder/"return.json").read_bytes(),i,a)
    def verified(file):
        raw=(folder/file).read_bytes()
        assert doc["files"][file]==[len(raw),h.hashlib.sha256(raw).hexdigest()]
        return p.safeobj(raw)
    end=verified("fit.json")
    cfg=end["config"]["protocol"]
    assert cfg["seed"]==i and cfg["arm"]==a and cfg["active"]==p.COUNT
    assert end["tape"]==verified("pre.json")["tape"]and len(end["tape"])==10
    curve=end["curve"]
    last=verified(f"step{end['end']}.json")
    assert end["whole"]==doc["whole"]==last["full"]and last["curve"]==p.stamp(curve)
    at=p.c.c.measure(curve,0)
    late=p.c.c.stability(curve,at)
    print(study,fit,"updated",end["end"],"seconds",round(end["elapsed"],1),doc["whole"],flush=True)
    print("mastery,arrival,low,practice,peak,last3,late,dips",
        at["mastery"],at["arrival"],at["low"],at["practice"],at["best"],
        [v["monitor"]for v in curve[-3:]],late["late_steady"],late["dips"],flush=True)
    if not(folder/"repeat.json").is_file():return
    score=h.read(folder/"exam.json")["proof"]
    assert score==h.read(folder/"repeat.json")["proof"]
    ref=score["ref"]
    assert ref["whole"]==doc["whole"]and ref["fit"]==doc["files"]["fit.json"][1] and ref["n"]==end["end"]
    assert h.sha(folder/"old.json")==score["old_file"]
    daily=h.read(folder/f"ordinary{ref['n']}_exam.json")["proof"]
    assert daily==h.read(folder/f"ordinary{ref['n']}_repeat.json")["proof"]
    assert daily["ref"]==ref and daily["summary"]["all"]==score["ordinary"]
    assert h.sha(folder/f"ordinary{ref['n']}_answers.json")==daily["file"]and h.stamp(daily)==score["ordinary_proof"]
    panels=score["panels"]
    result=p.c.c.measure(curve,panels["0"]["score"]["raw"])
    assert result==score["result"] and score["stability"]==p.c.c.stability(curve,result)
    print("raw,completed,delayed,sharp",result["reserved"],[panels[str(j)]["score"]["complete"]for j in range(4)],
        result["delayed"],result["sharp"])
    fire=score["fire"]
    assert h.sha(folder/"voices.json")==fire["file"]and h.stamp(h.read(folder/"voices.json"))==fire["contents"]
    group=h.face(fire["items"])
    assert group=={k:fire["summary"][k]for k in group}
    print("old",h.prior(score["retained"]),"ordinary",
          {k:score["ordinary"][k]for k in ("complete","unwanted")})
    print("writing",group,h.grade(fire["items"]))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and len(sys.argv)>=4
    folder=Path(sys.argv[1])
    assert folder==folder.resolve()
    for case in sys.argv[3:]:counts(folder,sys.argv[2],case)
