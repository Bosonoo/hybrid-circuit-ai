"""New geometry for the held MOTIVE messages. The old test replays measured motion."""
from motive_cases import held,world,scene
from book_train import signature

STAGES=("held","new","withdraw","double","shift")
START=21371
DELAY=10
CAP=180


def cases(stage):
    assert stage in STAGES
    for j,d in enumerate(held()["held"]):
        group=d["group"]
        if stage not in STAGES[:2] and group%4:
            continue
        case=world("held",d) if stage=="held" else scene(START+group,True)
        yield dict(index=j,case=case,**d)


def lock():
    p={name:list(cases(name)) for name in STAGES}
    assert [len(t) for t in p.values()]==[192,192,48,48,48]
    groups=lambda s:{k["case"]["scene"] for k in p[s]}
    assert len(groups("held"))==16 and len(groups("new"))==48
    assert not groups("held")&groups("new") and groups("double")==groups("shift")==groups("withdraw")
    assert len({r["prompt"] for r in p["new"]})==192
    return signature((p,CAP,DELAY))
