"""Verify the learned components when rerunning older exams on later checkpoints."""
from fit_mature import parent_check


ORDER=("compare","open","arrive","related","distinguish","width","backoff","reflect","contacttime","scriber","scribe","mirror",
       "phrase","quietink")


PARENT=dict(zip(ORDER,ORDER[1:]))
PARENT.update(hinge="open",seam="compare",dial="compare",dock="dial",quill="dock",mail="dock",nib="dock",land="dock",visor="mail",rest="dock",relay="dock",checkedcard="relay",quorum="checkedcard",thread="dock",voice="dock",follow="voice",scaleback="dock",scaleland="land",roundtrip="visor")


def ancestor(record,last):
    first=at=record["stage"].removeprefix("rehearse_")
    seen=set()
    assert last in PARENT or last==ORDER[-1]
    while at!=last:
        assert at in PARENT and at not in seen,(at,last)
        seen.add(at)
        if at=="contacttime" and first!="contacttime":
            assert record["remove"]=="none"
        at=PARENT[at]
        check=parent_check(record["checkpoint_parent"],at+".json")
        assert check["seed"]==record["seed"] and check["sha256"]==record["source"]
        assert check["stage"]=="rehearse_"+at
        record=check
    return record
