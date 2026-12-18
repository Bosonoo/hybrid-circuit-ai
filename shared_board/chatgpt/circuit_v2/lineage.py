"""Verify the learned components when rerunning older exams on later checkpoints."""
from fit_mature import parent_check


ORDER=("compare","open","arrive","related","distinguish","width","backoff","reflect","contacttime","scriber","scribe","mirror",
       "phrase","quietink")


def ancestor(record,last):
    first=record["stage"].removeprefix("rehearse_")
    i,j=ORDER.index(first),ORDER.index(last)
    assert i<=j
    while i<j:
        if ORDER[i]=="contacttime" and first!="contacttime":
            assert record["remove"]=="none"
        check=parent_check(record["checkpoint_parent"],ORDER[i+1]+".json")
        assert check["seed"]==record["seed"] and check["sha256"]==record["source"]
        assert check["stage"]=="rehearse_"+ORDER[i+1]
        record=check
        i+=1
    return record
