"""Check the donor tree with the same rules in the simulator and independent scorer."""
def inherited(meta,read):
    """Keep the marker for the matching large-display comparison unambiguous."""
    assert meta["stage"]=="rehearse_folio" and meta["verified"]
    names=read(meta["checkpoint_parent"],"signet.json")
    assert names["seed"]==meta["seed"] and names["sha256"]==meta["signet"]
    assert names["verified"] and names["dimensions"]==meta["dimensions"]
    assert names["source"]==meta["source"] and names["dock_sha"]==meta["dock_sha"]
    base=read(names["checkpoint_parent"],"roundtrip.json")
    assert base["verified"] and base["sha256"]==meta["source"] and base["seed"]==meta["seed"]
    assert base["thresholds"] and meta["thresholds"]
    assert meta["neutral"]==[0.,0.] and meta["trace_gap"]==meta["weight_gap"]==meta["initial_gap"]==0.
    return names


def practice(meta,read):
    """Trace both sides of the donor graph, including each original label bank."""
    if meta["stage"]=="rehearse_folio":
        meta=inherited(meta,read)
    assert meta["verified"] and meta["stage"]=="rehearse_signet"
    seed=meta["seed"]

    def checked(owner,kind,path="parent",stamp="source"):
        item=read(owner[path],kind+".json")
        assert item["seed"]==seed and item["verified"] and item["sha256"]==owner[stamp]
        assert item["checkpoint"]==owner[path]
        return item

    hear=checked(meta,"prefacer","speaker","onset")
    time=checked(meta,"recent","recent","suffix")
    fit=checked(time,"sift")
    voice=checked(hear,"accord_all")
    assert checked(fit,"accord_all")==voice
    pen=checked(voice,"deferafter_late")
    line=checked(pen,"trailline")
    dock=checked(line,"dock","checkpoint_parent")
    for m in (hear,time,fit,voice,meta):
        assert m["dock_sha"]==dock["sha256"] and m["dock"]==dock["checkpoint"]
    assert voice["trailline"]==line["sha256"] and hear["labels"]==voice["teacher"]==line["teacher"]
    return dock,line
