"""Check the donor tree with the same rules in the simulator and independent scorer."""
def physical(meta):
    assert meta["verified"] and meta["thresholds"]
    assert meta["eligible"]==8192 and meta["updates"]==meta["added"]==0
    assert not (meta["os_input"] or meta["usd"])
    assert meta["check"]["scope"] in ([],["articulate.weight"])
    assert meta["check"]["route"]==1 and max(meta["check"]["neutral"])==0.
    assert meta["levels"]==17 and meta["weak"]==.30
    assert len(meta["fractions"])==64 and all(isinstance(i,int) and 0<=i<=16 for i in meta["fractions"])
    assert meta["selected"]==sum(i>0 for i in meta["fractions"])


def trimmed(meta,read):
    assert meta["stage"]=="rehearse_caser"
    physical(meta)
    case=read(meta["checkpoint_parent"],"case.json")
    assert case["verified"] and case["seed"]==meta["seed"]
    assert case["sha256"]==meta["source"]==meta["case"]
    assert case["source"]==meta["baseline"] and case["dimensions"]==meta["dimensions"]
    assert case["exemplars"]==meta["observations"]
    return case


def lesson(meta,read):
    kind=meta["stage"].removeprefix("rehearse_")
    import successors
    if kind in successors.OPTICS:
        assert meta["verified"] and meta["thresholds"]
        assert meta["weight_gap"]==meta["updates"]==meta["added"]==0.
        assert not (meta["usd"] or meta["os_input"])
        check=meta["check"]
        assert max(check["neutral"])==check["cut"]==0. and check["route"]==1 and check["ticks"]>0
        parent=successors.OPTICS[kind]
        previous=read(meta["checkpoint_parent"],parent+".json")
        assert previous["sha256"]==meta["source"] and previous["seed"]==meta["seed"]
        assert previous["stage"]=="rehearse_"+parent and previous["dimensions"]==meta["dimensions"]
        return lesson(previous,read)
    if kind=="spectra":
        assert meta["verified"] and meta["thresholds"]
        assert meta["outside_gap"]==meta["voice_gap"]==meta["updates"]==0.
        assert not (meta["usd"] or meta["os_input"] or meta["lost"])
        assert meta["added"]==3 and meta["legacy"]==12
        voice=meta["voice"]
        assert voice["verified"] and voice["seed"]==meta["seed"] and voice["steps"]==1000
        assert voice["parameters"]==39140 and voice["checkpoint"]==f"v2axisinherit{meta['seed']}/u001000.pt"
        assert len(voice["sha256"])==len(voice["practice"])==64
        assert len(voice["axis"])==3 and min(voice["axis"])>=0 and abs(sum(voice["axis"])-1.)<2.e-7
        control=meta["check"]
        assert max(control["neutral"])==control["cut"]==0. and control["route"]==1 and control["ticks"]>0
        previous=read(meta["checkpoint_parent"],"halo.json")
        assert previous["sha256"]==meta["source"] and previous["seed"]==meta["seed"]
        assert previous["stage"]=="rehearse_halo"
        d=previous["dimensions"]
        assert dict(d,additions=d["additions"]+3,trainable=d["trainable"]+3)==meta["dimensions"]
        return lesson(previous,read)
    if kind=="inflect":
        assert meta["verified"] and meta["thresholds"]
        assert meta["solves"]==1 and meta["added"]==7674
        assert not (meta["usd"] or meta["os_input"] or meta["updates"])
        assert meta["training"]["events"]==3072 and meta["training"]["penalty"]>0.
        verify=meta["check"]
        assert max(verify["neutral"])==verify["cut"]==0. and verify["route"]==1 and verify["ticks"]>0
        previous=read(meta["checkpoint_parent"],"greet.json")
        assert previous["sha256"]==meta["source"] and previous["seed"]==meta["seed"]
        assert previous["stage"]=="rehearse_greet"
        d=previous["dimensions"]
        assert dict(d,additions=d["additions"]+7674,trainable=d["trainable"]+7674)==meta["dimensions"]
        return lesson(previous,read)
    if kind=="relax":
        assert meta["verified"] and meta["thresholds"]
        assert meta["solves"]==meta["added"]==1
        assert not (meta["usd"] or meta["os_input"] or meta["updates"])
        assert meta["target"]==.10 and meta["cap"]==12.
        assert 0.<=meta["stats"]["gain"]<=12. and meta["stats"]["final"]["broken"]==0
        check=meta["check"]
        assert max(check["neutral"])==check["cut"]==0. and check["route"]==1 and check["ticks"]>0
        previous=read(meta["checkpoint_parent"],"greet.json")
        assert previous["sha256"]==meta["source"] and previous["seed"]==meta["seed"]
        assert previous["stage"]=="rehearse_greet"
        d=previous["dimensions"]
        assert dict(d,additions=d["additions"]+1)==meta["dimensions"]
        case=lesson(previous,read)
        assert case["sha256"]==meta["case"] and case["exemplars"]==meta["stats"]["contexts"]
        return case
    if kind=="restate":
        assert meta["verified"] and meta["thresholds"]
        assert meta["weight_gap"]==meta["updates"]==meta["added"]==0.
        assert not (meta["usd"] or meta["os_input"])
        check=meta["check"]
        assert max(check["neutral"])==check["cut"]==0. and check["route"]==1 and check["ticks"]>0
        previous=read(meta["checkpoint_parent"],"greet.json")
        assert previous["sha256"]==meta["source"] and previous["seed"]==meta["seed"]
        assert previous["stage"]=="rehearse_greet"
        d=previous["dimensions"]
        expected=dict(d,state=dict(d["state"],charges=d["state"]["charges"]+6))
        assert expected==meta["dimensions"]
        return lesson(previous,read)
    if kind=="case":
        return meta
    if kind=="caser":
        return trimmed(meta,read)
    if kind=="salute":
        return addressed(meta,read)
    assert kind=="greet"
    physical(meta)
    voice=read(meta["checkpoint_parent"],"salute.json")
    keys=read(meta["transfer"],"caser.json")
    assert voice["seed"]==keys["seed"]==meta["seed"] and voice["verified"] and keys["verified"]
    assert (voice["sha256"],keys["sha256"])==(meta["source"],meta["paired"])
    assert voice["dimensions"]==meta["dimensions"] and keys["fractions"]==meta["fractions"]
    assert meta["case"]==keys["case"] and meta["baseline"]==keys["baseline"]
    assert meta["observations"]==keys["observations"]
    case=addressed(voice,read)
    assert case==trimmed(keys,read)
    return case


def addressed(meta,read):
    assert meta["stage"]=="rehearse_salute" and meta["verified"]
    assert meta["solves"]==6 and meta["updates"]==0 and meta["histories"]==384
    assert meta["window"]==164 and meta["added"]==64350 and meta["ridge"]==1.e-6
    assert meta["thresholds"] and not (meta["os_input"] or meta["usd"])
    assert meta["check"]["cut"]==max(meta["check"]["neutral"])==0.
    assert meta["check"]["route"]==1 and meta["check"]["ticks"]>0
    assert [x["k"] for x in meta["fit"]]==list(range(6))
    donor=read(meta["checkpoint_parent"],"case.json")
    assert donor["seed"]==meta["seed"] and donor["sha256"]==meta["source"]
    expected=dict(donor["dimensions"]["state"])
    expected["charges"]+=6
    assert meta["dimensions"]["state"]==expected
    assert meta["dimensions"]["additions"]==donor["dimensions"]["additions"]+64350
    return donor


def calibrated(meta,read):
    assert meta["stage"]=="rehearse_case" and meta["verified"]
    assert meta["updates"]==256 and meta["eligible"]==8192 and meta["added"]==0
    assert meta["restore_gap"]==0. and meta["replay"]==10 and meta["clip"]==1.
    assert meta["lr"]==.003 and meta["contexts"]==24 and meta["thresholds"]
    assert meta["check"]["scope"]==["articulate.weight"] and meta["check"]["route"]==1
    assert 0<meta["check"]["changed"]<=8192 and max(meta["check"]["neutral"])==0.
    assert meta["origin"]==23030029+meta["seed"] and meta["exposure"]==23010017
    donor=read(meta["checkpoint_parent"],"relink.json")
    assert donor["verified"] and donor["seed"]==meta["seed"] and donor["sha256"]==meta["source"]
    assert donor["dimensions"]==meta["dimensions"] and not (meta["os_input"] or meta["usd"])
    return donor


def restored(meta,read):
    kind={"rehearse_relink":"folio","rehearse_reline":"trailline"}[meta["stage"]]
    assert meta["verified"] and meta["parent_method"]==kind and meta["route"]==1
    assert meta["weight_gap"]==meta["initial_gap"]==meta["added"]==meta["updates"]==0
    assert meta["neutral"]==[0.,0.] and not meta["usd"] and not meta["os_input"]
    proof=meta["mixed"]
    assert proof["active"]==12 and proof["total"]==24 and proof["effect"]>0.
    assert proof["masked"]==proof["unchanged"]==0.
    old=read(meta["checkpoint_parent"],kind+".json")
    assert old["verified"] and old["stage"]=="rehearse_"+kind and meta["seed"]==old["seed"]
    assert meta["source"]==old["sha256"] and old["checkpoint"]==meta["checkpoint_parent"]
    if kind=="folio":
        assert old["dimensions"]==meta["dimensions"] and old["thresholds"] and meta["thresholds"]
    return old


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
