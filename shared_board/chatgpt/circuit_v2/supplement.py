"""Consolidate V2 updates after the main measurement census.

Without options, validates the public manifest, its earlier comparison and
all shards. --build calls only this checkout's fixed list of reports and
needs the private research root. --private rechecks those source digests.
No raw trials, checkpoints or prose are exported by the receipt writer.
"""
import argparse
from hashlib import sha256
import importlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from evidence_audit import indexed

early="""
castlist_scores rowbind_scores rolegap_scores rowbindr_scores safekeep_scores
wick_scores scriptorium_scores scriptorium_roll_scores scriptorium_hold_scores trestle_scores
trestle_exam_scores credit_scores credit_roll_scores credit_hold_scores facet_scores
facet_read_scores flyleaf_scores flyleafr_scores foreleaf_scores flydesk_scores
leafwords_scores bookend_scores closeread_scores bookendr_scores doubtpage_scores
inkling_scores inklingr_scores recto_scores verso_scores versor_scores
bookrack_scores bookrackr_scores bookrackr_play_scores wordlens_scores inkstop_scores
motif_scores motifr_scores flydeskr_scores novelline_scores backdrop_scores
limelight_scores frontispiece_scores playbill_scores placemark_scores limelightr_scores
carryon_scores postlude_scores
""".split()
desk="""
backcheck_view_scores pagecall_scores paperkey_scores folioedge_scores nearline_scores
paperkeyr_scores nearliner_scores liveink_scores wordwatch_scores editdesk_scores
selfdoubt_scores carryonr_scores placemarkr_scores authorsdesk_scores deskprint_scores
duplex_scores duplexr_scores deskbrief_scores underline_scores loupe_scores
glanceback_scores underliner_scores midclause_scores serialdesk_scores turnvote_scores
midclauser_scores spotread_scores turnvoter_scores wickliver_scores sequel_scores
inquiry_scores tracequery_scores checkwhy_scores protagonist_scores pageflip_scores
inquiryr_scores typefocus_scores pageflipr_scores timecopy_scores crossleaf_scores
wicklive_scores sourcebook_scores lexshift_scores sourcebookr_scores seating_scores
joinline_scores widecourse_scores backcheck_scores
""".split()
later="""
liveinkr_scores turnphrase_scores pastpage_scores pastpage_audit storyglassr_scores
storyglass_scores joinliner_scores throughline_scores wordcurrent_scores intentline_scores aftertalk_scores wordcurrentr_scores intentliner_scores parenthesis_scores parenthesisr_scores lastletter_scores breakover_scores lastletterr_scores deskglass_scores twinclause_scores deskglassr_scores crossorder_scores
""".split()
focused="draftroom_scores draftroomr_scores chaptermark_scores facingpage_scores facingpager_scores bookclub_scores releasepoint_scores writeway_scores".split()
GROUPS={"early":early,"desk":desk,"later":later,"focused":focused,
        "desktop25":"writewayr_scores patchcord_scores upstroke_scores keepwatch_scores keepwatch_live_scores samewindow_scores samewindowr_scores clauseway_scores airlock_scores gatehouse_scores clauseway_early clearturn_scores casting_scores gatehouser_scores foldout_scores foldoutr_scores".split(),
        "story25":"incharacter_scores seafold_scores rivermark_scores crosslight_scores towline_scores towpath_scores towliner_scores seafold_receipts knotwork_scores footlight_scores footlightr_scores bridgework_scores stagecraft_scores cuebook_scores cuebook_receipts dramaturgy_scores verbclock cuebookr_scores cuebookr_receipts dramaturgyr_scores".split(),
        "thought25":"beforeword_scores marquee_scores linotype_scores foreplan_scores penrest_scores linotyper_scores interlude_scores heldvoice_scores penrestr_scores interluder_scores bookstand_scores".split(),
        "visits25":"sidesum_scores broadsheet_scores keyedge_scores pinion_scores pinionr_scores unpress_scores undertone_scores".split(),
        "intention25":"wishbone_scores foreshadow_local foreshadow_scores lampdesk_scores candlewick_scores crossgrain_scores wicker_scores willow_scores wickerr_scores salter_scores caesura_scores bookroom_scores sable_local sable_scores outturn_scores marbling_local marbling_teacher marbling_scores ferrule_scores damper_scores damperr_scores quench_scores lamplight_scores oncue_scores carrytone_scores counterphrase_scores keepword_scores sable_numbers twoends_scores twoendsr_scores".split(),
        "binding25":"whetstone_scores rattan_scores readership_scores backleaf_scores sumtable_scores rushes_scores twill_scores keybrake_scores chapbook_local chapbook_teacher chapbook_scores dustjacket_scores titlepage_scores wordmark_scores luggage_scores headword_scores wordmarkr_scores castlink_scores castlinkr_scores".split(),
        "writing25":"plotline_local plotline_scores facingcopy_scores custody_scores plotroom_scores relaytime_scores".split(),
        "reason25":"pagewire_scores linehold_scores relaytrace_scores relaytimer_scores pairtime_scores secondpost_scores".split(),
        "memory25":"postcut_scores pagekeep_scores secondpostr_scores postseam_scores clearkey_scores".split(),
        "writingdesk25":"writelink_scores".split(),
        "view25":"sourceview_scores replyform_scores sourceviewr_scores replyformr_scores".split(),
        "judgement25":"tenor_scores chargewell_scores rolelens_scores pageturn_scores writelinkr_scores lastsay_scores propername_scores pageturnr_scores linocut_scores storymark_scores storymarkr_scores".split(),
        "author25":"mandate_scores mandater_scores braid_scores".split(),
        "paper25":"scrollback_scores roledrop_scores".split(),
        "strength25":"inrush_scores estuary_scores braidr_scores".split(),
        "cycle25":"backflow_scores estuaryr_scores".split(),
        "port25":"homeport_scores tidalpost_scores soundings_scores typeweight_scores".split(),
        "admit25":"turnstile_scores headwater_scores".split(),
        "carry25":"leafturn_scores pageseal_scores turnstiler_scores flyloop_scores flywake_scores flybranch_scores".split(),
        "bookmark25":["dogear_scores"],
        "exchange25":"flyswap_scores flypulse_scores twinask_scores".split(),
        "shape25":"flyfold_scores twinaskr_scores test_flytrace_public".split(),
        "paths25":"flybreak_scores flysettle_scores flysettler_scores".split(),
        "entry25":"frontstep_scores wingcase_scores".split(),
        "reserve25":"dogearx_scores wingspar_scores".split(),
        "rotation25":"flyrot_scores".split(),
        "reply25":["twinhold_scores"],
        "cancel25":["twinholdr_scores"],
        "exposure25":["wingdrift_scores"],
        "speaking25":["portvoice_scores"],
        "junction25":["flycontact_scores"],
        "openings25":["shipmate_scores"],
        "response25":["flybeat_scores"],
        "onset25":["flyonset_scores"],
        "branch25":["flyvault_scores"],
        "full25":["shipyard_scores"],
        "lastlight25":["flyshutter_scores"],
        "storyaudit25":["deedbook_scores"],
        "events25":["flytale_scores"],
        "first25":["flyfirst_scores"],
        "weak25":["flyvaultr_scores"],
        "clause25":["flytaler_scores"],
        "aliases25":["test_flyorigin_public"],
        "carried25":["workvoice_scores"],
        "spokens25":["workvote_scores"],
        "gaps25":["flygap_scores"],
        "pairs25":["turnpairs_scores"],
        "lining25":["flylining_scores"],
        "course25":["firsttell_scores"],
        "bind25":["flybind_scores"],
        "language25":["flyword_scores"],
        "heard25":["answerecho_scores"],
        "parallel25":["flydual_scores"],
        "return25":["shiplog_scores"],
        "quartets25":["test_sameplot_public"],
        "asking25":["flyask_scores"],
        "whose25":["flywho_scores"],
        "spelling25a":["heroname_scores"],
        "keeping25":["flykeep_scores"],
        "boundaries25":["fullstop_scores"],
        "wiring25":["flymap_scores"],
        "overlap25":["crossdeck_scores"],
        "lesson25":["education_scores","education_prose"],
        "speed25":["quickclass_scores"],
        "storytime25":["campfire_scores"],
        "replytime25":["turntaking_scores"],
        "balance25":["flybalance_scores"],
        "stitch25":["flystitch_scores"],
        "tinbox25":["tinbox_scores"],
        "grove25":["grove_scores"],
        "waybill25":["waybill_scores"],
        "calico25":["calico_scores"],
        "grover25":["grover_scores"],
        "meter25":["readmeter_scores"],
        "rootpress25":["rootpress_scores"],
        "clocked25":["stitchclock_scores"],
        "ringread25":["ringread_scores"],
        "crossseat25":["crossseat_scores"],
        "bluelift25":["bluelift_scores"],
        "nightbus25":["nightbus_scores"],
        "railpass25":["railpass_scores"],
        "relaycar25":["relaycar_scores"],
        "returntrip25":["returntrip_scores"],
        "tramline25":["tramline_scores"],
        "bluechat25":["bluechat_scores"],
        "backticket25":["backticket_scores"],
        "roster25":["test_roster_public"],
        "anchorline25":["anchorline_scores"],
        "forkline25":["forkline_scores"],
        "meetpoint25":["meetpoint_scores"],
        "farecheck25":["farecheck_scores"],
        "anchorliner25":["anchorliner_scores"],
        "clearspan25":["clearspan_scores"],
        "crewcall25":["crewcall_scores"],
        "reading25":["readthrough_scores"],
        "linescan25":["linescan_scores"],
        "spokes25":["spokes_scores"],
        "wordgap25":["wordgap_scores"],
        "swatchbook25":["swatchbook_scores","test_swatchbook_cross_public"],
        "meetpointr25":["meetpointr_scores"]}
ROOT=report.HERE/"metrics"
STAMP="supplement_index.json"
PREVIOUS=("additional_63","late_63","interim_63","interim_63_2","follow_63")


def digest(src):
    return sha256(src).hexdigest()


def incorporate(original,extra):
    for key,value in extra.items():
        assert not Path(key).is_absolute() and ".." not in Path(key).parts
        assert re.fullmatch("[a-f0-9]{64}",value)
        assert original.setdefault(key,value)==value,"changed measurement"


def old(base):
    combined=dict(base)
    for stem in PREVIOUS:
        incorporate(combined,json.loads((ROOT/(stem+".json")).read_bytes()))
    return combined


def restore(base,cutoff):
    obj=json.loads((ROOT/STAMP).read_bytes())
    assert obj["main"]==cutoff and obj["primary_count"]==len(base)
    observed={}
    for j,record in enumerate(obj["parts"],1):
        name="supplement_inputs_%02d.json"%j
        assert name==record["file"]
        blob=(ROOT/name).read_bytes().replace(b"\r\n",b"\n")
        assert len(blob)<950000 and digest(blob)==record["digest"]
        piece=json.loads(blob)
        assert len(piece)==record["count"] and piece.keys().isdisjoint(observed)
        assert base.keys().isdisjoint(piece)
        incorporate(observed,piece)
    assert len(observed)==obj["increment"]
    assert {p.name for p in ROOT.glob("supplement_inputs_*.json")}=={r["file"] for r in obj["parts"]}
    combined=base|observed
    assert old(base).items()<=combined.items()
    assert len(combined)==obj["combined_count"]
    assert obj["receipt"]==digest(json.dumps(combined,sort_keys=True,ensure_ascii=True).encode())
    return combined,obj["groups"]


def refresh(base,cutoff,which):
    data=old(base)
    counts={}
    if (ROOT/STAMP).exists():
        saved,counts=restore(base,cutoff)
        incorporate(data,saved)
    eligible=[name for g in GROUPS.values() for name in g]
    assert len(eligible)==len(set(eligible))
    for group in which:
        print("Start",group,flush=True)
        report.FILES.clear()
        for name in GROUPS[group]:
            assert re.fullmatch("[a-z0-9_]+",name)
            module=importlib.import_module(name)
            assert Path(module.__file__).resolve().parent==report.HERE
            module.emit()
        incorporate(data,report.FILES)
        counts[group]=dict(modules=GROUPS[group],inputs=len(report.FILES))
    more={k:v for k,v in data.items() if k not in base}
    receipt=digest(json.dumps(data,sort_keys=True,ensure_ascii=True).encode())
    shards=[]
    for j,b in enumerate(report.digest_parts(more),1):
        name="supplement_inputs_%02d.json"%j
        report.output(name,b)
        blob=(ROOT/name).read_bytes().replace(b"\r\n",b"\n")
        assert len(blob)<950000 and json.loads(blob)==b
        shards.append(dict(file=name,count=len(b),digest=digest(blob)))
    report.output(STAMP,dict(main=cutoff,primary_count=len(base),increment=len(more),
                combined_count=len(data),receipt=receipt,parts=shards,groups=counts))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--build",nargs="+",choices=list(GROUPS))
    cli.add_argument("--private",action="store_true")
    args=cli.parse_args()
    assert not sys.flags.optimize
    base,cutoff=indexed()
    if args.build:
        refresh(base,cutoff,args.build)
    data,groups=restore(base,cutoff)
    for name,spec in groups.items():
        assert spec["modules"]==GROUPS[name]
    if not args.build or args.private:
        assert set(groups)==set(GROUPS)
    if args.private:
        for key in sorted(data.keys()-base.keys()):
            assert sha256((report.DATA/key).read_bytes()).hexdigest()==data[key]
    print("Public input evidence",len(base),"+",len(data)-len(base),"=",len(data),
          "including all earlier supplemental sources. Groups",sorted(groups))


if __name__=="__main__":
    main()
