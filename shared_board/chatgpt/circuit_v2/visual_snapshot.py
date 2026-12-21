"""Add finished visual and memory measurements to a full report in progress.

Run after a successful full count. Never silently replace a different input
digest. The full report still controls all unrelated experiments.
"""
from pathlib import Path
import sys
import hashlib
import json

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import envelope_scores
import hold_scores
import stay_scores
import diode_scores
import dioder_scores
import even_scores
import keyway_scores
import keywayr_scores
import galley_scores
import galleyr_scores
import waymark_scores
import jot_scores,jotlex_scores,jotr_scores,jotrlex_scores
import refrain_scores
import imprint_scores
import tableau_scores
import tableau_scope,tableaur_scores,abacus_scores,nickname_scores,patience_scores,spindle_scores,satchel_scores,keeper_scores,secondask_scores,daybook_scores,loft_scores,typecase_scores,district_scores,pressrun_scores,place_scores,rollcall_scores,freshink_scores,quarters_scores,quarterss_scores,districtr_scores,tidemark_scores,weft_scores,swatch_scores,weftr_scores,doorway_scores,shutter_scores,doorwayr_scores,orchard_scores,tapestry_scores,bookplate_scores,interline_scores,bookplater_scores,penname_scores,orchard_stop_scores,aside_scores,motive_scores,orchard_echo_scores,orchard_restarts_scores,canopy_scores,parlance_scores,motiver_scores,stationery_scores,hinge_scores,liftoff_scores,stationeryr_scores,awning_scores,residue_scores,frieze_scores,caravan_scores,caravanr_scores,hinge_local_scores,switchyard_scores,crosswire_scores,almanac_scores,sundial_scores,linkage_scores,transpose_scores,compass_scores,escrow_scores,lightbox_scores,almanacr_scores,truepoint_scores,forum_scores,draftmark_scores,compassr_scores,sundialr_scores,longview_scores,lightboxr_scores,quarto_desk_scores,ligature_scores,ligature_trace,ligaturer_scores,quarto_reach_scores,dovetail_scores,dovetailr_scores,parlour_scores,ferry_scores,ferryr_scores,tailpiece_scores,tailpress_scores,tailpress_focus_scores,filament_scores,feedback_scores,signpost_scores,foothold_scores,firstsound_scores,signpostr_scores,wholeword_scores,notepad_scores,wordtrace_scores,absence_scores,afterimage_scores,citation_scores,paraphrase_scores,dilution_scores,rails_scores,steward_scores,byline_scores,lookback_scores,consult_scores,consultr_scores,reopen_scores,coda_scores,certainty_scores,relevance_scores,codalength_scores,codar_scores,selfread_scores,leafmark_scores,selfreadr_scores,meter_scores,crosscurrent_scores,hesitate_scores,firststop_scores,viewgate_scores,hesitater_scores,booklight_scores,everyquestion_scores,papertrail_scores,invite_scores,footnote_scores,telltale_scores,surprise_scores,surpriser_scores,twins_scores,inviter_scores,carbon_scores,sidenote_scores,faintink_scores,underprint_scores,ownvoice_scores,earmark_scores,earmark_desk_scores,range_scores,earmarkr_scores,earmarkr_desk_scores,samepage_scores,caveat_scores,caveat_desk_scores,parchment_scores,caveatr_scores,caveatr_desk_scores,foldback_scores,parchment_desk_scores,backwash_scores,curtain_scores,inset_scores,sidetrack_scores,insetr_scores,quartet_scores,verb_scores,pinmap_scores,remit_scores,haven_scores,haven_desk_scores,secondlook_scores,polarity_scores,turnback_scores,polarityr_scores,rebound_scores,selfname_scores,autograph_scores,marginalia_scores,amend_scores,codicil_scores,comma_scores,inkwell_scores,inkwellr_scores,revisit_scores,autographr_scores,nextline_scores,marginaliar_scores,violin_scores,portage_scores,provenance_scores,waterline_scores,tripwire_scores,giftbox_scores,authorship_scores,casebook_scores,quotation_scores,midstream_scores,sidelight_scores,lampmark_scores,sidelightr_scores,authorship_prefix_scores,scriptorium_scores,sidelightr_read_scores,penlift_scores,sightline_scores,moment_scores
import spacebar_scores
import carry_scores
import letterprint
import ribbon_history
import ribbon_repeat
import ribbon_page_scores
import lasttap_scores
import junction_scores


def refresh(only=None):
    home=report.HERE/"metrics"
    index=json.loads((home/"measurement_index.json").read_bytes())
    prior={}
    for key,row in index.items():
        b=(home/key).read_bytes()
        assert hashlib.sha256(b.replace(b"\r\n",b"\n")).hexdigest()==row["sha256"]
        data=json.loads(b)
        assert len(data)==row["count"] and prior.keys().isdisjoint(data)
        prior.update(data)
    report.FILES.clear()
    selected=set()
    for module in (envelope_scores,hold_scores,stay_scores,diode_scores,dioder_scores,even_scores,keyway_scores,keywayr_scores,galley_scores,galleyr_scores,waymark_scores,jot_scores,jotlex_scores,jotr_scores,jotrlex_scores,refrain_scores,imprint_scores,tableau_scores,tableau_scope,tableaur_scores,abacus_scores,nickname_scores,patience_scores,spindle_scores,satchel_scores,keeper_scores,secondask_scores,daybook_scores,loft_scores,typecase_scores,district_scores,pressrun_scores,place_scores,rollcall_scores,freshink_scores,quarters_scores,quarterss_scores,districtr_scores,tidemark_scores,weft_scores,swatch_scores,weftr_scores,doorway_scores,shutter_scores,doorwayr_scores,orchard_scores,tapestry_scores,bookplate_scores,interline_scores,bookplater_scores,penname_scores,orchard_stop_scores,aside_scores,motive_scores,orchard_echo_scores,orchard_restarts_scores,canopy_scores,parlance_scores,motiver_scores,stationery_scores,hinge_scores,liftoff_scores,stationeryr_scores,awning_scores,residue_scores,frieze_scores,caravan_scores,caravanr_scores,hinge_local_scores,switchyard_scores,crosswire_scores,almanac_scores,sundial_scores,linkage_scores,transpose_scores,compass_scores,escrow_scores,lightbox_scores,almanacr_scores,truepoint_scores,forum_scores,draftmark_scores,compassr_scores,sundialr_scores,longview_scores,lightboxr_scores,quarto_desk_scores,ligature_scores,ligature_trace,ligaturer_scores,quarto_reach_scores,dovetail_scores,dovetailr_scores,parlour_scores,ferry_scores,ferryr_scores,tailpiece_scores,tailpress_scores,tailpress_focus_scores,filament_scores,feedback_scores,signpost_scores,foothold_scores,firstsound_scores,signpostr_scores,wholeword_scores,notepad_scores,wordtrace_scores,absence_scores,afterimage_scores,citation_scores,paraphrase_scores,dilution_scores,rails_scores,steward_scores,byline_scores,lookback_scores,consult_scores,consultr_scores,reopen_scores,coda_scores,certainty_scores,relevance_scores,codalength_scores,codar_scores,selfread_scores,leafmark_scores,selfreadr_scores,meter_scores,crosscurrent_scores,hesitate_scores,firststop_scores,viewgate_scores,hesitater_scores,booklight_scores,everyquestion_scores,papertrail_scores,invite_scores,footnote_scores,telltale_scores,surprise_scores,surpriser_scores,twins_scores,inviter_scores,carbon_scores,sidenote_scores,faintink_scores,underprint_scores,ownvoice_scores,earmark_scores,earmark_desk_scores,range_scores,earmarkr_scores,earmarkr_desk_scores,samepage_scores,caveat_scores,caveat_desk_scores,parchment_scores,caveatr_scores,caveatr_desk_scores,foldback_scores,parchment_desk_scores,backwash_scores,curtain_scores,inset_scores,sidetrack_scores,insetr_scores,quartet_scores,verb_scores,pinmap_scores,remit_scores,haven_scores,haven_desk_scores,secondlook_scores,polarity_scores,turnback_scores,polarityr_scores,rebound_scores,selfname_scores,autograph_scores,marginalia_scores,amend_scores,codicil_scores,comma_scores,inkwell_scores,inkwellr_scores,revisit_scores,autographr_scores,nextline_scores,marginaliar_scores,violin_scores,portage_scores,provenance_scores,waterline_scores,tripwire_scores,giftbox_scores,authorship_scores,casebook_scores,quotation_scores,midstream_scores,sidelight_scores,lampmark_scores,sidelightr_scores,authorship_prefix_scores,scriptorium_scores,sidelightr_read_scores,penlift_scores,sightline_scores,moment_scores,spacebar_scores,carry_scores,letterprint,ribbon_history,ribbon_repeat,ribbon_page_scores,lasttap_scores,junction_scores):
        if only is None or module.__name__ in only:
            selected.add(module.__name__)
            module.emit()
    if only is not None:
        assert selected==set(only),set(only)-selected
    assert all(prior.get(k,v)==v for k,v in report.FILES.items())
    report.FILES.update(prior)
    report.manifest()
    print("Input records",len(prior),"to",len(report.FILES))


if __name__=="__main__":
    refresh()
