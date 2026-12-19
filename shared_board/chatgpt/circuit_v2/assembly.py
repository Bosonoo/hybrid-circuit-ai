"""Resolve the saved transition from its own training stamp, never a filename."""
import checkpoint as ck
from companion import Circuit
from clocked import Grounded
from actuator import Actuator
import terminal
from rehearse import ARMS


def architecture(stage):
    if stage in ("small","smoke","pilot"):
        return Circuit
    if stage in ("rehearse_settle","rehearse_pupil","rehearse_steady"):
        from steady import Settle,Pupil,Steady
        return dict(settle=Settle,pupil=Pupil,steady=Steady)[stage[9:]]
    if stage in ("rehearse_patient","rehearse_brush"):
        from sustain import Patient,Brush
        return Patient if stage=="rehearse_patient" else Brush
    if stage=="rehearse_credible":
        from credible import Credible
        return Credible
    if stage=="rehearse_land":
        from land import Land
        return Land
    if stage in ("rehearse_scaleback","rehearse_scaleland"):
        from scale_back import ScaleBack,ScaleLand
        return ScaleBack if stage=="rehearse_scaleback" else ScaleLand
    if stage=="rehearse_pedestal":
        from quorum import Pedestal
        return Pedestal
    if stage=="rehearse_quorum":
        from quorum import Quorum
        return Quorum
    if stage.startswith("rehearse_bellr_"):
        from bell_retry import CHOICES
        return CHOICES[stage.removeprefix("rehearse_bellr_")]
    if stage.startswith("rehearse_bell_"):
        from bell import CHOICES
        return CHOICES[stage.removeprefix("rehearse_bell_")]
    if stage in ("rehearse_leaf","rehearse_rollback","rehearse_pagestop"):
        from leaf import TESTS
        return TESTS[stage.removeprefix("rehearse_")]
    if stage in ("rehearse_reopen","rehearse_clause"):
        from clause import CANDIDATES
        return CANDIDATES[stage.removeprefix("rehearse_")]
    if stage in ("rehearse_shunt","rehearse_pauseall"):
        from shunt import Shunt,PauseAll
        return Shunt if stage=="rehearse_shunt" else PauseAll
    import successors
    if stage in ("rehearse_"+k for k in successors.LATER):
        return successors.implementations()[stage.removeprefix("rehearse_")]
    if stage in ("rehearse_lantern","rehearse_halo"):
        from lantern import Lantern,Halo
        return Lantern if stage=="rehearse_lantern" else Halo
    if stage=="rehearse_inflect":
        from inflect import Inflect
        return Inflect
    if stage=="rehearse_relax":
        from relax import Relax
        return Relax
    if stage=="rehearse_restate":
        from restate import Restate
        return Restate
    if stage in ("rehearse_salute","rehearse_greet"):
        from salute import Salute
        return Salute
    if stage in ("rehearse_case","rehearse_caser"):
        from reconnect import Relink
        return Relink
    if stage in ("rehearse_reline","rehearse_relink"):
        from reconnect import CHOICES
        return CHOICES[stage.removeprefix("rehearse_")]
    if stage=="rehearse_doubt":
        from doubt import Doubt
        return Doubt
    if stage=="rehearse_tether":
        from tether import Tether
        return Tether
    if stage=="rehearse_folio":
        from folio import Folio
        return Folio
    if stage=="rehearse_signet":
        from signet import Signet
        return Signet
    if stage=="rehearse_prefacer":
        from preface import Once
        return Once
    if stage=="rehearse_preface":
        from preface import Preface
        return Preface
    if stage=="rehearse_recent":
        from sift_recent import Recent
        return Recent
    if stage=="rehearse_sift":
        from sift import Sift
        return Sift
    if stage.startswith("rehearse_accord_"):
        from accord import CHOICES
        return CHOICES[stage.removeprefix("rehearse_accord_")]
    if stage.startswith("rehearse_deferafter_"):
        from defer_after import CHOICES
        return CHOICES[stage.removeprefix("rehearse_deferafter_")]
    if stage.startswith("rehearse_defer_"):
        from defer_cell import CHOICES
        return CHOICES[stage.removeprefix("rehearse_defer_")]
    if stage=="rehearse_postmark":
        from postmark import Postmark
        return Postmark
    if stage=="rehearse_trailline":
        from trail_memory import LineTrail
        return LineTrail
    if stage=="rehearse_trail":
        from trail_memory import Trail
        return Trail
    if stage=="rehearse_thread":
        from thread_memory import Thread
        return Thread
    if stage in ("rehearse_coast","rehearse_blink"):
        from blink import Coast,Blink
        return Coast if stage=="rehearse_coast" else Blink
    if stage=="rehearse_glance":
        from glance import Glance
        return Glance
    if stage=="rehearse_roundtrip":
        from round_trip import RoundTrip
        return RoundTrip
    if stage=="rehearse_follow":
        from follow import Follow
        return Follow
    if stage=="rehearse_voice":
        from voice import Voice
        return Voice
    if stage=="rehearse_checkedcard":
        from checked_card import CheckedCard
        return CheckedCard
    if stage=="rehearse_relay":
        from relay import Relay
        return Relay
    if stage=="rehearse_rest":
        from rest_hand import Rest
        return Rest
    if stage=="rehearse_visor":
        from visor import Visor
        return Visor
    if stage=="rehearse_mail":
        from mail_hand import Mail
        return Mail
    if stage in ("rehearse_dock","rehearse_quill","rehearse_nib"):
        from seam import Dock
        return Dock
    if stage in ("rehearse_seam","rehearse_hinge"):
        from seam import Seam,Hinge
        return Seam if stage=="rehearse_seam" else Hinge
    if stage=="rehearse_dial":
        from dial import Dial
        return Dial
    if stage=="rehearse_compare":
        from compare_hand import Compare
        return Compare
    if stage=="rehearse_open":
        from fourth_line import Open
        return Open
    if stage=="rehearse_arrive":
        from arrive import Arrive
        return Arrive
    if stage=="rehearse_related":
        from related import Related
        return Related
    if stage=="rehearse_distinguish":
        from distinguish import Distinguish
        return Distinguish
    if stage=="rehearse_width":
        from width import Width
        return Width
    if stage=="rehearse_backoff":
        from backoff import Backoff
        return Backoff
    if stage=="rehearse_reflect":
        from reflect import Reflect
        return Reflect
    if stage=="rehearse_contacttime":
        from contact_time import ContactTime
        return ContactTime
    if stage=="rehearse_scriber":
        from scriber import Scriber
        return Scriber
    if stage=="rehearse_scribe":
        from scribe import Scribe
        return Scribe
    if stage=="rehearse_mirror":
        from mirror import Mirror
        return Mirror
    if stage=="rehearse_kernel":
        from kernel_view import Kernel
        return Kernel
    if stage in ("rehearse_quietink","rehearse_phrase"):
        from quiet_ink import QuietInk
        return QuietInk
    if stage in ("rehearse_vista","rehearse_room"):
        from vista import Vista,Room
        return Vista if stage=="rehearse_vista" else Room
    if stage=="rehearse_union":
        from union_model import Union
        return Union
    if stage=="rehearse_focal":
        from focal import Focal
        return Focal
    if stage=="rehearse_phase_view":
        from phase_field import Neighbour
        return Neighbour
    if stage=="rehearse_sizes":
        from pane_sizes import Sized
        return Sized
    if stage=="rehearse_frame":
        from pane_field import Frame
        return Frame
    if stage=="rehearse_unique":
        from unique_light import Unique
        return Unique
    if stage in ("rehearse_lead","rehearse_range"):
        from lead import Lead
        return Lead
    if stage in ("rehearse_rejoin","rehearse_erased"):
        from rejoin import Rejoin,Erased
        return Rejoin if stage=="rehearse_rejoin" else Erased
    if stage in ("rehearse_mature","rehearse_recent_speed"):
        from mature import Mature,RecentSpeed
        return Mature if stage=="rehearse_mature" else RecentSpeed
    if stage=="rehearse_deliberate":
        from local_order import Deliberate
        return Deliberate
    if stage=="rehearse_independent":
        from independent import Independent
        return Independent
    if stage=="rehearse_pending":
        from pending import Pending
        return Pending
    if stage=="rehearse_witness":
        from witness import Witness
        return Witness
    if stage=="rehearse_two":
        from two_paint import Two
        return Two
    if stage=="rehearse_cadence":
        from word_clock import Cadence
        return Cadence
    if stage=="rehearse_series_order":
        from series_order import Ordered
        return Ordered
    if stage in ("rehearse_ground","rehearse_easel"):
        from ground import Ground,Easel
        return Easel if stage=="rehearse_easel" else Ground
    if stage in ("rehearse_afterimage","rehearse_studio40"):
        from afterimage import Afterimage,Studio40
        return Afterimage if stage=="rehearse_afterimage" else Studio40
    if stage in ("rehearse_direct16","rehearse_direct40"):
        from analog import Direct16,Direct40
        return Direct16 if stage=="rehearse_direct16" else Direct40
    if stage in ("rehearse_spread","rehearse_hush"):
        from chipview import Spread,Hush
        return Hush if stage=="rehearse_hush" else Spread
    if stage=="rehearse_gallery":
        from house import Gallery
        return Gallery
    if stage=="rehearse_assent":
        from assent import Assent
        return Assent
    if stage in ("rehearse_prism","rehearse_glass"):
        from prism import Prism,Glass
        return Prism if stage=="rehearse_prism" else Glass
    if stage=="rehearse_centered":
        from alias_center import Centered
        return Centered
    if stage=="rehearse_alias":
        from alias_memory import Alias
        return Alias
    if stage in ("rehearse_shadewell","rehearse_lumen"):
        from rimlight import Lumen,ShadeWell
        return Lumen if stage=="rehearse_lumen" else ShadeWell
    if stage=="rehearse_flow":
        from flow import Flow
        return Flow
    if stage in ("rehearse_paperlight","rehearse_bounded","rehearse_studio"):
        from paperlight import PaperLight,Bounded,Studio
        return {"rehearse_paperlight":PaperLight,"rehearse_bounded":Bounded,"rehearse_studio":Studio}[stage]
    if stage in ("rehearse_rearm","rehearse_grant","rehearse_cross"):
        from rearm import Rearm,Grant,Cross
        return {"rehearse_rearm":Rearm,"rehearse_grant":Grant,"rehearse_cross":Cross}[stage]
    if stage=="rehearse_desk":
        from desk import Desk
        return Desk
    if stage=="rehearse_fine":
        from fine import Fine
        return Fine
    if stage in ("rehearse_content","rehearse_open_input"):
        from content import Content,Open
        return Content if stage=="rehearse_content" else Open
    if stage=="rehearse_agreement":
        from agreement import Agreement
        return Agreement
    if stage=="rehearse_proof":
        from paint_proof import Proof
        return Proof
    if stage=="rehearse_surround":
        from surround import Surround
        return Surround
    if stage=="rehearse_duet":
        from duet import Duet
        return Duet
    if stage in ("rehearse_coat","rehearse_concord"):
        from coat import Coat
        return Coat
    if stage in ("rehearse_well","rehearse_curve_end"):
        from well import Well
        return Well
    if stage=="rehearse_gamut":
        from gamut import Gamut
        return Gamut
    if stage=="rehearse_ink_current":
        from ink_current import Pigment
        return Pigment
    if stage=="rehearse_hue_margin":
        from hue_margin import Margin
        return Margin
    if stage=="rehearse_local_ease":
        from local_ease import Local
        return Local
    if stage=="rehearse_hue":
        from hue import Hue
        return Hue
    if stage=="move":
        return Grounded
    if stage=="buttons":
        return Actuator
    if stage=="rehearse_aperture":
        from aperture import Aperture
        return Aperture
    if stage=="rehearse_wide_aperture":
        from aperture import WideAperture
        return WideAperture
    if stage=="rehearse_typing":
        from keystroke import Writer
        return Writer
    if stage=="rehearse_focus":
        from focus import Focus
        return Focus
    if stage=="rehearse_bipolar":
        from focus import Bipolar
        return Bipolar
    if stage=="rehearse_page":
        from page import Page
        return Page
    if stage=="rehearse_shade":
        from shade import Shade
        return Shade
    if stage=="rehearse_varied":
        from varied_print import Varied
        return Varied
    if stage=="rehearse_echo":
        from optical_links import Echo
        return Echo
    if stage in ("rehearse_detail","rehearse_still"):
        from combine import Detail,Still
        return Detail if stage=="rehearse_detail" else Still
    if stage=="rehearse_ease":
        from ease import Ease
        return Ease
    if stage=="rehearse_wave_tight":
        from tight_wave import Tight
        return Tight
    if stage=="rehearse_wave":
        from wave_field import Wave
        return Wave
    if stage=="rehearse_refocus":
        from refocus import Refocus
        return Refocus
    if stage=="rehearse_draft":
        from draft import Draft
        return Draft
    if stage=="rehearse_affirm":
        from affirm import Affirm
        return Affirm
    if stage=="rehearse_unshade":
        from unshade import Unshade
        return Unshade
    if stage in ("rehearse_linked","rehearse_axis"):
        from linked import Linked,Axis
        return Linked if stage=="rehearse_linked" else Axis
    if stage=="rehearse_barrier":
        from barrier import Barrier
        return Barrier
    if stage=="rehearse_bearing":
        from bearing import Bearing
        return Bearing
    if stage=="rehearse_pen":
        from pen import Pen
        return Pen
    if stage=="rehearse_turn":
        from turn import Turn
        return Turn
    if stage=="rehearse_weave":
        from weave import Weave
        return Weave
    if stage=="rehearse_delta":
        from residual import Residual
        return Residual
    if stage=="rehearse_colour":
        from colour import Dye
        return Dye
    if stage=="rehearse_rise":
        from rise import Rise
        return Rise
    if stage=="rehearse_split":
        from inhibit import Separate
        return Separate
    if stage=="rehearse_local":
        from inhibit import Local
        return Local
    if stage=="rehearse_power":
        from word_power import Evidence
        return Evidence
    if stage=="rehearse_words":
        from word_contact import Instructions
        return Instructions
    if stage=="rehearse_phase":
        from key_phase import Phased
        return Phased
    if stage=="pulse_margin":
        from tile_margin import Margin
        return Margin
    if stage=="pulse_tiles":
        from tile_eye import Tiled
        return Tiled
    if stage=="pulse_coincidence":
        from coincidence import Coincident
        return Coincident
    if stage=="pulse_border":
        from radius import Border
        return Border
    if stage=="pulse_join":
        from joined import Joined
        return Joined
    if stage=="pulse_fresh":
        from fresh_pressure import Fresh
        return Fresh
    if stage=="pulse_peak":
        from shared_peak import Paired
        return Paired
    if stage=="pulse_settle":
        from settle import Settled
        return Settled
    if stage=="rehearse_print":
        from print_fit import Adapted
        return Adapted
    if stage=="rehearse_sampled":
        from decouple import Sampled
        return Sampled
    if stage in ("rehearse_pulse","rehearse_mix","pulse_newton","pulse_balanced"):
        from pulse import Pulse
        return Pulse
    if stage=="tap":
        return terminal.Terminal
    if stage.startswith("rehearse_") and stage[9:] in ARMS:
        return ARMS[stage[9:]]
    raise ValueError("Unregistered checkpoint stage "+stage)


def load(item,device):
    import torch
    from page import PaperState
    with torch.serialization.safe_globals([PaperState]):
        d=terminal.read(item)
    seed=d["config"]["seed"]
    ck.initialise(seed)
    cls=architecture(d["config"]["stage"])
    net=cls(seed)
    net.load_state_dict(d["model"],strict=True)
    net.core.refresh()
    return net.to(device).eval(),d
