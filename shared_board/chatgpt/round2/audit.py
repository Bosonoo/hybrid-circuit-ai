"""Recompute the public reports without any training files, model weights or live services."""
import argparse
from contextlib import redirect_stdout
import io
from pathlib import Path
import os
import runpy
import sys

HERE = Path(__file__).resolve().parent
SCRIPTS = {
    "L1":"report", "L1R":"rescore", "LX":"readback", "N1":"night_report",
    "SX":"switches", "P1":"places_report", "P1R":"links_report", "PX":"places_probe",
    "J1":"joint_report", "J1R":"steady_report", "JX":"handover", "D1":"pen_report",
    "D1R":"sketch_report", "DX":"polarity", "M1":"picture_report", "M1R":"caption_report",
    "E1":"eye_report", "E1R":"last_report", "W1":"project_report", "W1R":"polish_report",
    "F1":"refer_report", "F1R":"contrast_report", "I1":"integrated_report", "K1":"deliver_report",
    "IX":"interference_report", "I1R":"mix_report", "H1":"alias_report", "Q1":"social_report",
    "O1":"spatial_report", "O1R":"position_report", "OX":"page_report", "OY":"strength_report", "HX":"chain_report", "N2":"silent_report", "H1R":"direct_report",
    "N2R":"activity_report", "Y1":"route_report", "Y1R":"modulate_report", "YX":"orientation_report", "YC":"transition_report", "HD":"reach_report", "HP":"write_report",
    "Z1":"compose_report", "Z1R":"compose_again_report", "ZX":"compose_trace_report", "TH":"topic_report", "TA":"anonymous_report", "J2":"contact_report", "J2R":"pressure_report",
    "HC":"meaning_report", "HCR":"separate_report", "HV":"length_report", "HZ":"constraint_report", "QA":"blend_report", "Q1R":"varied_report", "QX":"wording_report", "A1b":"guest_bound", "A1":"guest_report", "R1":"reply_report", "R1R":"echo_report", "B1p":"candidate_speed", "B1c":"visit_report", "B1n":"candidate_dawn",
    "B1x":"second_report", "B1f":"candidate_recall", "B1":"candidate_report", "B1v":"after_report", "K2":"tap_report", "B1t":"typing_report", "B1i":"interrupt_report", "B1s":"resume_report", "V2b":"several_limit", "V2":"several_report", "VX":"several_cross_report", "CA1":"cascade_report", "CAB":"pulse_pair_report", "CAH":"cascade_paths_report", "CA1R":"linger_prior", "CAD":"linger_report", "CADx":"portability_report", "CAR":"rejoin_report", "CAM":"pulse_routes_report", "CAJ":"pulse_depth_report", "CAT":"pulse_time_report", "CAV":"pulse_exit_report", "CAS":"pulse_sign_report", "CAQ":"pulse_noise_report", "CP1":"chain_pulse_report", "CPT":"chain_time_report", "CPX":"chain_switch_report", "CPJ":"pulse_vote_report", "CPD":"trace_parts_report", "CPB":"branch_current_report", "CPa":"path_desk_report", "CP1R":"answer_time_report", "FP1":"fixed_signal_report", "CW1":"word_report", "CW1R":"word_again_report", "DW1":"world_report", "PW1":"pulse_world_report", "PW1R":"pulse_local_report", "PWa":"pulse_desk_report", "PWb":"wire_desk_report", "PWE":"pulse_edits_report", "PWX":"pulse_select_report", "PWN":"pulse_names_report", "PWF":"pulse_frequency_report", "BN1":"binding_report", "DW1R":"world_turn_report", "DPX":"world_probes", "DPY":"world_direction_report", "DPA":"picture_compare_report","DPT":"first_error", "PVR":"device_replay", "PVS":"replay_scores_report", "AX":"guest_cross_report",
}


def verify(names):
    if not __debug__:
        raise RuntimeError("Checks require assertions. Run without Python optimisation.")
    absent = HERE.parent/"unused-audit-path"
    assert not absent.exists()
    os.environ["CIRCUIT_WORK"] = str(absent)
    before = set((HERE/"results").glob("**/*"))
    if "Q1" in names:
        sys.argv = ["social_numeric.py"]
        with redirect_stdout(io.StringIO()):
            runpy.run_path(str(HERE/"social_numeric.py"),run_name="__main__")
        print("Q1 arithmetic checked",flush=True)
    for name in names:
        path = HERE/(SCRIPTS[name]+".py")
        assert (HERE/f"pass_marks_{name}.txt").exists() and (HERE/"results"/name).is_dir()
        sys.argv = [str(path)]
        with redirect_stdout(io.StringIO()):
            runpy.run_path(str(path),run_name="__main__")
        print(name,"checked",flush=True)
    assert before==set((HERE/"results").glob("**/*")) and not absent.exists()
    print("Verified",len(names),"reports from the public evidence. No models or practice files read.")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="*",help="No arguments checks all completed experiments")
    args = ap.parse_args()
    complete = {p.name for p in (HERE/"results").iterdir() if p.is_dir()}
    assert complete<=set(SCRIPTS)|{"M1Rf","W1Rf","E1Rf"}
    requested = args.names or [k for k in SCRIPTS if k in complete]
    verify(requested)
