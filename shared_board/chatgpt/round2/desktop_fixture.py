"""B1 preview checks. Only fabricated weights and memory buffers. No written session."""
from pathlib import Path
import sys
from io import BytesIO
from unittest.mock import patch
import torch
import tkinter as tk

sys.path.insert(0,str(Path(__file__).resolve().parent))
from candidate_desktop import (DEFAULT,CompanionWindow,Desk,check_ui,check_file,
                               display_name,setup,WORK)
from candidate_model import Circuit,encode,unpack
from project import Spoken
from lessons import load_json
from silent_night import digest


def exercise(root,name,c):
    net = Circuit(name[0],c,501).eval()
    agent = Desk(*unpack(encode(name,net,c)))
    ui = CompanionWindow(root,agent,DEFAULT/(name+".pt"))
    try:
        assert root.state()=="withdrawn" and not ui.quick
        check_ui(ui)
        ui.change("buttons")
        b = ui.board
        at = torch.tensor([b.centres[2].tolist()]).float()
        events = [(at,torch.tensor([v])) for v in [False,True,True,False]]
        with patch.object(agent,"tick",side_effect=events):
            b.advance(4)
            ui.show()
        assert b.releases==[2] and b.presses==1 and "blue" in ui.hint["text"]
        ui.change("paper")
        ui.fill("ABC DEF.")
        ui.send()
        assert ui.agent.state.gram.any()
        before = agent.id,digest(agent.state._asdict())

        def test_save(file,obj):
            check_file(file)
            assert set(obj)=={"format","name","model","lex","inp","fingerprint"}
            with BytesIO() as buf:
                torch.save(obj,buf)
                fresh = Desk(*unpack(torch.load(BytesIO(buf.getvalue()),weights_only=True)))
            assert fresh.name==name
            assert fresh.id!=before[0] and not fresh.state.gram.any()
            assert display_name(file).startswith("Learned ")
            return fresh.id

        with patch.object(ui,"proceed",return_value=False):
            ui.sleep()
        assert before==(agent.id,digest(agent.state._asdict()))
        with patch.object(ui,"proceed",return_value=True):
            with patch("candidate_model.save_model",side_effect=OSError):
                ui.sleep()
            assert before==(agent.id,digest(agent.state._asdict()))
            with patch("candidate_model.save_model",side_effect=test_save):
                ui.sleep()
        assert agent.id!=before[0] and not agent.state.gram.any()
        assert ui.memory.name==agent.id and ui.version.startswith("Learned ")
        assert root.state()=="withdrawn"
        print(name,"press and release, cancellation, failed save, verified version and empty state checked")
    finally:
        ui.close()


if __name__=="__main__":
    setup("cpu")
    c = Spoken(load_json(WORK/"practice.json"))
    for label in ("C1","G1"):
        win = tk.Tk()
        win.withdraw()
        exercise(win,label,c)
