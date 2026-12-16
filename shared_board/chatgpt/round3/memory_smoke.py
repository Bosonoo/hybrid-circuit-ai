"""R3ZS. Exercise the actual controls without using the OS desktop."""
import tempfile
import time
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import memory_session as engine
from long_visit import save
from memory_chat import SAMPLES


def controls(view):
    start = view.model.dump()
    assert engine.trace("ru: 6688") == ((0,0),(1,0),(2,0),(2,-1),(2,-2))
    assert engine.trace("a shape") == () and engine.trace("ru: 6655") == ()
    for bad in (start[:-1], start+b"?", start[:100]+bytes([start[100]^1])+start[101:],
                start[:14]+bytes([start[14]^1])+start[15:]):
        try:
            view.model.restore(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Damaged state was accepted")
        assert view.model.dump() == start
    for s in ("", "a"*81, "First\nNext", "7", "a"*13, "z "*17):
        try:
            view.model.reply(s)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid message was accepted")
        assert view.model.dump() == start

    home = engine.HOME
    test_root = home / "R3ZS"
    test_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=test_root) as t:
        engine.HOME = Path(t)
        try:
            buttons = {b.cget("text"): b for b in view.actions}
            assert len(buttons) == 10
            press = lambda label: buttons[label].invoke()
            record = []
            def send(label):
                press(label)
                assert view.entry.get()
                press("Send")
                deadline = time.monotonic()+30
                while view.pending is not None:
                    assert time.monotonic() < deadline
                    view.root.update()
                    view.root.tk.call("after", 5)
                assert not view.entry.get()
                assert "failed" not in view.info.get()
                rows = view.log.get("1.0", "end").strip().splitlines()
                record.append(dict(button=label, question=dict(SAMPLES)[label],
                                   reply=rows[-1], capped="limit" in view.info.get()))
            press("Resume latest")
            assert "No saved" in view.info.get()
            send("Teach a name")
            send("Ask about it")
            send("Correct a fact")
            send("Plan a picture")
            press("Save")
            saved = view.model.dump()
            assert saved != start
            send("Follow up")
            ref = view.model.dump()
            press("New")
            assert view.model.dump() == start
            press("Resume latest")
            assert view.model.dump() == saved
            send("Follow up")
            assert view.model.dump() == ref and record[-1] == record[-2]
            send("Draw from memory")
            assert view.path or not engine.trace(record[-1]['reply'])
            for w, h in ((150, 110), (250, 220), (320, 330)):
                view.board.configure(width=w, height=h)
                view.root.update_idletasks()
                from local_chat import display
                display(view.board, view.path)
                assert len(view.board.find_all()) >= len(view.path)
            files = list(Path(t).rglob("*.cstate"))
            assert len(files) == 1 and files[0].read_bytes() == saved
            result = dict(tag=view.model.tag, layer=view.model.layer, messages=record,
                          buttons=sorted(buttons), bad_inputs=6, bad_files=4,
                          state_bytes=view.model.size, file_bytes=len(start), saved_state_parity=True,
                          reply_state_parity=True, pen_steps=max(0,len(view.path)-1), render_checks=3)
            if view.model.tag == "C1" and view.model.layer == "Z":
                save("results/R3ZS/interface.json", result)
            print("controls ok", result, flush=True)
        finally:
            engine.HOME = home
            view.close()
