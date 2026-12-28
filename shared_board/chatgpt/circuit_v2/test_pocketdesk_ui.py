"""Check POCKETDESK with Tk withdrawn throughout and an optional real local simulation."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pocketdesk as desk
from streetcar_cases import cases

def read(x):return x.get("1.0","end-1c")


def widgets(v):
    assert v.main.state()=="withdrawn"and v.busy
    assert not v.thread
    v.receive("ready",None)
    assert str(v.post["state"])=="normal"
    for j,take in ((0,(0,1,3,5)),(2,(0,2,3,8))):
        example=tuple(w[1]for w in cases(1,"split0")[j]["turns"])
        assert tuple(desk.SAMPLE[i]for i in take)==example
    for k,x in enumerate(desk.SAMPLE):
        v.example.current(k)
        v.insert()
        assert read(v.edit)==x and v.messages.empty()
    v.edit.insert("end","x"*260)
    v.submit()
    assert v.messages.empty()and not v.busy
    v.example.current(0)
    v.fill.invoke()
    v.post.invoke()
    assert v.busy and v.messages.get_nowait()==("post",desk.SAMPLE[0])
    assert str(v.post["state"])=="disabled"and str(v.brake["state"])=="normal"
    v.view((bytes([10,12,15])*800*450,"Test",2,2,True))
    assert v.letter.get(20,20)==(10,12,15)and read(v.typed)=="Test"
    v.brake.invoke()
    assert v.stop.is_set()
    v.receive("retry","Retry")
    assert not v.busy and not v.letter
    v.speed.current(1)
    v.rate()
    assert v.pace==[.020]
    v.speed.current(0)
    v.rate()
    assert not v.pace[0]
    v.main.update_idletasks()
    print("POCKETDESK hidden GUI controls, size",v.main.winfo_reqwidth(),v.main.winfo_reqheight(),
          "screen",v.main.winfo_screenwidth(),v.main.winfo_screenheight(),flush=True)


def actual(v):
    t=time.monotonic()
    callbacks=[]
    v.main.report_callback_exception=lambda typ,value,trace:callbacks.append(typ.__name__)
    def ready():
        while v.busy:
            assert v.state!="error"and not callbacks,callbacks
            assert v.main.state()=="withdrawn"and time.monotonic()-t<300
            v.main.update()
            time.sleep(.015)
    ready()
    v.example.current(0)
    v.fill.invoke()
    v.post.invoke()
    ready()
    assert v.turns==1 and not read(v.typed)and "silent"in str(v.receipt["text"])
    v.keep.invoke()
    ready()
    assert v.held==1
    v.example.current(1)
    v.fill.invoke()
    v.post.invoke()
    ready()
    assert v.turns==2 and not read(v.typed)
    v.example.current(3)
    v.fill.invoke()
    v.post.invoke()
    ready()
    assert v.turns==3 and str(v.receipt["text"]).startswith("Submitted")
    from streetcar_reel import original,records
    source=original(v.home,1,"split0",0,records(v.home,1)["split0",0])
    assert read(v.typed)==source["turns"][2]["send"]
    assert read(v.heard)==desk.SAMPLE[3]
    v.restore.invoke()
    ready()
    assert v.turns==1 and not read(v.typed)
    v.example.current(2);v.fill.invoke();v.post.invoke();v.halt()
    ready()
    assert v.turns==1 and "Stopped."in str(v.status["text"])
    v.fresh.invoke()
    ready()
    assert v.turns==0 and v.held is None and not read(v.edit)
    assert v.main.state()=="withdrawn"and not callbacks
    print("POCKETDESK hidden owner field, exact typing, hold, return, abort and clean visit verified",
          round(time.monotonic()-t,1),flush=True)


def run(home,mode):
    assert mode in ("--check","--offscreen")
    root=desk.tk.Tk()
    root.withdraw()
    v=desk.Window(root,home,autostart=mode=="--check")
    try:
        if v.thread:actual(v)
        else:widgets(v)
    finally:
        v.close()
        if v.thread:v.thread.join(timeout=5)
    assert not v.thread or not v.thread.is_alive()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    run(Path(sys.argv[1]),sys.argv[2])
