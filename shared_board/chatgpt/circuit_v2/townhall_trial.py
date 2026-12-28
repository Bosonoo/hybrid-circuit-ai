"""TOWNHALL. Try a synthetic conversation on CPU. No OS control, external calls or transcript log."""
from pathlib import Path
import argparse,csv,re,secrets,shutil,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import townhall_cell as model

EXAMPLES=("ask","act","switch","quiet","split")
STATE=re.compile(r"([a-f0-9]{20})\.([a-f0-9]{64})")
GUIDE="""TOWNHALL   |   Offline research writer   |   Synthetic text only
Use short English lines with letters and ordinary punctuation. Some words
are unsupported. Replies are experimental and may repeat training language.
No example is needed. Try your own lines or :demo ask on a fresh visit.
:demo ask / act / switch / quiet / split    Run a synthetic example
:new    Start a different visit       :quit    Close without saving
:save   Save numerical state only     :load ID    Resume in a new visit
:help   Show these commands. No text is logged by the program.
"""


def reference(seed):
    folder=Path(__file__).resolve().parent/"metrics"
    found=[]
    for item in sorted(folder.glob("townhall_runs_???.csv")):
        with item.open(encoding="utf-8-sig",newline="")as f:
            found.extend(r for r in csv.DictReader(f)if r["seed"]==str(seed))
    if len(found)!=1:raise ValueError("that seed has no checked package")
    ref=found[0]
    if ref["gpu"]!="96"or ref["initial"]!=ref["replay"]or int(ref["params"])!=model.COUNT:
        raise ValueError("unverified replay")
    return ref["pack"]


def safe(path):
    if not path.is_absolute()or path.resolve()!=path or any((p/".git").exists()for p in (path,*path.parents)):
        raise ValueError("use the local research directory outside version control")
    return path


def display(text):
    return "".join(ch if ch.isprintable()else " "for ch in text)


def render(lex,record):
    ids=[x for x in record["tape"]["ids"][0]if x>=0]
    ended=bool(ids)and ids[-1]==3
    print("Writer  "+(display(lex.decode(ids))or "[silent]"),flush=True)
    if not ended:print("        [response limit reached]")
    if record["tape"]["bad"][0]:print("        [alphabet filter rejected a token proposal]")


def preflight(t,line):
    if not line.isascii()or not line.isprintable()or len(line)>2048:
        raise ValueError("use a short line of printable English text")
    tokens=t.surface.parse(line)
    t.lex.ids(line)
    for v,_ in tokens:t.lex.ids(v)


def store(d,ref,t,state):
    if state is None:raise ValueError("nothing to save")
    path=safe(d/"visits")
    path.mkdir(exist_ok=True)
    if shutil.disk_usage(path).free<17*2**30 or len(list(path.iterdir()))>=256:
        raise ValueError("insufficient local quota for another visit")
    name=secrets.token_hex(10)
    signature=model.snapshot(path/(name+".pt"),ref,t,state)
    return name+"."+signature


def restore(d,ref,t,tag):
    match=STATE.fullmatch(tag)
    if not match:raise ValueError("unrecognised visit number")
    uid,signature=match.groups()
    return model.resume(safe(d/"visits"/(uid+".pt")),signature,ref,t)


def example(panel):
    # The fixture presents only ordinary owner text. No reference answer or case id reaches the circuit.
    from foundry_cases import deck
    case=deck()[48]
    return (case[5],*case[-1][panel],case[7])


class Visit:
    def __init__(self,d,ref,t):
        self.d=d
        self.ref=ref
        self.t=t
        self.state=None

    def step(self,line):
        preflight(self.t,line)
        start=time.perf_counter()
        record,self.state=model.advance(self.t,line,self.state,128)
        render(self.t.lex,record)
        print(f"        {time.perf_counter()-start:.2f} s  |  {self.t.clock.ticks} total ticks",flush=True)
        return record

    def demo(self,key):
        if key not in EXAMPLES:raise ValueError("choose a listed example")
        if self.state is not None:raise ValueError("start a separate visit with :new first")
        for line in example(key):
            print("Reader  "+line,flush=True)
            self.step(line)

    def handle(self,line):
        if line==":quit":return False
        if line==":help":print(GUIDE)
        elif line==":new":
            self.state=None
            self.t.clock.ticks=0
            print("New visit")
        elif line==":save":print("Private visit ID  "+store(self.d,self.ref,self.t,self.state),flush=True)
        elif line.startswith(":load "):
            if self.state is not None:raise ValueError("use :new first")
            self.state=restore(self.d,self.ref,self.t,line[6:])
            print("Visit resumed")
        elif line.startswith(":demo "):self.demo(line[6:])
        elif line.startswith(":"):raise ValueError("see :help for commands")
        elif line:self.step(line)
        return True


def setup():
    if not sys.flags.isolated or sys.flags.optimize:raise RuntimeError("use python -I -B")
    model.torch.set_num_threads(1)
    model.torch.set_num_interop_threads(1)
    model.torch.use_deterministic_algorithms(True)
    model.torch.manual_seed(1)


def new(home,seed):
    d=safe(home/"v2townhall28"/str(seed))
    ref=reference(seed)
    return Visit(d,ref,model.speaker(model.load(d/"writer.pt",ref)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home",type=Path,help="Private Circuit research directory containing v2townhall28")
    parser.add_argument("--seed",type=int,choices=(1,2,3),default=1)
    parser.add_argument("--example",choices=EXAMPLES)
    args=parser.parse_args()
    setup()
    print("Loading the checked model on CPU...",flush=True)
    visit=new(args.home,args.seed)
    if args.example:return visit.demo(args.example)
    print(GUIDE)
    while True:
        try:
            if not visit.handle(input("Reader  ").strip()):break
        except (EOFError,KeyboardInterrupt):break
        except (ValueError,OSError)as e:
            if isinstance(e,ValueError):print("Skipped. "+str(e))
            else:print("The private visit file could not be used.")


if __name__=="__main__":main()
