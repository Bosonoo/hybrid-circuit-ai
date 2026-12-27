"""Create an inert local set of reader cards from authenticated, synthetic trial outputs."""
from pathlib import Path
import sys,hashlib,json,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
from playhouse_mask import mask,pin
from playhouse_marks import marks
FOLDER="v2playhouse28/reading"


def matches(home,seeds):
    pages=[]
    unique={}
    for i in seeds:
        view,_=mask(home,i)
        sig,mark=marks(i)
        assert pin(view)==sig and len(view)==len(mark)
        for ix,(v,k)in enumerate(zip(view,mark,strict=True)):
            identity=pin(v)
            example=unique.setdefault(identity,dict(**v,reviews=[]))
            example["reviews"].append([ix+1,k])
    cards=list(unique.values())
    random.Random(712859+sum(seeds)).shuffle(cards)
    return cards


def encode(cards):
    data=json.dumps(cards,ensure_ascii=True,separators=(",",":")).replace("<","\\u003c")
    return VIEW.replace("@@CARDS@@",data)



def save(home,seeds):
    assert seeds and all(i in (1,2,3)for i in seeds)and len(set(seeds))==len(seeds)
    assert home==home.resolve()and home.is_dir()
    dest=home/FOLDER
    assert dest==dest.resolve()and not any((d/".git").exists()for d in (dest,*dest.parents))
    cards=matches(home,seeds)
    value=encode(cards).encode()
    sha=hashlib.sha256(value).hexdigest()
    dest.mkdir(exist_ok=True,parents=True)
    f=dest/("playhouse-"+''.join(map(str,seeds))+"-"+sha[:12]+".html")
    assert f==f.resolve()
    if not f.exists():
        with f.open("xb")as stream:stream.write(value)
    assert f.read_bytes()==value
    print(f.name,len(cards),"unique story cards",len(value),"bytes")

VIEW="""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Did it help? · Circuit V2.5 reading room</title>
<style>
:root{--ink:#142e36;--leaf:#1a6556;--soft:#546b6c;--fade:#d5dacc;--paper:#fffcf4}
*{box-sizing:border-box}
body{background:#f0ede4;color:var(--ink);font:16px/1.45 "Segoe UI",system-ui,sans-serif;margin:0}
main{max-width:1110px;padding:clamp(1.1rem,4vw,3rem);margin:auto}
header,nav,.bar,.questions p{display:flex;gap:1rem;align-items:center;justify-content:space-between;flex-wrap:wrap}
header{border-top:4px solid var(--ink);padding:1rem 0}
header,small,.tag{font-size:.74rem;letter-spacing:.1em;text-transform:uppercase;font-weight:650}
h1,h2,.prose{font-family:Georgia,serif;font-weight:400}
h1{font-size:clamp(2.15rem,5vw,3.4rem);margin:0;letter-spacing:-.04em}
h2{font-size:1.55rem;margin:.25rem 0 1rem}
section{display:grid;grid-template-columns:1.25fr 1fr;gap:clamp(1.4rem,4vw,2.8rem);margin:1.35rem 0}
article{background:var(--paper);border:1px solid var(--fade);border-radius:.3rem;padding:clamp(1.25rem,4vw,2.15rem);overflow-wrap:anywhere}
#cue{margin:.5rem 0 1.25rem}
#facts{border-top:1px solid var(--fade);border-bottom:1px solid var(--fade);padding:1rem 0;font-weight:650;margin-bottom:1.8rem}
.prose{font-size:1.32rem;line-height:1.72;white-space:pre-wrap;margin:.6rem 0}
button,select{font:inherit;color:var(--ink);background:#fffdf8;border:1px solid #9dafad;border-radius:6px;padding:.5rem .85rem;cursor:pointer}
button:focus-visible,select:focus-visible{outline:3px solid #ad522d;outline-offset:2px}
button:hover{background:#e6ede6}
button[aria-pressed="true"],#next{background:var(--leaf);border-color:var(--leaf);color:white}
footer,p.desc,.tag,small{color:var(--soft)}
nav{padding-bottom:1.1rem;border-bottom:1px solid #c2c9bd}
.questions p{margin:0;border-top:1px solid #cdd2c8;padding:.75rem 0;display:grid;grid-template-columns:auto max-content}
.questions button{margin-left:.24rem;font-size:.9rem;padding:.4rem .55rem}
#details{font-size:.95rem;line-height:1.5;padding:.6rem 0;white-space:pre-wrap}
#status{color:var(--leaf);font-size:.9rem;margin:.65rem 0;min-height:1.6em}
footer{border-top:1px solid var(--fade);padding-top:1.1rem;font-size:.9rem}
@media(max-width:800px){section{grid-template-columns:1fr}nav{gap:.55rem}.prose{font-size:1.15rem}}
</style></head><body><main>
<header><span>Circuit V2.5 &nbsp; / &nbsp; Reading room</span><span id="here"></span></header>
<h1>Did the action solve the problem?</h1>
<p class="desc">A selection of unedited answers to the same kind of request. Each card hides the model label and scores.</p>
<nav><div class="bar"><button id="prev">Previous</button><select aria-label="Story" id="pick"></select><button id="next">Next</button></div>
<button id="unfinished">Next unrated</button></nav>
<section><article><small>Your request</small><div id="cue"></div><div id="facts"></div>
<small>What it wrote</small><div class="prose" id="story"></div></article>
<aside><h2>Read for cause and effect</h2>
<div class="questions" id="list"></div><p aria-live="polite" id="status"></p>
<button id="see">See the development review</button><div id="details"></div>
</aside></section><footer>Offline. Your marks stay in this tab until it closes. An unanswered question stays blank. Use No for unclear evidence. Equal text, requests and facts appear once here. The research totals count each trial. The review is a judgement, not a human reference score.</footer>
</main><script>
const cards=@@CARDS@@;
const questions=['Is there a clear need?','Does the named person act with the specified object?','Could that action address this need?','Does the result actually relieve it?','Is the passage understandable and consistent?'];
const comments={static:'A fact is supplied, but no event develops.',time:'The passage never establishes that the traveller can catch the bus.',resolves:'The need, action and result connect.',incomplete:'A step or its consequence is missing.',mismatch:'The action or consequence does not address the problem.',asks:'A question came back instead of a story.',plausible:'The action is a plausible solution in this setting.',garbled:'A key phrase or reference is unclear.',destination:'Finding a door may help, but the story does not establish that it is the meeting point.',nohelp:'There is no clear act of help.'};
const el=id=>document.getElementById(id);
const mk=(tag,txt)=>{const v=document.createElement(tag);v.textContent=txt;return v};
const marks=cards.map(()=>Array(5).fill(null));
let n=0,show=false;
const complete=v=>v.every(x=>x!==null);
function update(){
 const card=cards[n],choices=marks[n];
 el('pick').value=String(n);el('cue').textContent=card.need;el('facts').textContent=card.facts.join('   ·   ');
 el('story').textContent=card.story||'No reply';el('list').replaceChildren();
 el('here').textContent='Story '+(n+1)+' of '+cards.length;
 questions.forEach((q,i)=>{
  const box=mk('p',''),set=mk('span','');box.append(mk('span',q));
  for(const [j,text]of [[1,'Yes'],[0,'No']]){
   const btn=mk('button',text);
   btn.setAttribute('aria-pressed',String(choices[i]===j));
   btn.setAttribute('aria-label',q+' '+text);
   btn.onclick=()=>{choices[i]=choices[i]===j?null:j;update()};
   set.append(btn);
  }
  box.append(set);el('list').append(box);
 });
 const done=marks.filter(complete);
 el('status').textContent=done.length+' rated  ·  '+done.filter(r=>r.every(Boolean)).length+' positive on all five';
 el('see').textContent=show?'Hide review':'See the development review';
 const set=Array.from(new Set(card.reviews.map(([num,r])=>['need','use','applies','resolves','clear'].map(c=>r[c]?'Yes':'No').join(' · ')+'\\n'+(comments[r.reason]||r.reason))));
 el('details').textContent=show?set.join('\\n\\n'):'';
}
function go(k){n=(k+cards.length)%cards.length;show=false;update()}
cards.forEach((v,i)=>{const opt=mk('option','Story '+(i+1));opt.value=String(i);el('pick').append(opt)});
el('pick').onchange=()=>go(Number(el('pick').value));
el('prev').onclick=()=>go(n-1);el('next').onclick=()=>go(n+1);
el('unfinished').onclick=()=>{for(let k=1;k<=cards.length;k++){if(!complete(marks[(n+k)%cards.length])){go(n+k);return}}};
el('see').onclick=()=>{show=!show;update()};update();
</script></body></html>"""


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    save(Path(sys.argv[1]),[int(i)for i in sys.argv[2:]])
