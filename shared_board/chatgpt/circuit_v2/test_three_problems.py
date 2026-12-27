"""Check the local story reader controls on all actual trials without opening a window."""
from pathlib import Path
import subprocess,sys,hashlib,json,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import three_problems as book
PRE="""
const names=new Set(IDS)
function dom(type){return {type,items:[],attributes:{},append(x){this.items.push(x)},replaceChildren(){this.items=[]},setAttribute(k,v){this.attributes[k]=v}}}
const widgets=Object.fromEntries(Array.from(names,k=>[k,dom(k)]));
const document={getElementById:k=>widgets[k],createElement:t=>dom(t)}
"""
TEST="""
if(!pick()||shown||pick().panel!=='retold')throw Error('default');
el('prev').onclick(); if(pick().j!==47)throw Error('back');
el('next').onclick(); if(pick().j!==0)throw Error('advance');
let n=0;
for(const s of el('seed').items){
 el('seed').value=s.value;el('seed').onchange();
 if(el('which').items.length!==48)throw Error('list length');
 for(const e of el('which').items){
  el('which').value=e.value;el('which').onchange();
  for(const st of ['hint','quote','retold']){
   el('style').value=st;el('style').onchange();
   for(let i=0;i<3;i++){
    el('b'+i).onclick();
    const p=pick(),prose=p.proposals[i];
    if(el('question').textContent!==p.ask[i]||el('opening').textContent!==p.opening)throw Error('split');
    const a=el('cards');
    if(a.items.length!==prose.length)throw Error('card count');
    for(const [j,t] of prose.entries()){
     const card=a.items[j];
     if(card.items[0].items[0].textContent!=='Writer '+'ABCD'[j])throw Error('hidden');
     if(card.items[1].textContent!==(t.text||'⟨silence⟩'))throw Error('story');
     if(!card.items[2].items[1].textContent.startsWith(t.later))throw Error('answer');
     n++
    }
    el('reveal').onclick();
    for(const [j,t]of prose.entries()){
     if(a.items[j].items[0].items[0].textContent!==pretty[t.label]||a.items[j].items[3].items.length!==7)throw Error('methods')
    }
    el('reveal').onclick();
   }
  }
 }
}
if(n!==records.length*3*records[0].proposals[0].length)throw Error('size');
console.log('View controls, branches, exact replies, conceal/reveal verified for',n);
"""


def check(home,name):
    assert re.fullmatch("three-problems-[0-9]+-[0-9a-f]{12}.html",name)
    data=(home/book.FOLDER/name).read_bytes()
    assert name.endswith(hashlib.sha256(data).hexdigest()[:12]+".html")
    first,script=data.decode().split("<script>")
    pieces=script.split("</script>")
    assert len(pieces)==2 and "http"not in script.lower()
    assert first==book.VIEW.split("<script>")[0]
    ids=re.findall(' id="([a-z0-9]+)"',first)
    assert len(set(ids))==len(ids)
    body=pieces[0]
    a,z=book.VIEW.split("<script>")[1].split("</script>")[0].split("DATA_BELOW")
    assert body.startswith(a)and body.endswith(z)
    payload=json.loads(body[len(a):-len(z)])
    assert book.render(payload)==data.decode()
    subprocess.run(["node","-"],input=(PRE.replace("IDS",json.dumps(ids))+body+TEST).encode(),check=True,timeout=80)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    check(Path(sys.argv[1]),sys.argv[2])
