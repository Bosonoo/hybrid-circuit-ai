"""Compare verified 52M writing at two depths of practice on both physical courses."""
from pathlib import Path
import base64,hashlib,json,shutil,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import forestage_reader as view


def combine(early,late):
    assert early["seed"]==late["seed"] and early["world"]==late["world"]
    models={}
    for stage,data in (("early",early),("late",late)):
        for course in ("compact","broad"):
            m=data["models"][course]
            assert m["arm"]==course and set(m["rows"])==set(data["world"])
            models[stage+course]=dict(m,stage=stage)
    pairs=(("latecompact","latebroad"),("earlycompact","earlybroad"),
           ("earlybroad","latebroad"),("earlycompact","latecompact"))
    orders=[p[::1 if int(view.pin((early["seed"],j,"blind pair"))[:2],16)%2 else -1]
            for j,p in enumerate(pairs)]
    return dict(seed=early["seed"],world=early["world"],models=models,orders=orders)


def once(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)


def content(early,late):
    data=combine(early,late)
    title="What changed with more practice?"
    page=view.PAGE
    assert page.count("Can a new lesson solve a new problem?")==2
    page=page.replace("Can a new lesson solve a new problem?",title)
    line,=[t for t in page.splitlines()if t.startswith('<p class="desc">')]
    page=once(page,line,'<p class="desc">One 52M starting model. Two sets of lessons and two amounts of practice. Compare the same request side by side. Reveal the course names to see gains, losses and earlier examples repeated in the replies.</p>')
    marker='<label>Request<select id="panel">'
    page=once(page,marker,'''<label>Compare<select id="pairing">
<option value="0">24 and 192 problems at 2,560 updates</option>
<option value="1">24 and 192 problems at 640 updates</option>
<option value="2">192 problems over time</option>
<option value="3">24 problems over time</option>
</select></label>
'''+marker)
    page=once(page,'<div id="overall" hidden>','''<div id="overall" hidden>
<div class="line"><p id="transition" aria-live="polite"></p><div class="switches">
<button id="better">Next gain</button><button id="worse">Next loss</button></div></div>''')
    page=once(page,"Training uses the same total number of input and response pieces.",
        "At each endpoint both courses use equal numbers of input and response pieces. The later checkpoint has practised four times as long. Comparisons over time count changes from earlier to later. Comparisons at the same update count changes from 24 to 192 problems. The display order is masked separately for each comparison.")
    js=view.SCRIPT
    names,=[line for line in js.splitlines()if line.startswith("const name=")]
    js=once(js,names,'''const name=(m,n)=>reveal?((m.arm==="broad"?"192":"24")+" problems · "+(m.stage==="late"?"2,560":"640")+" updates"):"Writer "+(n===0?"A":"B")
function selectPair(){
 book.order=book.orders[Number(by("pairing").value)]
 reveal=false
 paint()
}
function changed(){
 const k=by("panel").value
 const earlier=book.order.map(a=>book.models[a]).find(m=>Number(by("pairing").value)<2?m.arm==="compact":m.stage==="early")
 const later=book.order.map(a=>book.models[a]).find(m=>m!==earlier)
 return earlier.rows[k].map((v,j)=>later.rows[k][j].whole-v.whole)
}
function jump(sign){
 if(!reveal)return
 const signs=changed()
 for(let k=1;k<=24;k++){
  const index=(j+k)%24
  if(signs[index]===sign){choose(index);return}
 }
}
by("pairing").onchange=selectPair
by("better").onclick=()=>jump(1)
by("worse").onclick=()=>jump(-1)''')
    js=once(js,' by("overall").hidden=!reveal',''' by("overall").hidden=!reveal
 const delta=changed(),plus=delta.filter(x=>x===1).length,minus=delta.filter(x=>x===-1).length
 const path=Number(by("pairing").value)<2?"24 → 192 problems":"640 → 2,560 updates"
 by("transition").textContent=path+" · "+plus+" gained · "+minus+" lost · "+(24-plus-minus)+" unchanged"
 by("better").disabled=!plus
 by("worse").disabled=!minus''')
    assert js.rstrip().endswith("paint()")
    js=js.rstrip()[:-len("paint()")]+"selectPair()"
    raw=json.dumps(data,ensure_ascii=True,separators=(",",":"))
    script=once(js,"__DATA__",base64.b64encode(raw.encode()).decode())
    key=base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    return once(once(page,"__HASH__",key),"__SCRIPT__",script).encode()


def page(h,i):
    root=h/"v2backlotread29"
    assert root==root.resolve()and not any((p/".git").exists()for p in (root,*root.parents))
    early=view.display(h,i)
    late=view.display(h,i,series="backlot")
    html=content(early,late)
    return root/("practice-"+str(i)+"-"+hashlib.sha256(html).hexdigest()[:12]+".html"),html


def render(h,i):
    p,body=page(h,i)
    assert p==p.resolve()
    if not p.exists():
        assert shutil.disk_usage(h).free>17*2**30+len(body)
        with p.open("xb")as f:f.write(body)
    assert p.read_bytes()==body
    print(p.name,len(body),hashlib.sha256(body).hexdigest())


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    render(Path(sys.argv[1]),int(sys.argv[2]))
