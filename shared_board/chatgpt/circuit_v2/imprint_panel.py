"""Local reading sheet. All content is data, never HTML from the model."""
HTML=r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-src 'none'; form-action 'none'; base-uri 'none'">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Through the mirror · Circuit reading room</title>
<style>
:root{--paper:#f6f2e9;--ink:#212925;--rust:#964021;--teal:#106356;--line:#d7d4c9;--muted:#5d6058}
*{box-sizing:border-box}
body{font:15px/1.45 system-ui,Arial,sans-serif;color:var(--ink);background:var(--paper);margin:0}
main{max-width:1270px;margin:auto;padding:18px 36px 36px}
header{border-top:4px solid var(--ink);display:flex;align-items:center;justify-content:space-between;gap:14px;padding:18px 0}
.eyebrow,.n,.key{font:600 11px/1.4 system-ui;letter-spacing:.15em;text-transform:uppercase;color:var(--teal)}
h1,h2,p{margin:0}h1{font:normal clamp(32px,4vw,53px)/1.1 Georgia,serif;letter-spacing:-.03em;margin-top:3px}
.deck{max-width:350px;color:#444b46;font-size:14px}
nav{display:flex;align-items:flex-end;flex-wrap:wrap;gap:10px;border-top:1px solid var(--line);border-bottom:1px solid var(--line);padding:12px 0}
label{display:flex;flex-direction:column;gap:3px;font-size:12px;font-weight:600;color:#555b56}
select,button{border:1px solid #bbbdb2;border-radius:6px;background:#fffdf7;color:var(--ink);padding:7px 11px;min-height:36px;cursor:pointer;font:500 14px system-ui}button:hover,select:hover{border-color:var(--teal)}
button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid var(--teal);outline-offset:2px}
button.main{background:var(--teal);color:white;border-color:var(--teal)}
#change{margin-left:auto}
.layout{display:grid;grid-template-columns:minmax(0,1.98fr) minmax(264px,1fr);gap:30px;padding-top:16px}
article{background:#fffefa;border:1px solid #dedbd1;border-radius:10px;min-width:0;overflow:hidden}
#ask{padding:16px 23px;font:normal 22px/1.32 Georgia,serif;border-bottom:1px solid var(--line);color:#143a32}
#ask .eyebrow{display:block;margin-bottom:5px}
#paper{font:normal 19px/1.65 Georgia,serif;padding:1em 1.35em;height:clamp(340px,52vh,760px);white-space:pre-wrap;overflow-y:auto;overflow-wrap:anywhere;scrollbar-gutter:stable}
#paper:focus-visible{outline:2px solid #599287;outline-offset:-3px}
#paper span{scroll-margin-block:70px} .who{background:#c3e7dc;color:#104b43} .what{background:#ffe1ad;color:#572c09}
.show .hit{box-shadow:inset 0 -3px #d9abe1} .focus{outline:2px solid #8d4023;outline-offset:1px}
.bar{display:flex;gap:10px;align-items:center;justify-content:space-between;flex-wrap:wrap;padding:11px 16px;background:#f6f6f0;border-top:1px solid var(--line);font-size:13px}
.bar button{font-size:13px;padding:6px 8px}
.inline{display:flex;flex-direction:row;align-items:center;gap:5px}
input{accent-color:#804594}.u{border-bottom:3px solid #d9abe1}
.summary{display:flex;gap:18px;flex-wrap:wrap;align-items:center;padding:6px 0 13px;border-bottom:1px solid var(--line)}
.summary strong{font:normal 28px Georgia;line-height:1.2;display:block}.summary span{color:var(--muted);font-size:12px}
h2{font:normal 22px/1.2 Georgia;margin:15px 0 7px}
#marks{display:flex;gap:3px;margin:10px 0 6px;height:46px}
#marks button{flex:1;min-width:0;padding:0;border-radius:3px;border:0;background-color:#deddd5;position:relative}
#marks button:hover{outline:1px solid #5d6058}
#marks b{position:absolute;inset:3px auto 3px 2px;width:3px;background:#146253}
#marks i{position:absolute;inset:3px 2px 3px auto;width:3px;background:#b56514}
#place{font-size:12px;color:var(--muted)}
.small{font-size:13px;color:var(--muted)}
#explain{font-size:14px;color:#564237;border-left:3px solid var(--rust);padding:2px 0 2px 12px;margin-top:13px}
.answer{border-top:1px solid var(--line);padding:9px 0;overflow-wrap:anywhere}
.reply{display:flex;align-items:baseline;gap:10px;margin-top:4px}
.reply b{font:normal 21px/1.3 Georgia;flex:1;white-space:pre-wrap}
.tag{font-size:12px;font-weight:600;color:var(--rust)}.yes{color:var(--teal)}
#stats{margin-top:9px;font-size:13px}
footer{border-top:1px solid var(--line);padding-top:12px;font-size:12px;color:var(--muted);margin-top:16px}
[hidden]{display:none!important}
@media(max-width:860px){.layout{grid-template-columns:1fr;gap:16px}header{display:block}.deck{max-width:none;margin-top:8px}main{padding:10px 16px}#change{margin-left:0}#ask{font-size:20px}}
@media(max-width:450px){#paper{font-size:17px;padding:12px 15px}#ask{padding:12px 15px}select,button{max-width:100%}nav{gap:6px}}
</style></head><body>
<main>
<header><div><div class="eyebrow">Circuit V2 &nbsp; / &nbsp; Private reading room &nbsp; / &nbsp; 52M</div><h1>Through the mirror</h1></div>
<p class="deck">Read the circuit’s first draft. Change one object in the request, keep the same random draws and see whether the story changes with it.</p></header>
<nav>
<label id="fitlabel">Practice<select id="fit"></select></label>
<label>Seed<select id="seed"><option>1</option><option>2</option><option selected>3</option></select></label>
<label>Length<select id="task"><option value="long">Long</option><option value="short">Short</option></select></label>
<label>Character and object<select id="pick"></select></label>
<button class="main" id="change"></button><button id="reset">First example</button>
</nav>
<div class="layout">
<article>
<div id="ask"><span class="eyebrow">Owner request</span><span id="request"></span></div>
<div id="paper" tabindex="0" aria-label="Unedited model reply"></div>
<div class="bar">
<div><button class="who" id="nextname"></button> <button class="what" id="nextobj"></button></div>
<button id="end">Read ending</button>
<label class="inline"><input type="checkbox" id="reveal"> <span class="u">Practice matches</span></label>
</div></article>
<aside>
<div class="summary"><span><strong id="wc"></strong>words</span><span><strong id="hits"></strong>matched words</span><span><strong id="stop"></strong>stop signal</span></div>
<h2>Where the details appear</h2>
<div id="marks" aria-label="Jump to a section of this draft"></div>
<div id="place"></div>
<div id="stats"></div><p id="explain"></p>
<h2>Two independent follow-ups</h2>
<div class="answer" id="name"></div><div class="answer" id="thing"></div>
<p class="small">Each question begins at the same saved point. The model sees its live state and the new question. It gets no transcript.</p>
</aside></div>
<footer><p id="size"></p><p>These are unedited experimental replies, including errors and potentially unsuitable content. No keyboard or OS credit here. Underlines mark exact runs of at least eight words in the checked practice material. A match can occur naturally. A gap proves nothing about originality.</p></footer>
</main>
<script type="application/json" id="archive">__PAYLOAD__</script>
<script>
"use strict";
const el=id=>document.getElementById(id), archive=JSON.parse(el("archive").textContent);
const say=(id,s)=>{el(id).textContent=s}, add=(p,k,t,c)=>{let b=document.createElement(k);b.textContent=t;if(c)b.className=c;p.appendChild(b);return b};
const paper=el("paper"), pick=el("pick");
const practice={before:"Original",bare:"New practice",once:"One read",four:"Four reads"};
for (const k of archive.trials) el("fit").add(new Option(practice[k],k));
el("fitlabel").hidden=archive.trials.length===1;
for (const ex of archive.cases) pick.add(new Option(ex.name+" · "+ex.obj,ex.index));
function reply(id,q,actual,correct,ended){
 const d=el(id);d.replaceChildren();add(d,"div",q,"small");
 const a=add(d,"div","","reply");add(a,"b",actual||"∅");
 add(a,"span",correct?"Correct":ended==="end"?"Miss":"Timed out",correct?"tag yes":"tag");
}
function render(){
 let key=[el("fit").value,el("seed").value,el("task").value,pick.value].join("_");
 const r=archive.rows[key], twin=archive.cases[r.index^1], text=r.s;
 say("request",r.question);say("change","Swap for "+twin.obj);
 say("wc",r.n.toLocaleString("en"));say("hits",r.overlap.toLocaleString("en"));say("stop",r.why==="end"?"Yes":"No");
 const spans=[],who=[],what=[];
 let start=0;paper.replaceChildren();
 for(const m of text.matchAll(/[a-zA-Z]+(?:'[a-zA-Z]+)?/g)){
  if(m.index>start)paper.append(document.createTextNode(text.slice(start,m.index)));
  const s=add(paper,"span",m[0]),n=spans.length;
  if(m[0].toLowerCase()===r.person.toLowerCase()){who.push(n);s.classList.add("who")}
  if(m[0].toLowerCase()===r.noun){what.push(n);s.classList.add("what")}
  if(r.high[n]==="1")s.classList.add("hit");
  start=m.index+m[0].length;spans.push(s);
 }
 paper.append(document.createTextNode(text.slice(start)));paper.scrollTop=0;
 if(paper.textContent!==text||spans.length!==r.n)throw Error("word mismatch");
 const jump=n=>{const t=spans[n];paper.querySelectorAll(".focus").forEach(x=>x.classList.remove("focus"));
  if(!t)return;t.classList.add("focus");paper.scrollTop+=t.getBoundingClientRect().top-paper.getBoundingClientRect().top-paper.clientHeight*.32};
 function bind(id,label,loc){
  const b=el(id);b.disabled=!loc.length;let j=0;
  b.textContent=label+" · "+loc.length+(loc.length?" ↗":"");
  b.onclick=()=>{jump(loc[j]);j=(j+1)%loc.length};
 }
 bind("nextname",r.person,who);bind("nextobj",r.noun,what);
 el("end").onclick=()=>{paper.scrollTop=paper.scrollHeight};
 const marks=el("marks");marks.replaceChildren();
 const width=Math.max(1,Math.ceil(r.n/24));
 for(let j=0;j<r.n;j+=width){
  const b=add(marks,"button","");b.title="Words "+(j+1)+"–"+Math.min(j+width,r.n);
  b.setAttribute("aria-label",b.title);
  if(who.some(x=>x>=j&&x<j+width))add(b,"b","");
  if(what.some(x=>x>=j&&x<j+width))add(b,"i","");
  b.onclick=()=>jump(j);
 }
 say("place","Green for "+r.person+" · Amber for "+r.noun+" · Select a bar to jump");
 say("stats",(r.passed?"Draft checks passed. ":"Draft checks missed. ")+(r.last_both?"Both appear in the last 200 words.":"At least one is missing in the last 200 words."));
 let note="A mention can be accidental. Check that the character, object and ending belong together.";
 if(key==="before_3_long_4")note="The second mention of the mirror is a speaker’s name. The story drifts away from Renli to other characters. The word count and both mentions earned a mechanical pass.";
 say("explain",note);
 reply("name",archive.who,r.character,r.name_ok,r.qend[0]);reply("thing",archive.what,r.thing,r.obj_ok,r.qend[1]);
 say("size",Object.keys(archive.rows).length+" saved drafts · "+practice[r.trial]+" · Seed "+r.seed+" · Reply fingerprint "+r.source.slice(0,16));
}
function reset(){el("fit").value="before";pick.value="4";el("seed").value="3";el("task").value="long";el("reveal").checked=false;paper.classList.remove("show");render()}
el("change").onclick=()=>{pick.value=String(Number(pick.value)^1);render()};
el("reveal").onchange=e=>paper.classList.toggle("show",e.target.checked);
for(const id of ["pick","task","seed","fit"])el(id).onchange=render;
el("reset").onclick=reset;reset();
</script></body></html>"""
