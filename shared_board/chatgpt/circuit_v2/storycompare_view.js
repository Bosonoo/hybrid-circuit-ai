"use strict";
const ref=id=>document.getElementById(id);
const writers=JSON.parse(ref("saved").textContent);
const labels={
  known:"Familiar names and tools",people:"New names",items:"New situations and tools",
  both:"Both unfamiliar",taught:"Invented tools, explained",blind:"Same tools, no explanation"
};
const axes=["Owner","Working tool","Tool functions"];
const two=n=>String(n).padStart(2,"0");
const mm=(parent,tag,content,cl)=>{
  const el=document.createElement(tag);
  if(cl)el.className=cl;
  if(content!=null)el.textContent=String(content);
  parent.append(el);
  return el;
};
function populate(id,options){
  const el=ref(id);
  el.replaceChildren();
  for(const [value,label] of options){
    const option=mm(el,"option",label);
    option.value=String(value);
  }
  el.value=String(options[0][0]);
}
function worldlabels(){
  const k=ref("kind").value;
  const electronic=["taught","blind"].includes(k);
  const names=["Ferry","Trapped toy","Red kite","Stream","Stone path","Greenhouse","Tent","Lost lamb","Trail","Cart","Dance","Parcel"];
  const previous=+ref("world").value||0;
  populate("world",Array.from({length:12},(_,i)=>[i,electronic?two(i+1)+" · "+names[i]:"Situation "+two(i+1)]));
  ref("world").value=String(previous);
}
const rich=k=>k==="taught"||k==="blind";
function indices(k,j,axis,setting){
  if(!rich(k))return [2*j,2*j+1];
  const bit=4>>axis,mask=bit-1;
  const low=(setting&mask)|((setting&~mask)<<1);
  return [12*low+j,12*(low|bit)+j];
}
let visible=true;
function article(a,tag){
  const tray=mm(ref("stories"),"article");
  const top=mm(tray,"div",null,"intro");
  const meta=mm(top,"div",null,"meta");
  mm(meta,"h2","Draft "+tag);
  mm(meta,"div",a.words+" words · "+(a.ended?"stopped":"length limit"),"muted");
  mm(top,"p",a.prompt,"prompt");
  if(visible){
    const list=mm(tray,"div",null,"checks");
    const mark=(b,s)=>mm(list,"span",(b?"✓ ":"× ")+s,b?"pass":"miss");
    mark(a.actor,"Mentions "+a.owner);
    mark(a.device,"Tool named");
    mark(a.action,"Actor + tool");
    mark(a.event,"Event");
    if(a.witness!=null){mark(a.witness,"Witness");mark(a.later,"Later owner")}
  }
  if(a.text)mm(tray,"div",a.text,"copy");
  else mm(tray,"div","[No text emitted]","copy");
}
function render(){
  const w=writers[+ref("seed").value];
  const k=ref("kind").value, j=+ref("world").value, axis=+ref("axis").value;
  const extended=rich(k), setting=extended?+ref("setting").value:0;
  for(const key of ["switcher","arranger"])ref(key).hidden=!extended;
  const n=extended?48:12;
  const arr=w.panels[k], nrows=arr.length;
  const [a,b]=indices(k,j,axis,setting).map(ix=>arr[ix]);
  const totals=ref("total");
  totals.replaceChildren();
  totals.hidden=!visible;
  for(const [key,label]of [["actor","Mentioned the owner"],["action","Owner and tool"],["event","Action and consequence"],[extended?"witness":"ended",extended?"Reused and recalled witness":"Reached a stop"]]){
    const t=mm(totals,"div");
    mm(t,"strong",arr.reduce((z,v)=>z+v[key],0)+" / "+nrows);
    mm(t,"span",label);
  }
  ref("remark").textContent=extended?
   "FIELDKIT  ·  Twelve situations with eight variations each. The 768-piece limit applies to every draft."+(k==="blind"?" The stated functions are absent, so the two function settings give identical instructions.":""):
   "UNDERSTORY  ·  Twelve situations with two opposing assignments each. These are 512-piece excerpts. A draft can reach the limit before the ending.";
  ref("position").textContent="Pair "+(12*setting+j+1)+" of "+n;
  ref("condition").textContent=(extended?axes[axis]:"Owner")+" · "+(a.text===b.text?"Same text":"Different text");
  ref("stories").replaceChildren();
  article(a,"A");article(b,"B");
  ref("foot").textContent="Local research copy · BRIAR Whole · Seed "+w.seed+" · Weight digest "+w.pin+" · "+(writers.length*288)+" archived drafts";
}
function step(direction){
  const n=rich(ref("kind").value)?48:12;
  const j=+ref("world").value, v=n>12?+ref("setting").value:0;
  const next=(v*12+j+n+direction)%n;
  ref("world").value=String(next%12);
  ref("setting").value=String(Math.floor(next/12));
  render();
}
populate("seed",writers.map((w,i)=>[i,"Seed "+w.seed]));
populate("kind",Object.entries(labels));
populate("axis",axes.map((s,i)=>[i,s]));
populate("setting",[0,1,2,3].map(i=>[i,"Set "+(i+1)]));
worldlabels();
ref("next").onclick=()=>step(1);
ref("prev").onclick=()=>step(-1);
ref("kind").onchange=()=>{worldlabels();render()};
for(const id of ["seed","world","axis","setting"])ref(id).onchange=render;
ref("show").onclick=()=>{
  visible=!visible;
  ref("show").textContent=visible?"Hide scores":"Show scores";
  ref("show").setAttribute("aria-pressed",String(visible));
  render();
};
render();
