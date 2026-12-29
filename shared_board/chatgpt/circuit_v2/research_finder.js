"use strict";
const types = {All:"All",Report:"Reports",Journal:"Ledger",Data:"Data",Code:"Code",Other:"Other"};
const base = "https://github.com/Bosonoo/hybrid-circuit-ai/blob/";
const normal = s => s.toLowerCase().replace(/[_./-]/g," ");
const fmt = n => n.toLocaleString("en-US");

function buildIndex(data){
  const root = base + data.commit + "/shared_board/chatgpt/circuit_v2/";
  const rows = data.files.map(([name,bytes,type]) => ({
    name, bytes, type, link:root+name, hint:normal(name),
    priority:data.guides.indexOf(name)
  }));
  for(const [file,a,b,date,title,tags,refs] of data.journal){
    const meta = [date, file+" · lines "+a+"–"+b, ...refs].filter(Boolean).join(" · ");
    rows.push({name:title, meta, type:"Journal", priority:-1,
      link:root+file+"?plain=1#L"+a+"-L"+b, hint:normal(title+" "+meta+" "+tags)});
  }
  const rank = r => r.priority >= 0 ? r.priority :
    {Journal:100, Report:110, Code:120, Data:130, Other:140}[r.type];
  rows.sort((a,b)=>rank(a)-rank(b));
  return rows;
}

function search(index, query, type){
  const words = normal(query).split(/\s+/).filter(Boolean);
  const counts = Object.fromEntries(Object.keys(types).map(k=>[k,0]));
  const exact=[], other=[];
  for(const r of index){
    if(!words.every(w=>r.hint.includes(w))) continue;
    counts.All++;
    counts[r.type]++;
    if(type!=="All" && type!==r.type) continue;
    if(words.length && r.type==="Report" && normal(r.name.slice(0,-3))===words.join(" ")) exact.push(r);
    else other.push(r);
  }
  return {rows:exact.concat(other),counts};
}

function mount(data){
  const $ = id=>document.getElementById(id);
  const make = (tag,text) => {
    const el=document.createElement(tag);
    if(text!==undefined) el.textContent=text;
    return el;
  };
  const index=buildIndex(data), buttons={}, pageSize=18;
  let current="All", page=0, matches=[];
  $("summary").textContent = fmt(data.files.length)+" files and "+fmt(data.journal.length)
    +" ledger entries at "+data.commit.slice(0,8)+".";
  $("commit").textContent="Commit "+data.commit;
  $("proof").textContent="Inventory SHA-256 "+data.digest;
  function paint(){
    const n=matches.length, start=page*pageSize, end=Math.min(start+pageSize,n);
    const rows=$("rows");
    rows.replaceChildren();
    rows.hidden=n===0;
    $("empty").hidden=n>0;
    for(const row of matches.slice(start,end)){
      const card=make("article"), item=make("div"), link=make("a",row.name);
      link.href=row.link;
      link.target="_blank";
      link.rel="noreferrer noopener";
      item.append(link);
      if(row.meta) item.append(make("small",row.meta));
      card.append(make("span",row.type),item);
      if(row.bytes!==undefined) card.append(make("aside",fmt(row.bytes)+" B"));
      rows.append(card);
    }
    $("status").textContent=n ? fmt(start+1)+"–"+fmt(end)+" of "+fmt(n)+" matches" : "No matches";
    $("number").textContent=n ? "Page "+fmt(page+1)+" of "+fmt(Math.ceil(n/pageSize)) : "";
    $("prev").disabled=page===0;
    $("next").disabled=end>=n;
  }
  function filter(){
    const result = search(index,$("q").value,current);
    page=0;
    matches=result.rows;
    for(const [t,button] of Object.entries(buttons)){
      button.setAttribute("aria-pressed",String(t===current));
      button.lastChild.textContent=fmt(result.counts[t]);
    }
    paint();
  }
  for(const [type,caption] of Object.entries(types)){
    const btn=make("button",caption+" ");
    btn.type="button";
    btn.append(make("span",""));
    btn.addEventListener("click",()=>{current=type;filter();});
    $("types").append(btn);
    buttons[type]=btn;
  }
  function turn(step){
    if(page+step<0 || (page+step)*pageSize>=matches.length) return;
    page+=step;
    paint();
    $("rows").querySelector("a").focus({preventScroll:true});
    $("status").scrollIntoView({block:"start"});
  }
  $("controls").addEventListener("reset",e=>{
    e.preventDefault();
    $("q").value="";
    current="All";
    filter();
    $("q").focus();
  });
  $("controls").addEventListener("submit",e=>{e.preventDefault();filter();});
  $("q").addEventListener("input",filter);
  $("prev").addEventListener("click",()=>turn(-1));
  $("next").addEventListener("click",()=>turn(1));
  filter();
}

if(typeof document!=="undefined") mount(catalogue);
