"use strict";
const analysisData = JSON.parse(byId("data").textContent);
const roleLabels = {G:"Arqueros",D:"Defensas",M:"Mediocampistas",F:"Delanteros"};
const periodLabels = ["1–15","16–30","31–45+","46–60","61–75","76–90+"];
const palette = ["#147e5c","#7650ad","#1568a9","#c46a20","#b34e61"];
const signColor = value => value >= 0 ? "#147e5c" : "#b34e61";
const format = value => new Intl.NumberFormat("es-CL",{maximumFractionDigits:2}).format(value);
const label = p => p.name+" · "+p.team;
const globalTeam = () => byId("analysis-team").value;
let view = "impacto";

options("analysis-team",["Todos los equipos",...teamNames]);
options("analysis-role",["Todas las posiciones",...Object.values(roleLabels)]);
options("compare-role",Object.values(roleLabels));

function eligible(p){
  return (globalTeam()==="Todos los equipos" || p.team===globalTeam()) &&
    (byId("analysis-role").value==="Todas las posiciones" || roleLabels[p.role]===byId("analysis-role").value);
}
function charts(){
  const target=byId("charts");
  for(const old of target.querySelectorAll(".plot")) Plotly.purge(old);
  target.replaceChildren();
  return target;
}
function panel(parent,title,description){
  const section=node("section",null);
  section.textContent="";
  section.append(node("h2",title));
  if(description) section.append(node("p",description,"context"));
  parent.append(section);
  return section;
}
function plot(parent,data,axes={}){
  const div=node("div","","plot");
  parent.append(div);
  const common={automargin:true,gridcolor:"#e3ebe3",zerolinecolor:"#91a89a",title:{standoff:12}};
  const {x,y,...rest}=axes;
  const layout={paper_bgcolor:"#ffffff",plot_bgcolor:"#ffffff",font:{family:"Segoe UI, sans-serif",color:"#142620"},
    margin:{l:45,r:30,t:16,b:55},height:365,hovermode:"closest",showlegend:false,
    xaxis:{...common,title:{...common.title,text:x}},yaxis:{...common,title:{...common.title,text:y}},...rest};
  if(!data.some(trace=>(trace.x??trace.r??[]).length)){
    div.replaceWith(node("p","Sin datos suficientes con estos filtros.","context"));
    return;
  }
  Plotly.newPlot(div,data,layout,{responsive:true,displaylogo:false,modeBarButtonsToRemove:["lasso2d","select2d"]});
}
function scatter(rows,x,y,color,unit,text=label,minutes="mins"){
  const data = rows.filter(p=>Number.isFinite(p[x]) && Number.isFinite(p[y]));
  return {type:"scatter",mode:"markers",x:data.map(p=>p[x]),y:data.map(p=>p[y]),text:data.map(text),
    customdata:data.map(p=>[p[minutes]??p.mins, p[color]]),
    marker:{size:data.map(p=>Math.min(23,6+Math.sqrt(p[minutes]??p.mins)/3)),
      color:data.map(p=>p[color]??0),colorscale:color.startsWith("pm")?[[0,"#b34e61"],[.5,"#dfe5db"],[1,"#147e5c"]]:"Viridis",
      ...(color.startsWith("pm")?{cmid:0}:{}),showscale:true,colorbar:{title:{text:unit},thickness:12},opacity:.8,
      line:{color:"#fff",width:.65}},
    hovertemplate:"<b>%{text}</b><br>%{x} · %{y}<br>Minutos: %{customdata[0]:.0f}<br>"+unit+": %{customdata[1]:.2f}<extra></extra>"};
}
function ranking(rows,metric,name=label){
  const sorted=rows.filter(p=>Number.isFinite(p[metric])).sort((a,b)=>a[metric]-b[metric]);
  const sample=[...sorted.slice(0,6),...sorted.slice(-6)].filter((p,i,l)=>l.indexOf(p)===i);
  return {type:"bar",orientation:"h",x:sample.map(p=>p[metric]),y:sample.map(name),
    marker:{color:sample.map(p=>signColor(p[metric]))},customdata:sample.map(p=>p.entries??p.pm_mins??p.mins),
    hovertemplate:"%{y}<br>Valor: %{x:+.2f}<br>Muestra: %{customdata:.0f}<extra></extra>"};
}
const line={color:"#819987",dash:"dot",width:1};
const horizontal=y=>({type:"line",xref:"paper",x0:0,x1:1,y0:y,y1:y,line});
const vertical=x=>({type:"line",yref:"paper",y0:0,y1:1,x0:x,x1:x,line});
function dataTable(parent,headers,values){
  const wrap=node("div","","scroll"),table=node("table","");
  const head=node("thead",""),tr=node("tr","");
  for(const title of headers){const th=node("th",title);th.scope="col";tr.append(th);}
  head.append(tr);
  const body=node("tbody","");
  for(const cells of values) body.append(row(cells));
  if(!values.length){const empty=row(["Sin datos suficientes con estos filtros."]);empty.firstChild.colSpan=headers.length;body.append(empty);}
  table.append(head,body);wrap.append(table);parent.append(wrap);
}
function pct(value,total){return total?100*value/total:null;}
function median(values){
  const ordered=values.slice().sort((a,b)=>a-b);
  const center=Math.floor(ordered.length/2);
  return ordered.length%2?ordered[center]:(ordered[center-1]+ordered[center])/2;
}
function pmCharts(parent,filtered){
  const p=filtered.filter(x=>x.pm!==null);
  const max=Math.max(1,...p.map(x=>Math.max(x.gf,x.ga)));
  plot(panel(parent,"Goles a favor y en contra con el jugador en cancha","Por debajo de la diagonal, su equipo marcó más de lo que recibió mientras jugó. El color muestra el saldo por 90 minutos."),
    [scatter(p,"gf","ga","pm","+/−/90",label,"pm_mins")],
    {x:"Goles a favor",y:"Goles en contra",shapes:[{type:"line",x0:0,y0:0,x1:max,y1:max,line}]});
  for(const [field,title,axis] of [["pm_raw","Extremos del saldo acumulado","Goles de diferencia"],["pm","Extremos del saldo por 90","+/−/90"]]){
    plot(panel(parent,title,"La muestra de cada barra indica los minutos jugados."),
      [ranking(p,field)],{x:axis,margin:{l:110,r:28,t:12,b:50}});
  }
}
function offenseCharts(parent,filtered){
  const minShots=Math.max(1,Number(byId("shots-min").value)||3);
  const shooters=filtered.filter(p=>p.shots>=minShots).map(p=>({...p,conversion:pct(p.g,p.shots),accuracy:pct(p.sot,p.shots)}));
  const shots=[
    ["Goles y asistencias","El color indica contribuciones de gol por 90 minutos.",filtered,"g","a","ga90","G+A/90","Goles","Asistencias"],
    ["Conversión","Compara el volumen de tiros con los goles obtenidos.",shooters,"shots","g","conversion","% gol","Tiros","Goles"],
    ["Precisión de remate","Compara el volumen de tiros con los que fueron al arco.",shooters,"shots","sot","accuracy","% al arco","Tiros","Tiros al arco"],
  ];
  for(const [title,desc,rows,x,y,color,unit,xName,yName] of shots)
    plot(panel(parent,title,desc),[scatter(rows,x,y,color,unit)],{x:xName,y:yName});
}
function productionCharts(parent,filtered){
  const rows=filtered.map(p=>({...p,contributions:p.g+p.a}));
  for(const [key,rate,title] of [["g","g90","Goles"],["a","a90","Asistencias"],["contributions","ga90","Goles + asistencias"]])
    plot(panel(parent,title+" y tiempo de juego","El eje vertical muestra producción total. El color indica producción por 90 minutos."),
      [scatter(rows,"mins",key,rate,"Por 90")],{x:"Minutos",y:title});
}
function goalCharts(parent){
  const team=globalTeam();
  const goals=analysisData.goals.filter(g=>team==="Todos los equipos"||g[0]===team||g[1]===team);
  const bucket=minute=>Math.min(5,Math.floor(Math.max(0,minute-1)/15));
  const bySide=team==="Todos los equipos"?[["Goles",goals,palette[0]]]:
    [["A favor",goals.filter(g=>g[0]===team),palette[0]],["En contra",goals.filter(g=>g[1]===team),palette[4]]];
  // Preserve the original bands, including first-half stoppage time.
  const band = goal => {
    const match=String(goal[2]).match(/\d+/);
    return match?bucket(Number(match[0])):bucket(goal[3]);
  };
  plot(panel(parent,"Goles por tramo del partido","Al seleccionar un equipo, la distribución separa goles a favor y en contra."),
    bySide.map(([name,data,color])=>({name,type:"bar",x:periodLabels,y:periodLabels.map((_,i)=>data.filter(g=>band(g)===i).length),marker:{color}})),
    {x:"Franja de minutos",y:"Goles",barmode:"group",showlegend:true});
  plot(panel(parent,"Minuto de cada gol"),
    bySide.map(([name,data,color])=>({name,type:"scatter",mode:"markers",x:data.map(g=>g[3]),y:data.map(()=>name),
      text:data.map(g=>g[0]+" vs "+g[1]+" · "+g[4]),marker:{color,size:8,opacity:.45},
      hovertemplate:"%{text}<br>Minuto %{x}<extra></extra>"})),{x:"Minuto",showlegend:false});
}
function subCharts(parent){
  const min=Math.max(1,Number(byId("subs-min").value)||2),team=globalTeam();
  const events=analysisData.subs.filter(e=>team==="Todos los equipos"||e[2]===team);
  const groups=new Map();
  for(const e of events){
    if(e[0]===null) continue;
    const key=e[0]+":"+e[2];
    const p=groups.get(key)??{name:e[1],team:e[2],entries:0,total:0};
    p.entries++;p.total+=e[4];groups.set(key,p);
  }
  const players=[...groups.values()].filter(p=>p.entries>=min).map(p=>({...p,impact:p.total/p.entries}));
  plot(panel(parent,"Impacto después del ingreso","Saldo medio del equipo desde el ingreso hasta el final. La muestra por barra es el número de entradas; el saldo también depende del contexto del partido."),
    [ranking(players,"impact")],{x:"Saldo medio",margin:{l:115,r:28,t:12,b:50}});
  plot(panel(parent,"Minuto de ingreso e impacto"),
    [{type:"scatter",mode:"markers",x:events.map(e=>e[3]),y:events.map(e=>e[4]),
      text:events.map(e=>e[1]+" · "+e[2]+" · "+e[5]),marker:{color:events.map(e=>signColor(e[4])),opacity:.36,size:8},
      hovertemplate:"%{text}<br>Ingreso: %{x}′<br>Saldo posterior: %{y:+}<extra></extra>"}],{x:"Minuto",y:"Saldo posterior"});
}
function scouting(parent){
  const pool=players.filter(p=>eligible(p) && p.pm_mins>=90 && p.pm!==null);
  if(!pool.length){panel(parent,"Mapa de oportunidades","Sin jugadores con 90 minutos para estos filtros.");return;}
  const minutes=median(pool.map(p=>p.pm_mins)),impact=median(pool.map(p=>p.pm));
  plot(panel(parent,"Minutos e impacto","Las líneas son las medianas del grupo filtrado. Arriba a la izquierda están los jugadores con menos minutos y un saldo mayor al habitual en ese grupo."),
    [scatter(pool,"pm_mins","pm","pm","+/−/90",label,"pm_mins")],{x:"Minutos",y:"+/− por 90",shapes:[vertical(minutes),horizontal(impact)]});
  const candidates=pool.filter(p=>p.pm_mins<minutes && p.pm>impact).sort((a,b)=>b.pm-a.pm).slice(0,15);
  dataTable(panel(parent,"Candidatos para revisar","El más/menos sirve para abrir una revisión de partidos, porque también refleja al equipo y a los rivales."),["Jugador","Equipo","Min.","+/−/90","G+A/90"],
    candidates.map(p=>[p.name,p.team,format(p.pm_mins),format(p.pm),p.ga90===null?"—":format(p.ga90)]));
}
function percentile(pool,p,key){
  const value=p.profile[key]??0;
  const below=pool.filter(other=>(other.profile[key]??0)<value).length;
  const tied=pool.filter(other=>(other.profile[key]??0)===value).length;
  return tied ? 100*(below+(tied+1)/2)/pool.length : 100*below/pool.length;
}
function compareSetup(){
  const role=Object.keys(roleLabels).find(k=>roleLabels[k]===byId("compare-role").value);
  const pool=players.filter(p=>p.role===role && p.mins>=90).sort((a,b)=>b.mins-a.mins);
  for(const [i,id] of ["compare-a","compare-b"].entries()){
    const select=byId(id),before=select.value;
    select.replaceChildren(...pool.map(p=>new Option(label(p),p.id)));
    select.value=pool.some(p=>String(p.id)===before)?before:String(pool[i]?.id??"");
  }
}
function compareCharts(parent){
  const a=players.find(p=>String(p.id)===byId("compare-a").value);
  const b=players.find(p=>String(p.id)===byId("compare-b").value);
  if(!a||!b){panel(parent,"Comparador","Selecciona dos jugadores.");return;}
  const metrics=Object.entries(analysisData.roles[a.role]);
  const population=players.filter(p=>p.role===a.role && p.mins>=90);
  const traces=[a,b].map((p,i)=>{
    const points=metrics.map(([,key])=>percentile(population,p,key));
    const labels=metrics.map(([name])=>name);
    return {name:label(p),type:"scatterpolar",mode:"lines+markers",r:[...points,points[0]],theta:[...labels,labels[0]],
      line:{color:palette[i]},fill:"toself",opacity:.7,hovertemplate:"%{theta}<br>Percentil %{r:.1f}<extra></extra>"};
  });
  plot(panel(parent,"Radar por posición",population.length+" jugadores de referencia de la misma posición con al menos 90 minutos."),
    traces,{polar:{radialaxis:{range:[0,100],ticksuffix:"%"}},showlegend:true,legend:{orientation:"h"}});
  const baseline=traces[0].r;
  const matches=population.filter(p=>p.id!==a.id && p.mins>=270).map(p=>{
    const dist=Math.hypot(...metrics.map(([,k],i)=>percentile(population,p,k)-baseline[i]));
    return {p,similarity:100-dist/Math.sqrt(metrics.length)};
  }).sort((a,b)=>b.similarity-a.similarity).slice(0,10);
  dataTable(panel(parent,"Perfiles similares a "+a.name,"Distancia euclídea entre los percentiles del radar. Los candidatos tienen al menos 270 minutos."),
    ["Jugador","Equipo","Min.","Similitud"],matches.map(({p,similarity})=>[p.name,p.team,format(p.mins),format(similarity)+" %"]));
}
function bestXI(parent){
  const minutes=Math.max(0,Number(byId("xi-min").value)||450);
  const xi=panel(parent,"Mejor XI · 4-4-2","Usa la puntuación por rol del Streamlit. El peso de los minutos, el más/menos y la producción cambia según la posición.");
  const pitch=node("div","","pitch");xi.append(pitch);
  const selected=[];
  for(const [role,count] of Object.entries({F:2,M:4,D:4,G:1})){
    const line=players.filter(p=>p.role===role && p.mins>=minutes).sort((a,b)=>b.xi-a.xi||b.mins-a.mins).slice(0,count);
    const band=node("div","","pitch-line");pitch.append(band);
    for(const p of line){
      const card=node("div","","pitch-player");
      card.append(node("strong",p.name),node("small",p.team+" · "+format(p.xi)));band.append(card);
    }
    selected.push(...line);
  }
  dataTable(xi,["Jugador","Equipo","Posición","Min.","+/−/90","G+A/90","Puntuación"],selected.map(p=>
    [p.name,p.team,p.pos,format(p.mins),p.pm===null?"—":format(p.pm),p.ga90===null?"—":format(p.ga90),format(p.xi)]));
}
const views={impacto:pmCharts,ofensivo:offenseCharts,produccion:productionCharts,comparador:compareCharts,
  goles:goalCharts,sustituciones:subCharts,scouting,xi:bestXI};
function renderAnalysis(){
  const parent=charts();
  const min=Math.max(0,Number(byId("analysis-min").value)||0);
  const cohort=view==="impacto"?players.filter(p=>eligible(p)&&p.pm_mins>=min):players.filter(p=>eligible(p)&&p.mins>=min);
  fromView("teams",view==="equipos");
  fromView("charts",view!=="equipos");
  fromView("common-filters",["impacto","ofensivo","produccion","goles","sustituciones","scouting"].includes(view));
  for(const [id,active] of [["cohort-role",["impacto","ofensivo","produccion","scouting"].includes(view)],
    ["cohort-min",["impacto","ofensivo","produccion"].includes(view)],["shot-filter",view==="ofensivo"],
    ["subs-filter",view==="sustituciones"],["compare-filters",view==="comparador"],["xi-filter",view==="xi"]])
    fromView(id,active);
  views[view]?.(parent,cohort);
}
function fromView(id,visible){byId(id).hidden=!visible;}
for(const button of document.querySelectorAll("[data-view]")) button.addEventListener("click",()=>{
  view=button.dataset.view;
  for(const option of document.querySelectorAll("[data-view]")) option.setAttribute("aria-pressed",String(option===button));
  renderAnalysis();
});
for(const id of ["analysis-team","analysis-role","analysis-min","shots-min","subs-min","xi-min","compare-a","compare-b"])
  byId(id).addEventListener("change",renderAnalysis);
byId("compare-role").addEventListener("change",()=>{compareSetup();renderAnalysis();});
compareSetup();
renderAnalysis();
