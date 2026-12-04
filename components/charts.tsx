"use client";
import {useEffect,useMemo,useRef,useState} from "react";
import {Crosshair, Download, ScanLine} from "lucide-react";
import {download, IQ} from "./pilot";

type Trace={name:string;x:number[];y:(number|null)[];color:string;mode?:string;dash?:string};
type Plot={react:(div:HTMLElement,data:unknown[],layout:unknown,config:unknown)=>Promise<unknown>;purge:(div:HTMLElement)=>void;relayout:(div:HTMLElement,update:unknown)=>void;downloadImage:(div:HTMLElement,opts:unknown)=>void};
let bundle:Promise<Plot>|undefined;
const load=()=>bundle??=import("plotly.js-basic-dist-min").then(mod=>mod.default as unknown as Plot);
export const PALETTE=["#1769c2","#7856b8","#0c8c83","#af650f","#60748a"];
const DARK_PALETTE=["#76b9ff","#c1a9fe","#63d4be","#f8c477","#b6c7d9"];
export function Chart({traces,xlabel,ylabel,percent=false,height=255,details=true,title="Signal plot",equal=false,responsiveHeight=false}:{traces:Trace[];xlabel:string;ylabel:string;percent?:boolean;height?:number;details?:boolean;title?:string;equal?:boolean;responsiveHeight?:boolean}){
  const element=useRef<HTMLDivElement>(null);
  const [error,setError]=useState(false);
  const [ready,setReady]=useState(false);
  const [dark,setDark]=useState(false);
  const [compact,setCompact]=useState(false);
  const [showDetails,setShowDetails]=useState(false);
  const plotHeight=responsiveHeight&&compact?Math.min(height,270):height;
  const colors=useMemo(()=>traces.map(t=>dark?DARK_PALETTE[PALETTE.indexOf(t.color)]??t.color:t.color),[traces,dark]);
  const sharedX=useMemo(()=>!equal&&traces.every(t=>t.x.length===traces[0].x.length&&t.x.every((x,index)=>x===traces[0].x[index])),[traces,equal]);
  useEffect(()=>{
    const div=element.current;
    if(!div||!responsiveHeight)return;
    const observe=new ResizeObserver(([entry])=>setCompact(entry.contentRect.width<520));
    observe.observe(div);
    return ()=>observe.disconnect();
  },[responsiveHeight]);
  useEffect(()=>{
    const root=document.documentElement;
    const sync=()=>setDark(root.dataset.theme==="dark");
    sync();const observer=new MutationObserver(sync);observer.observe(root,{attributes:true,attributeFilter:["data-theme"]});
    return ()=>observer.disconnect();
  },[]);
  useEffect(()=>{
    let alive=true;const div=element.current;
    load().then(p=>{
      if(!div||!alive)return;
      const grid=dark?"#263851":"#e8edf4", color=dark?"#afbed1":"#62748b";
      const axis={gridcolor:grid,zerolinecolor:dark?"#324660":"#dbe3ee",linecolor:grid,tickfont:{size:11,color},automargin:true};
      return p.react(div,traces.map((t,i)=>({type:"scatter",x:t.x,y:t.y,name:t.name,mode:t.mode??"lines",line:{color:colors[i],width:1.7,dash:t.dash},marker:{color:colors[i],size:5,opacity:.7},hovertemplate:percent?"%{y:.1%}<extra>%{fullData.name}</extra>":equal?"%{x:.4f}, %{y:.4f}<extra>%{fullData.name}</extra>":"%{y:.4f}<extra>%{fullData.name}</extra>"})),{
        template:"none",paper_bgcolor:"transparent",plot_bgcolor:"transparent",font:{family:"Inter Variable, sans-serif",color},margin:{l:48,r:22,t:8,b:49},
        height:plotHeight,showlegend:false,hovermode:equal?"closest":"x unified",uirevision:xlabel+ylabel+title,
        xaxis:{...axis,title:{text:xlabel,standoff:14,font:{size:11}},fixedrange:false},
        yaxis:{...axis,title:{text:ylabel,standoff:9,font:{size:11}},tickformat:percent?".0%":undefined,range:percent?[0,1.03]:undefined,scaleanchor:equal?"x":undefined}
      },{responsive:true,displayModeBar:false,scrollZoom:false,displaylogo:false}).then(()=>{if(alive)setReady(true);});
    }).catch(()=>{if(alive)setError(true);});
    return ()=>{alive=false;};
  },[traces,xlabel,ylabel,percent,plotHeight,dark,title,equal,colors]);
  useEffect(()=>{const div=element.current;return()=>{if(div&&bundle)void bundle.then(p=>p.purge(div)).catch(()=>{});};},[]);
  function reset(){void load().then(p=>{if(element.current)p.relayout(element.current,{"xaxis.autorange":true,"yaxis.autorange":!percent,...(percent?{"yaxis.range":[0,1.03]}:{})});});}
  return <div className="chart">
    <div className="chart-tools">
      <div className="legend">{traces.map((t,i)=><span key={t.name}><i className={t.dash?"legend-"+t.dash:undefined} style={{color:colors[i]}}/>{t.name}</span>)}</div>
      <div className="toolbar"><button className="icon-button" title="Reset zoom" aria-label="Reset zoom" onClick={reset} disabled={!ready}><ScanLine size={16}/></button><button className="icon-button" title="Download chart image" aria-label="Download chart image" disabled={!ready} onClick={()=>void load().then(p=>{if(element.current)p.downloadImage(element.current,{format:"png",filename:title.toLowerCase().replaceAll(" ","-"),width:1000,height:440});})}><Download size={15}/></button></div>
    </div>
    {error&&<div className="notice">The chart could not load. Open the data details to inspect its values.</div>}
    <div ref={element} style={{minHeight:error?0:plotHeight}} aria-label={title} role="img"/>
    {details&&<details className="chart-data" onToggle={event=>setShowDetails(event.currentTarget.open)}>
      <summary><Crosshair size={13}/> Data details</summary>
      {showDetails&&<><div className="table-scroll" role="region" aria-label={title+" data"} tabIndex={0}>
        <table><caption className="sr-only">{title} values</caption>
          <thead><tr>{sharedX?<><th scope="col">{xlabel}</th>{traces.map(t=><th scope="col" key={t.name}>{t.name}</th>)}</>:traces.flatMap(t=>[<th scope="col" key={t.name+"x"}>{t.name} {xlabel}</th>,<th scope="col" key={t.name+"y"}>{t.name} {ylabel}</th>])}</tr></thead>
          <tbody>{Array.from({length:Math.max(0,...traces.map(t=>t.x.length))},(_,i)=><tr key={i}>{sharedX?<><th scope="row">{traces[0]?.x[i]?.toFixed(2)}</th>{traces.map(t=><td key={t.name}>{t.y[i]==null?"Unavailable":percent?(t.y[i]!*100).toFixed(2)+"%":t.y[i]!.toFixed(5)}</td>)}</>:traces.flatMap(t=>[<td key={t.name+"x"}>{t.x[i]?.toFixed(5)??"Unavailable"}</td>,<td key={t.name+"y"}>{t.y[i]?.toFixed(5)??"Unavailable"}</td>])}</tr>)}</tbody>
        </table>
      </div><button className="button secondary compact" onClick={()=>download("chart-data.csv",["series,x,y",...traces.flatMap(t=>t.x.map((x,i)=>[t.name,x,t.y[i]].join(",")))].join("\n"),"text/csv")}>Export chart CSV</button></>}
    </details>}
  </div>;
}
export function bins(iq:IQ,rate:number|null){
  const n=iq[0].length;
  const x=Array.from({length:n},(_,i)=>(i-n/2)/n*(rate??1));
  const y=x.map((_,j)=>{
    const k=j-n/2;let real=0,imag=0;
    for(let i=0;i<n;i++){
      const a=2*Math.PI*k*i/n,w=.5-.5*Math.cos(2*Math.PI*i/(n-1));
      real+=w*(iq[0][i]*Math.cos(a)+iq[1][i]*Math.sin(a));imag+=w*(iq[1][i]*Math.cos(a)-iq[0][i]*Math.sin(a));
    }
    return 10*Math.log10(Math.max((real*real+imag*imag)/(n*n),1e-12));
  });
  return {x,y};
}
