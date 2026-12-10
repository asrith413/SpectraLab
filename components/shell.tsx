"use client";
import {Activity, ArrowUpRight, AudioLines, BookOpen, Boxes, ChartNoAxesCombined, Command, Database, FileText, FlaskConical, LayoutGrid, Menu, Moon, Radio, ScanLine, Settings, Sun, X} from "lucide-react";
import Link from "next/link";
import {useEffect,useRef,useState} from "react";

const NAV=[
 {slug:"overview",label:"Overview",icon:LayoutGrid},
 {slug:"signals",label:"Signal Explorer",icon:AudioLines},
 {slug:"detection",label:"Detection Lab",icon:ScanLine},
 {slug:"experiments",label:"Experiments",icon:FlaskConical},
 {slug:"datasets",label:"Datasets",icon:Database},
 {slug:"models",label:"Detector Models",icon:Boxes},
 {slug:"reports",label:"Reports",icon:FileText},
 {slug:"methodology",label:"Methodology",icon:BookOpen},
 {slug:"settings",label:"Settings",icon:Settings}
];
const RESEARCH={slug:"research",label:"Neural Network Explorer",icon:FlaskConical};
const STUDY={slug:"study",label:"Confirmation Study",icon:ChartNoAxesCombined};
const DEMO_LINK:Record<string,string>={study:"/demo/?view=study",overview:"/demo/?view=overview",signals:"/demo/?view=signals",detection:"/demo/",experiments:"/demo/?view=experiments",datasets:"/demo/?view=datasets",models:"/demo/?view=models",reports:"/demo/?view=reports",methodology:"/methodology/",settings:"/demo/?view=settings"};
export function Brand({light=false}:{light?:boolean}){return <Link className={"brand "+(light?"brand-light":"")} href="/"><span className="brand-mark"><Activity size={21} strokeWidth={2.55}/></span><span>Spectra<span>Lab</span></span></Link>;}
export function Shell({active,demo=false,children,workspace="Research workspace"}:{active:string;demo?:boolean;children:React.ReactNode;workspace?:string}){
 const [dark,setDark]=useState(false),[menu,setMenu]=useState(false),[query,setQuery]=useState("");
 const dialog=useRef<HTMLDialogElement>(null),menuButton=useRef<HTMLButtonElement>(null),sidebar=useRef<HTMLElement>(null);
 const [narrow,setNarrow]=useState(false);
 const entries=demo?[...NAV,STUDY,RESEARCH]:[...NAV,RESEARCH];
 function command(){if(dialog.current&&!dialog.current.open)dialog.current.showModal();}
 function closeNavigation(){setMenu(false);requestAnimationFrame(()=>menuButton.current?.focus());}
 useEffect(()=>{
   const media=matchMedia("(max-width: 800px)");
   function sync(){setNarrow(media.matches);if(!media.matches)setMenu(false);}
   sync();media.addEventListener("change",sync);return()=>media.removeEventListener("change",sync);
 },[]);
 useEffect(()=>{
   if(!menu||!narrow)return;
   const focus=requestAnimationFrame(()=>sidebar.current?.querySelector<HTMLElement>('a[aria-current="page"]')?.focus());
   function escape(event:KeyboardEvent){if(event.key==="Escape"){event.preventDefault();closeNavigation();}}
   window.addEventListener("keydown",escape);
   return()=>{cancelAnimationFrame(focus);window.removeEventListener("keydown",escape);};
 },[menu,narrow]);
 useEffect(()=>{
   const saved=localStorage.getItem("spectra-theme")==="dark";setDark(saved);document.documentElement.dataset.theme=saved?"dark":"light";
   function key(e:KeyboardEvent){if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==="k"){e.preventDefault();command();}}
   document.addEventListener("keydown",key);return()=>document.removeEventListener("keydown",key);
 },[]);
 function toggle(){setDark(!dark);document.documentElement.dataset.theme=dark?"light":"dark";localStorage.setItem("spectra-theme",dark?"light":"dark");}
 function href(slug:string){if(slug==="research")return "/research/";return demo?DEMO_LINK[slug]:slug==="overview"?"/app/":"/app/"+slug+"/";}
 return <div className="application">
   {menu&&<button className="nav-scrim" tabIndex={-1} aria-label="Close navigation" onClick={closeNavigation}/>}
   <aside id="workspace-navigation" ref={sidebar} className={"sidebar "+(menu?"sidebar-open":"")} inert={narrow&&!menu} role={narrow&&menu?"dialog":undefined} aria-modal={narrow&&menu?true:undefined} aria-label={narrow&&menu?"Workspace menu":undefined} onKeyDown={event=>{
     if(!narrow||!menu)return;
     if(event.key==="Tab"){
       const links=sidebar.current?.querySelectorAll<HTMLElement>("a[href], button:not([disabled])");
       if(!links?.length)return;
       const first=links[0],last=links[links.length-1];
       if(event.shiftKey&&document.activeElement===first){event.preventDefault();last.focus();}
       else if(!event.shiftKey&&document.activeElement===last){event.preventDefault();first.focus();}
     }
   }}>
     <Brand light/>
     <div className="workspace-switch"><span className="workspace-icon"><Radio size={17}/></span><span><strong>{demo?"Pilot workspace":workspace}</strong><small>{demo?"PUBLIC DEMO":"RESEARCH WORKSPACE"}</small></span></div>
     <nav aria-label="Workspace navigation">{[["WORKSPACE",0,4],["ARTIFACTS",4,7],["RESOURCES",7,9]].map(([name,start,end])=><div className="nav-group" key={name}><p>{name}</p>{NAV.slice(Number(start),Number(end)).map(({slug,label,icon:Icon})=><Link key={slug} href={href(slug)} onClick={()=>setMenu(false)} className={active===slug?"nav-active":""} aria-current={active===slug?"page":undefined}><Icon size={18}/>{label}</Link>)}</div>)}{demo&&<div className="nav-group"><p>RESEARCH</p><Link href={href("study")} onClick={()=>setMenu(false)} className={active==="study"?"nav-active":""} aria-current={active==="study"?"page":undefined}><STUDY.icon size={18}/>{STUDY.label}</Link><Link href={href("research")} onClick={()=>setMenu(false)} className={active==="research"?"nav-active":""} aria-current={active==="research"?"page":undefined}><RESEARCH.icon size={18}/>{RESEARCH.label}</Link></div>}</nav>
     <div className="sidebar-foot"><div className="sidebar-indicator"><span/> {demo?"Evaluated CPU pilot":"Research workspace"}</div><Link href={demo?"/app/":"/demo/"}>{demo?"Open workspace":"Public demonstration"} <ArrowUpRight size={14}/></Link></div>
   </aside>
   <div className="application-body" inert={narrow&&menu}>
     <header className="topbar"><div className="crumb"><button ref={menuButton} className="icon-button mobile-menu" onClick={()=>setMenu(true)} aria-label="Open navigation" aria-expanded={menu} aria-controls="workspace-navigation"><Menu size={22}/></button><span>{demo?"Pilot workspace":workspace}</span><b>/</b><strong>{entries.find(x=>x.slug===active)?.label??"Overview"}</strong></div><div className="top-actions"><button className="command-button" onClick={command} aria-label="Open command palette"><Command size={15}/> <span>Quick jump</span><kbd>Ctrl K</kbd></button><button className="icon-button" title="Change theme" aria-label={dark?"Light theme":"Dark theme"} onClick={toggle}>{dark?<Sun size={17}/>:<Moon size={17}/>}</button><Link className="avatar" aria-label="Workspace settings" href={href("settings")}>{demo?"SL":"RF"}</Link></div></header>
     <main id="main" className="main">{children}</main>
   </div>
   <dialog ref={dialog} className="palette" aria-labelledby="command-title"><header><strong id="command-title">Quick jump</strong><button className="icon-button" aria-label="Close quick jump" onClick={()=>dialog.current?.close()}><X size={18}/></button></header><input aria-label="Filter destinations" placeholder="Find a destination…" value={query} onChange={e=>setQuery(e.target.value)} autoFocus/>{entries.filter(n=>n.label.toLowerCase().includes(query.toLowerCase())).map(({slug,label,icon:Icon})=><Link key={slug} href={href(slug)} onClick={()=>dialog.current?.close()}><Icon size={16}/>{label}</Link>)}</dialog>
 </div>;
}
export function Heading({title,desc,children}:{title:string;desc:string;children?:React.ReactNode}){return <header className="page-heading"><div><h1>{title}</h1><p>{desc}</p></div>{children}</header>;}
export function Empty({title,children}:{title:string;children:React.ReactNode}){return <div className="empty"><ChartNoAxesCombined size={26}/><h2>{title}</h2><div>{children}</div></div>;}
