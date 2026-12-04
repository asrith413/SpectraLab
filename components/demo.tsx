"use client";
import {Suspense,useEffect,useState} from "react";
import {Database,Radio,ShieldCheck} from "lucide-react";
import Link from "next/link";
import {useSearchParams} from "next/navigation";
import {getPilot,Pilot,BUNDLES,bundleLabel,num} from "./pilot";
import {Empty,Heading,Shell} from "./shell";
import {Lab} from "./detection";
import {PublicReports,Results} from "./evaluation";
import {ConfirmationStudy,StudyLink} from "./study";

export default function Demo(){return <Suspense fallback={<Shell active="detection" demo><Empty title="Loading evaluated pilot">Loading detector weights and calibration.</Empty></Shell>}><PilotWorkspace/></Suspense>;}
function PilotWorkspace(){
 const params=useSearchParams(),raw=params.get("view")??"detection";
 const view=["overview","signals","detection","experiments","datasets","models","reports","settings","study"].includes(raw)?raw:"detection";
 return <Shell active={view} demo>{view==="study"?<ConfirmationStudy/>:<PilotContent view={view}/>}</Shell>;
}
function PilotContent({view}:{view:string}){
 const [pilot,setPilot]=useState<Pilot|null>(null),[error,setError]=useState("");
 useEffect(()=>{getPilot().then(setPilot).catch(e=>setError(e.message));},[]);
 return !pilot?<Empty title={error?"Pilot unavailable":"Loading evaluated pilot"}>{error||"Loading detector weights, calibration, and independent examples."}</Empty>: <DemoContent view={view} pilot={pilot}/>;
}
function DemoContent({view,pilot}:{view:string;pilot:Pilot}){
 const {manifest,evaluation,calibration,examples}=pilot;
 if(view==="detection"||view==="signals")return <Lab key={view} pilot={pilot} manifest={manifest} examples={examples} calibration={calibration} inspect={view==="signals"}/>;
 if(view==="overview"||view==="experiments")return <><Heading title={view==="overview"?"Pilot overview":"Experiments"} desc={view==="overview"?"The historical pilot used to develop the confirmation study.":"Explore the historical AE and DAE comparison across three calibration policies."}><Link className="button primary" href={view==="overview"?"/demo/":"/app/experiments/"}>{view==="overview"?"Open Detection Lab":"Open training workspace"}</Link></Heading><StudyLink/><Results manifest={manifest} evaluation={evaluation} calibration={calibration} comparison={view==="experiments"}/></>;
 if(view==="reports")return <><Heading title="Reports" desc="Download the frozen pilot evaluation and its provenance."/><StudyLink/><PublicReports manifest={manifest} evaluation={evaluation} calibration={calibration}/></>;
 if(view==="datasets")return <><Heading title="Datasets" desc="Inspect the synthetic protocol and the isolated example collection."/><section className="panel big-panel"><div className="panel-head"><div><h2><Database size={18}/> Synthetic PSK / QAM</h2><p>Grouped pulse-shaped complex baseband</p></div><Link className="button primary" href="/demo/?view=signals">Inspect examples</Link></div><dl className="facts"><div><dt>Shape</dt><dd>{manifest.shape.join(" × ")}</dd></div><div><dt>Classes</dt><dd>{[...manifest.config.known,...manifest.config.unknown].join(", ")}</dd></div><div><dt>Nominal SNR</dt><dd>{manifest.config.snrs.join(", ")} dB</dd></div><div><dt>Partitions</dt><dd>{Object.entries(manifest.counts).map(([k,v])=>k+" "+v).join(" · ")}</dd></div><div><dt>Sampling rate</dt><dd>{manifest.sample_rate?.toLocaleString()} samples/s</dd></div><div><dt>Aligned references</dt><dd>Available · source grouping verified</dd></div></dl><p className="panel-copy hash">{manifest.fingerprint}</p></section></>;
 if(view==="models")return <><Heading title="Detector Models" desc="Immutable model weights, input normalization, and calibration policies."/><div className="method-grid">{BUNDLES.filter(b=>calibration[b]).map(b=><article className="panel method-card" key={b}><ShieldCheck size={21}/><h2>{bundleLabel(b)}</h2><p>{manifest.id} · {manifest.input} · [2, 128]</p><p>{calibration[b].count} calibration windows · global cut {num(calibration[b].global_threshold,5)}</p><Link className="button secondary compact" href={"/demo/?bundle="+b}>Load detector</Link></article>)}</div></>;
 return <><Heading title="Settings" desc="Pilot access and appearance."/><section className="panel method-card"><Radio/><h2>Pilot workspace</h2><p>Signal inspection and inference run within a bounded public sample collection. Dataset imports, training, and saved analyses are available from a connected workspace.</p><Link className="button primary" href="/app/">Open workspace</Link></section></>;
}
