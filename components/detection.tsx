"use client";
import {Activity, AudioLines, BookOpen, Check, ChevronLeft, ChevronRight, CircleAlert, Database, FileDown, FlaskConical, Info, LockKeyhole, RotateCcw, ScanLine, ShieldCheck, SlidersHorizontal} from "lucide-react";
import Link from "next/link";
import {useEffect,useMemo,useRef,useState} from "react";
import {bins,Chart,PALETTE} from "./charts";
import {BUNDLES,bundleLabel,download,Manifest,num,predict,Pilot,Policy,Result,Sample,SavedAnalysis,scale,scoreDescription,simulate} from "./pilot";
import {Heading} from "./shell";

type Props = {
 pilot?:Pilot;
 examples:Sample[];
 manifest:Manifest;
 calibration:Record<string,Policy>;
 inspect?:boolean;
 privateMode?:boolean;
 analyze?:(sample:Sample,bundle:string,simulation:boolean,signal:AbortSignal)=>Promise<Result>;
 onSave?:(sample:Sample,bundle:string,override:number|null,simulation:boolean)=>Promise<string>;
 initialBundle?:string;
 snapshot?:SavedAnalysis;
};
type PlotView="Time series"|"I/Q scatter"|"Spectrum";
const PLOTS:PlotView[]=["Time series","I/Q scatter","Spectrum"];
const dbLabel=(value:number|null|undefined,places=2)=>value==null?"Unavailable":num(value,places)+" dB";
const decisionLabel=(rejected:boolean)=>rejected?"Suspected unknown modulation":"Consistent with known classes";
const fallbackLabel=(origin:string)=>origin.startsWith("sparse")?"Sparse calibration bin":origin.startsWith("out")?"Outside calibrated range":"SNR unavailable";

export function Lab({pilot,examples,manifest,calibration,inspect=false,privateMode=false,analyze,onSave,initialBundle,snapshot}:Props){
 const [sampleId,setSampleId]=useState(examples.find(s=>s.id==="qpsk-+6")?.id??examples[0]?.id??"");
 const [mode,setMode]=useState(initialBundle&&calibration[initialBundle]?initialBundle:calibration["dae-estimated"]?"dae-estimated":Object.keys(calibration)[0]??"");
 const [chart,setChart]=useState<PlotView>("Time series");
 const [layers,setLayers]=useState({I:true,Q:true,recon:true,ref:false});
 const [sim,setSim]=useState(false),[db,setDb]=useState(6),[seed,setSeed]=useState(48);
 const [classFilter,setClassFilter]=useState(""),[snrFilter,setSnrFilter]=useState("");
 const [source,setSource]=useState<Sample|null>(null);
 const [prediction,setPrediction]=useState<{sample:Sample;mode:string;result:Result}|null>(null);
 const [busy,setBusy]=useState(false),[saving,setSaving]=useState(false);
 const [override,setOverride]=useState<number|null>(null),[status,setStatus]=useState(""),[error,setError]=useState("");
 const provenance=useRef<HTMLDialogElement>(null),request=useRef<AbortController|null>(null);
 const options=examples.filter(x=>(!classFilter||x.label===classFilter)&&(!snrFilter||String(x.snr)===snrFilter));
 const sample=options.find(s=>s.id===sampleId)??options[0];
 const input=useMemo(()=>snapshot?.sample??source??(sample&&sim&&sample.reference?simulate(sample,db,seed):sample),[sample,sim,db,seed,source,snapshot]);
 const bundle=snapshot?.calibrated.bundle??mode;
 const phase=snapshot?.calibrated??(!inspect&&prediction?.sample===input&&prediction?.mode===bundle?prediction?.result:null);
 const shown=phase?.observed??input?.iq;
 const sampleRate=input?.sample_rate===undefined?manifest.sample_rate:input.sample_rate;
 const reference=input?.reference;
 const reconstruction=phase?.reconstruction;
 const traces=useMemo(()=>{
   if(!shown)return [];
   const samples=Array.from({length:shown[0].length},(_,i)=>i);
   if(chart==="I/Q scatter")return [{name:"Received samples",x:shown[0],y:shown[1],color:PALETTE[0],mode:"markers"},...(reconstruction&&layers.recon?[{name:"Reconstruction",x:reconstruction[0],y:reconstruction[1],color:PALETTE[2],mode:"markers"}]:[])];
   if(chart==="Spectrum")return [{name:"Received spectrum",...bins(shown,sampleRate),color:PALETTE[0]}];
   const normalization=phase&&input?scale(input.iq):1;
   return [ ...(layers.I?[{name:"I channel",x:samples,y:shown[0],color:PALETTE[0]}]:[]),...(layers.Q?[{name:"Q channel",x:samples,y:shown[1],color:PALETTE[1]}]:[]),
     ...(reconstruction&&layers.recon?[{name:"I reconstruction",x:samples,y:reconstruction[0],color:PALETTE[2],dash:"dot"},{name:"Q reconstruction",x:samples,y:reconstruction[1],color:PALETTE[3],dash:"dot"}]:[]),
     ...(layers.ref&&reference?[{name:"I pre-noise reference",x:samples,y:reference[0].map(v=>v/normalization),color:PALETTE[2],dash:"dash"},{name:"Q pre-noise reference",x:samples,y:reference[1].map(v=>v/normalization),color:PALETTE[3],dash:"dash"}]:[]) ];
 },[shown,chart,layers,reconstruction,reference,phase,input,sampleRate]);

 useEffect(()=>{
   if(snapshot)return;
   const query=new URLSearchParams(window.location.search);
   const id=query.get("sample"), requested=query.get("bundle");
   if(id&&examples.some(s=>s.id===id))setSampleId(id);
   if(requested&&calibration[requested])setMode(requested);
 },[examples,calibration,snapshot]);
 useEffect(()=>{
   request.current?.abort();
   setPrediction(null);setOverride(null);setStatus("");setError("");setBusy(false);
   if(snapshot||!input||inspect||!pilot||!bundle||!calibration[bundle])return;
   const timer=setTimeout(()=>{
     try{setPrediction({sample:input,mode:bundle,result:predict(pilot,input,bundle)});}
     catch(e){setError((e as Error).message);}
   },sim?120:10);
   return ()=>clearTimeout(timer);
 },[input,bundle,inspect,pilot,sim,snapshot,calibration]);
 useEffect(()=>()=>request.current?.abort(),[]);

 function changeSample(id:string){
   if(id==="upload")return;
   setSampleId(id);setSource(null);setSim(false);
   const selected=examples.find(x=>x.id===id);
   if(selected){setDb(selected.snr??6);setSeed(selected.noise_seed);}
   const url=new URL(location.href);url.searchParams.set("sample",id);history.replaceState(null,"",url);
 }
 function changeMode(value:string){
   setMode(value);
   const url=new URL(location.href);url.searchParams.set("bundle",value);history.replaceState(null,"",url);
 }
 async function run(){
   if(!input||!bundle)return;
   request.current?.abort();
   const controller=new AbortController();request.current=controller;
   setBusy(true);setError("");setStatus("");setOverride(null);setPrediction(null);
   try{
     const value=analyze?await analyze(input,bundle,sim,controller.signal):pilot?predict(pilot,input,bundle):null;
     if(!controller.signal.aborted&&value)setPrediction({sample:input,mode:bundle,result:value});
   }catch(e){if(!controller.signal.aborted)setError((e as Error).message);}
   finally{if(!controller.signal.aborted)setBusy(false);}
 }
 async function save(){
   if(!onSave||!input||!phase)return;
   setSaving(true);setStatus("");setError("");
   try{setStatus(await onSave(input,bundle,override,sim));}
   catch(e){setError((e as Error).message);}
   finally{setSaving(false);}
 }
 async function upload(file:File){
   try{
     if(file.size>100_000)throw Error("The sample JSON must be under 100 KB.");
     const {iq}=JSON.parse(await file.text());
     if(!Array.isArray(iq)||iq.length!==2||!iq.every((c:unknown)=>Array.isArray(c)&&c.length===128&&c.every(n=>typeof n==="number"&&Number.isFinite(n)&&Math.abs(n)<=1e7)))throw Error("Use a JSON object with an iq array of shape [2,128] containing bounded finite numbers.");
     const upload={id:"uploaded-window",label:"Unlabeled",iq,reference:null,group:null,snr:null,realized:null,noise_seed:0,sample_rate:null};
     setSim(false);setSource(upload);
   }catch(e){setError((e as Error).message);}
 }
 const explored=snapshot?snapshot.override:override;
 const active=explored??phase?.threshold;
 const scoreMinimum = phase ? Math.min(0, phase.score, phase.threshold, active ?? 0) : 0;
 const scoreMaximum = phase ? Math.max(.025, phase.score, phase.threshold, active ?? 0) : .025;
 const scorePosition = (value:number) => (value-scoreMinimum)/(scoreMaximum-scoreMinimum)*85;
 const rejected=phase&&active!==undefined?phase.score>active:false;
 const policy=calibration[bundle];
 const origin=phase?.threshold_origin;
 const fallback=origin?.includes("fallback");
 const condition=origin==="conditional"?"SNR-conditioned":fallback?"global fallback":"global";
 const hasDetector=Boolean(policy&&!snapshot);
 const axis=chart==="Time series"?"Sample index":chart==="I/Q scatter"?"I amplitude":sampleRate?"Baseband frequency (Hz)":"Normalized frequency (cycles/sample)";
 const vertical=chart==="Time series"?(phase?"Normalized amplitude":"Amplitude"):chart==="I/Q scatter"?"Q amplitude":"Relative power (dB)";
 const nominalLabel=sim||snapshot?.calibrated.snr_source==="nominal simulation target"?"Target SNR":"Nominal SNR";
 const title=snapshot?"Saved analysis":inspect?"Signal Explorer":"Detection Lab";
 const overview=snapshot?"Review the preserved signal, detector output, and operating point.":inspect?"Inspect complex baseband samples and trace their provenance.":"Inspect a received signal and see how the detector score compares with its calibrated threshold.";

 return <>
  <Heading title={title} desc={overview}><div className="lab-heading-actions">{snapshot&&<Link className="button secondary" href="/app/detection/">Back to Detection Lab</Link>}<button className="button secondary" onClick={()=>provenance.current?.showModal()}><Info size={16}/> Provenance</button></div></Heading>
  {snapshot&&<p className="snapshot-notice"><LockKeyhole size={16}/> <span>Immutable record <strong className="monotext">{snapshot.id.slice(0,12)}</strong> · {new Date(snapshot.created).toLocaleString()}</span><button className="text-button" onClick={()=>download("analysis-"+snapshot.id+".json",JSON.stringify(snapshot,null,2))}><FileDown size={15}/> Export JSON</button></p>}
  <section className="context-panel" aria-label="Analysis context">
    <div className="context-item"><span className="context-label"><Database size={14}/> Dataset</span><strong>{privateMode?"Workspace dataset":"Synthetic PSK / QAM"}</strong><small>{manifest.shape[0].toLocaleString()} protocol windows</small></div>
    <div className="context-item"><label htmlFor={snapshot?undefined:"sample-select"}><AudioLines size={14}/> Signal sample</label>{snapshot?<strong>{input?.label??"Saved window"}</strong>:<select id="sample-select" value={source?"upload":sample?.id??""} onChange={e=>changeSample(e.target.value)}>{!options.length&&<option value="">No matching samples</option>}{source&&<option value="upload">Uploaded window</option>}{options.map(s=><option key={s.id} value={s.id}>{s.label} · {s.snr===null?"SNR unavailable":(s.snr>0?"+":"")+s.snr+" dB"}</option>)}</select>}<small className="monotext">{input?.id??"No matching samples"}</small></div>
    <div className="context-item"><label htmlFor={inspect||snapshot?undefined:"detector-select"}><ScanLine size={14}/> {inspect?"Protocol":"Detector bundle"}</label>{inspect||snapshot?<strong>{inspect?manifest.protocol:bundleLabel(bundle)}</strong>:<select id="detector-select" value={bundle} disabled={!hasDetector} onChange={e=>changeMode(e.target.value)}>{!hasDetector&&<option value="">No compatible detector</option>}{(privateMode?Object.keys(calibration):BUNDLES.filter(b=>calibration[b])).map(b=><option key={b} value={b}>{bundleLabel(b)}</option>)}</select>}<small className="monotext">{manifest.id}</small></div>
    <div className="context-item"><span className="context-label"><SlidersHorizontal size={14}/> {inspect?"Window":"Calibration"}</span><strong>{inspect?"128 complex samples":snapshot?"Frozen operating point":policy?.mode==="estimated"?"Estimated-SNR bins":policy?.mode==="oracle"?"Nominal-SNR bins":policy?"Global threshold":"Unavailable"}</strong><small>{inspect?(sampleRate?"Sampling metadata available":"Sampling rate unavailable"):snapshot?"Saved with the detector output":policy?policy.target*100+"% nominal FPR target":"Select an evaluated detector"}</small></div>
  </section>
  {inspect&&<div className="filters"><label>Class <select value={classFilter} onChange={e=>setClassFilter(e.target.value)}><option value="">All classes</option>{[...new Set(examples.map(s=>s.label))].map(label=><option key={label}>{label}</option>)}</select></label><label>Nominal SNR <select value={snrFilter} onChange={e=>setSnrFilter(e.target.value)}><option value="">All levels</option>{[...new Set(examples.map(s=>s.snr))].filter(x=>x!==null).sort((a,b)=>a-b).map(snr=><option key={snr} value={snr}>{snr} dB</option>)}</select></label></div>}
  <div className="lab-grid">
    <div className="lab-left">
     <section className="panel signal-panel">
      <div className="panel-head"><div><h2><Activity size={19}/> Signal waveform</h2><p>{phase?"Normalized received input":"Received complex baseband input"} · {shown?.[0].length??128} samples</p></div>{!snapshot&&<div className="sample-nav"><button className="icon-button" aria-label="Previous sample" disabled={!!source||!sample||options.indexOf(sample)<=0} onClick={()=>changeSample(options[options.indexOf(sample)-1].id)}><ChevronLeft size={16}/></button><small>{source?"Upload":sample?(options.indexOf(sample)+1)+" / "+options.length:"0 / 0"}</small><button className="icon-button" aria-label="Next sample" disabled={!!source||!sample||options.indexOf(sample)>=options.length-1} onClick={()=>changeSample(options[options.indexOf(sample)+1].id)}><ChevronRight size={16}/></button></div>}</div>
      <div className="tabs" role="group" aria-label="Signal plot view">{PLOTS.map(t=><button key={t} onClick={()=>setChart(t)} aria-pressed={chart===t}>{t}</button>)}</div>
      {shown&&traces.length?<Chart traces={traces} xlabel={axis} ylabel={vertical} height={340} title={chart==="Time series"?"Signal waveform":chart} equal={chart==="I/Q scatter"} responsiveHeight/>:<p className="notice signal-empty">{shown?"Select a trace to show it on the chart.":"No sample is available for this selection."}</p>}
      {chart==="I/Q scatter"&&<p className="plot-note">Sample scatter before symbol synchronization.</p>}
      <div className="chart-foot"><div className="trace-toggle">{chart==="Time series"&&<><label><input type="checkbox" checked={layers.I} onChange={e=>setLayers({...layers,I:e.target.checked})}/> I</label><label><input type="checkbox" checked={layers.Q} onChange={e=>setLayers({...layers,Q:e.target.checked})}/> Q</label></>}{reconstruction&&chart!=="Spectrum"&&<label><input type="checkbox" checked={layers.recon} onChange={e=>setLayers({...layers,recon:e.target.checked})}/> Reconstruction</label>}{reference&&chart==="Time series"&&<label><input type="checkbox" checked={layers.ref} onChange={e=>setLayers({...layers,ref:e.target.checked})}/> Reference</label>}</div><button className="text-button" disabled={!input} onClick={()=>input&&download("waveform.csv",["sample,i,q",...input.iq[0].map((v,i)=>[i,v,input.iq[1][i]].join(","))].join("\n"),"text/csv")}><FileDown size={15}/> Raw I/Q</button></div>
     </section>
     {!inspect&&!snapshot&&<section className="panel simulation-panel">
       <div className="panel-head"><div><h2><FlaskConical size={18}/> Noise playground</h2><p>{sample?.reference&&!source?"Vary noise power against the same pre-noise reference.":"Choose a sample with an aligned reference to simulate noise."}</p></div><button className="button secondary compact" aria-pressed={sim} disabled={!sample?.reference||!!source} onClick={()=>{if(!sim){setDb(sample.snr??6);setSeed(sample.noise_seed);}setSim(!sim);}}>{sim?"Use saved sample":"Start simulation"}</button></div>
       {sim&&<><div className="range-row"><label htmlFor="noise">Target SNR <b>{db} dB</b></label><input id="noise" type="range" min="-12" max="18" step="1" onChange={e=>setDb(Number(e.target.value))} value={db}/><button className="button secondary compact" onClick={()=>setSeed(s=>(s*1664525+1013904223)>>>0)}><RotateCcw size={14}/> Reseed</button></div><p className="small-meta">Realized {dbLabel(input?.realized)} · Estimated {dbLabel(phase?.estimated_snr)} · Noise seed <span className="monotext">{seed}</span></p>{privateMode&&<p className="small-meta">Run the detector after changing the simulation.</p>}</>}
     </section>}
    </div>
    <aside className="lab-right">
    <section className="panel decision-panel"><div className="panel-head"><div><h2>{inspect?<Info size={18}/>:<ScanLine size={18}/>} {inspect?"Sample details":"Decision inspector"}</h2><p>{inspect?"Acquisition and source metadata":snapshot?"Recorded decision":"Calibrated detector operating point"}</p></div></div>
      {error&&<p role="alert" className="notice error">{error}</p>}
      {inspect?<dl className="facts"><div><dt>Modulation</dt><dd>{input?.label??"Unavailable"}</dd></div><div><dt>Nominal SNR</dt><dd>{dbLabel(input?.snr,0)}</dd></div><div><dt>Realized simulation SNR</dt><dd>{dbLabel(input?.realized)}</dd></div><div><dt>Source group</dt><dd>{input?.group??"Unavailable"}</dd></div><div><dt>Sample ID</dt><dd>{input?.id??"Unavailable"}</dd></div></dl>:<>
      <div className={"decision-state "+(phase?(rejected?"warn":"ok"):"waiting")} role="status">{phase?(rejected?<CircleAlert size={18}/>:<ShieldCheck size={18}/>):<Activity size={18}/>}<div><strong>{phase?decisionLabel(rejected):busy?"Running inference…":!hasDetector?"Detector unavailable":error?"Inference unavailable":"Awaiting inference"}</strong><small>{phase?(explored!==null?"Exploratory threshold":rejected?"Score above threshold":phase.classifier?"Classifier "+phase.classifier:"Score within threshold"):busy?"Evaluating the selected signal.":!hasDetector?"Choose a completed evaluation with a detector bundle.":error?"Retry with Run detector when the service is available.":"Select a sample and run the detector."}</small></div></div>
      <div className="score-grid"><div><small>Anomaly score</small><b>{num(phase?.score,5)}</b></div><div><small>Active threshold</small><b>{num(active,5)}</b></div></div>
      {phase&&active!==undefined&&<div className="score-scale" aria-label="Score and threshold comparison"><div><i style={{width:scorePosition(phase.score)+"%"}}/><b style={{left:scorePosition(active)+"%"}}/></div><p><span>Anomaly score</span><span>Threshold marker</span></p></div>}
      {phase&&<p className="explain"><strong>{rejected?"Above":"Within"} the {explored!==null?"exploratory":condition} threshold.</strong> {scoreDescription(bundle,phase.score_definition)}</p>}
      <dl className="facts decision-facts"><div><dt>{nominalLabel}</dt><dd>{dbLabel(input?.snr,0)}</dd></div><div><dt>Realized SNR</dt><dd>{dbLabel(input?.realized)}</dd></div><div><dt>Estimated SNR</dt><dd>{dbLabel(phase?.estimated_snr)}</dd></div><div><dt>Calibration source</dt><dd>{phase?.snr_source==="not used"?"Global":phase?.snr_source??"Awaiting inference"}</dd></div>{phase?.snr_bin!=null&&<div><dt>Calibration bin</dt><dd>{dbLabel(phase.snr_bin,0)}</dd></div>}{origin&&fallback&&<div><dt>Global fallback</dt><dd>{fallbackLabel(origin)}</dd></div>}<div><dt>Detector version</dt><dd className="monotext">{manifest.id.length>14?manifest.id.slice(0,12):manifest.id}</dd></div>{phase?.milliseconds!==undefined&&!snapshot&&<div><dt>{privateMode?"Server":"Browser"} inference</dt><dd>{num(phase.milliseconds,1)} ms</dd></div>}</dl>
      {snapshot&&snapshot.override!==null&&phase&&<p className="plot-note">Calibrated threshold {num(phase.threshold,5)} · {decisionLabel(phase.decision==="suspected_unknown")}.</p>}
      {!snapshot&&<><div className="inspector-actions"><button className="button primary" onClick={()=>void run()} disabled={!input||busy||!hasDetector||saving}><ScanLine size={17}/> {busy?"Running…":"Run detector"}</button>{onSave?<button className="button secondary" onClick={()=>void save()} disabled={!phase||busy||saving}>{saving?"Saving…":"Save "+(override===null?"analysis":"exploration")}</button>:privateMode?null:<Link className="button secondary" href="/app/">Open research workspace</Link>}</div>
      {status&&<p className="success-text" role="status"><Check size={15}/>{status}</p>}
      {privateMode&&<label className="file-control">Upload sample JSON<input type="file" accept=".json,application/json" onChange={e=>{if(e.target.files?.[0])void upload(e.target.files[0]);e.target.value="";}}/></label>}
      {phase&&<details className="threshold-details"><summary>Explore a different threshold</summary><label htmlFor="threshold">Override <b>{num(override??phase.threshold,5)}</b></label><input id="threshold" type="range" min={scoreMinimum*2} max={scoreMaximum*2} step={Math.max(.00005,(scoreMaximum-scoreMinimum)/1000)} value={override??phase.threshold} onChange={e=>setOverride(Number(e.target.value))}/><p className="small-meta">Frozen threshold {num(phase.threshold,5)} · {decisionLabel(phase.decision==="suspected_unknown")}</p><button className="text-button" disabled={override===null} onClick={()=>setOverride(null)}><RotateCcw size={14}/> Reset to calibrated result</button></details>}</>}
      </>}
    </section>
    <div className="method-note"><BookOpen size={17}/><div><strong>Reading this result</strong><p>The decision is a hypothesis about the signal’s modulation class.</p><Link href="/methodology/">Read the methodology</Link></div></div>
    </aside>
  </div>
  <dialog ref={provenance} className="palette provenance" aria-labelledby="provenance-title"><header><strong id="provenance-title">Provenance</strong><button className="button secondary compact" onClick={()=>provenance.current?.close()}>Close</button></header><dl className="facts"><div><dt>Run</dt><dd>{manifest.id}</dd></div><div><dt>Protocol</dt><dd>{manifest.protocol}</dd></div><div><dt>Model input</dt><dd>{phase?.input_version??manifest.input}</dd></div>{bundle&&<div><dt>Score version</dt><dd>{phase?.score_version??manifest.score}</dd></div>}<div><dt>Training seed</dt><dd>{manifest.config.seed}</dd></div><div><dt>Sample</dt><dd>{input?.id??"Unavailable"}</dd></div><div><dt>Source group</dt><dd>{input?.group??"Unavailable"}</dd></div><div><dt>Revision</dt><dd>{manifest.revision.slice(0,12)}</dd></div></dl><small>Dataset fingerprint</small><p className="hash">{manifest.fingerprint}</p></dialog>
 </>;
}
