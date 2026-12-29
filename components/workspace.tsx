"use client";
import {Suspense,useCallback,useEffect,useRef,useState} from "react";
import {Activity, Database, Download, FlaskConical, LockKeyhole, Play, Radio, RefreshCw} from "lucide-react";
import Link from "next/link";
import {useSearchParams} from "next/navigation";
import {api,connected,fetchApi,initializeConnection,JobEvent,launchRun,sessionClient,watchEvents} from "./api";
import {Lab} from "./detection";
import {Results} from "./evaluation";
import {Method} from "./methodology";
import {bundleLabel,download,Evaluation,Manifest,num,Policy,Result,Sample,SavedAnalysis} from "./pilot";
import {Empty,Heading,Shell} from "./shell";

type Workspace={id:string;name:string;role:string};
type Run={id:string;kind:"experiment"|"report"|"batch";state:string;failure?:string;manifest?:Manifest;config:{source?:string;run?:string;bundle?:string;sample_ids?:string[]};created:string;started?:string;finished?:string};
type Dataset={id:string;name:string;metadata:{shape:number[];dtype:string;checksum:string;sample_rate:number|null;snr_origin:string;classes:string[];snrs:number[];partitions:Record<string,number>;grouping:boolean;reference:boolean;validation:string}};
type Outcome={manifest:Manifest;evaluation:Record<string,Evaluation>;calibration:Record<string,Policy>};
type Active={run:string;bundle:string};
type Settings={role:string;active:Active|null;members:{subject:string;role:string}[];limits:Record<string,string|number>};
type Saved={id:string;run:string;score:number;override:number|null;decision:string;bundle:string};
const classes=["BPSK","QPSK","8PSK","16QAM","4PAM","16PSK","64QAM"],snrs=[-12,-6,0,6,12,18];
const terminal=["succeeded","failed","cancelled"];
const message=(e:unknown)=>e instanceof TypeError?"Unable to reach the research API.":(e as Error).message;
const expired=(e:unknown)=>(e as {status?:number})?.status===401;
const date=(v:string)=>new Date(v.endsWith("Z")||/[+-]\d\d:\d\d$/.test(v)?v:v+"Z").toLocaleString();

export default function WorkspacePage({section}:{section:string}){
 const [items,setItems]=useState<Workspace[]|null>(null),[workspace,setWorkspace]=useState<string>(""),[problem,setProblem]=useState(""),[checked,setChecked]=useState(false);
 const refresh=useCallback(async()=>{
    await initializeConnection();
    if(!connected()){setProblem("The hosted research API is unavailable. You can still explore the evaluated pilot.");setChecked(true);return;}
    try{const list=await api<Workspace[]>("/workspaces");setItems(list);setWorkspace(w=>list.some(x=>x.id===w)?w:list[0]?.id??"");setProblem("");}
    catch(e){setItems(null);setProblem(expired(e)?"Sign in to access your workspace. The hosting gate and research sign-in use separate accounts.":message(e));}
    finally{setChecked(true);}
 },[]);
 useEffect(()=>{
   let current=true;
   let unsubscribe:(()=>void)|undefined;
   void initializeConnection().then(()=>{
     if(!current)return;
     const sub=sessionClient()?.auth.onAuthStateChange(()=>{setTimeout(()=>{if(current)void refresh();},0);});
     unsubscribe=()=>sub?.data.subscription.unsubscribe();
     void refresh();
   });
   return()=>{current=false;unsubscribe?.();};
 },[refresh]);
 const current=items?.find(x=>x.id===workspace);
 return <Shell active={section} workspace={current?.name}>{current?<Research key={current.id} workspace={current} items={items??[]} pick={setWorkspace} section={section} checkIdentity={refresh}/>:<Identity checked={checked} messageValue={problem} noMembership={items?.length===0} retry={()=>void refresh()}/>}</Shell>;
}
function Identity({checked,messageValue,noMembership,retry}:{checked:boolean;messageValue:string;noMembership:boolean;retry:()=>void}){
 const [email,setEmail]=useState(""),[password,setPassword]=useState(""),[note,setNote]=useState(""),[busy,setBusy]=useState(false);
 const auth=sessionClient();
 async function signin(e:React.FormEvent){e.preventDefault();if(!auth)return;setBusy(true);const {error}=await auth.auth.signInWithPassword({email,password});setNote(error?.message??"Signed in. Loading workspace…");setBusy(false);if(!error)retry();}
 return <section className="panel identity"><div className="panel-head"><div><h2><LockKeyhole size={18}/> Research workspace</h2><p>{checked?(noMembership?"Workspace membership required":"Workspace sign-in"):"Checking connection…"}</p></div></div>
 <p className="panel-copy">{noMembership?"An owner can grant membership to your account.":messageValue||"Upload datasets, train detectors, and save analyses in a research workspace."}</p>
 {auth&&!noMembership&&<form className="form" onSubmit={signin}><label>Email<input autoComplete="email" type="email" required value={email} onChange={e=>setEmail(e.target.value)}/></label><label>Password<input autoComplete="current-password" type="password" required value={password} onChange={e=>setPassword(e.target.value)}/></label><button className="button primary" disabled={busy}>Sign in</button>{note&&<p role="status">{note}</p>}</form>}
 <div className="report-buttons">{auth&&noMembership&&<button className="button secondary" onClick={()=>void auth.auth.signOut()}>Sign out</button>}{checked&&connected()&&<button className="button secondary" onClick={retry}><RefreshCw size={15}/> Retry connection</button>}<Link className="button primary" href="/demo/">Open evaluated pilot</Link></div></section>;
}

function Research({workspace,items,pick,section,checkIdentity}:{workspace:Workspace;items:Workspace[];pick:(id:string)=>void;section:string;checkIdentity:()=>Promise<void>}){
 const root="/workspaces/"+encodeURIComponent(workspace.id);
 const writable=workspace.role!=="viewer";
 const [runs,setRuns]=useState<Run[]>([]),[datasets,setDatasets]=useState<Dataset[]>([]),[settings,setSettings]=useState<Settings|null>(null),[fault,setFault]=useState(""),[ready,setReady]=useState(false);
 const refresh=useCallback(async()=>{
   try{const [r,d,s]=await Promise.all([api<Run[]>(root+"/runs"),api<Dataset[]>(root+"/datasets"),api<Settings>(root+"/settings")]);setRuns(r);setDatasets(d);setSettings(s);setFault("");}
   catch(e){setFault(message(e));if(expired(e))void checkIdentity();}
   finally{setReady(true);}
 },[root,checkIdentity]);
 useEffect(()=>{void refresh();const id=setInterval(()=>void refresh(),5000);return()=>clearInterval(id);},[refresh]);
 const completed=runs.filter(r=>r.kind==="experiment"&&r.state==="succeeded"),training=runs.filter(r=>r.kind==="experiment");
 if(!ready)return <Empty title="Loading workspace">Reading datasets and job records.</Empty>;
 return <>{fault&&<p className="notice error" role="alert">{fault} <button className="text-button" onClick={()=>void refresh()}>Retry</button></p>}
 {section==="methodology"?<Method/>:
 section==="experiments"?<Experiments root={root} workspace={workspace} datasets={datasets} runs={training} refresh={refresh}/>:
 section==="datasets"?<Datasets root={root} datasets={datasets} completed={completed} writable={writable} refresh={refresh}/>:
 section==="reports"?<Reports root={root} runs={runs} completed={completed} writable={writable} refresh={refresh}/>:
 section==="detection"||section==="signals"?<Suspense fallback={<Empty title="Loading signal workspace">Reading saved evaluations and analyses.</Empty>}><ResearchLab root={root} completed={completed} datasets={datasets} active={settings?.active??null} inspect={section==="signals"} writable={writable} batches={runs.filter(r=>r.kind==="batch")} refresh={refresh}/></Suspense>:
 section==="models"?<Models root={root} completed={completed} active={settings?.active??null} writable={writable} refresh={refresh}/>:
 section==="settings"?<Preferences root={root} workspace={workspace} items={items} pick={pick} settings={settings} refresh={refresh}/>:
 <><Heading title="Workspace overview" desc={workspace.name+" · "+workspace.role}><Link className="button primary" href="/app/experiments/"><FlaskConical size={16}/> Experiments</Link></Heading><RunList runs={training.slice(0,8)} title="Recent experiment runs"/>{completed.length?<OutcomeView key={completed[0].id} root={root} run={completed[0].id}/>:<Empty title="Your first evaluation">Launch the grouped synthetic protocol or import a compatible dataset.</Empty>}</>}
 </>;
}
function RunList({runs,title,onPick}:{runs:Run[];title:string;onPick?:(s:string)=>void}){
 return <section className="panel big-panel"><div className="panel-head"><div><h2>{title}</h2><p>{runs.length?runs.length+" recent records":"Runs appear here after launch"}</p></div></div>{!!runs.length&&<div className="table-scroll"><table><thead><tr><th scope="col">Run ID</th><th scope="col">State</th><th scope="col">Created</th>{onPick&&<th scope="col">Details</th>}</tr></thead><tbody>{runs.map(r=><tr key={r.id}><td className="monotext">{r.id.slice(0,12)}</td><td>{r.state}</td><td>{date(r.created)}</td>{onPick&&<td><button className="text-button" onClick={()=>onPick(r.id)}>Inspect</button></td>}</tr>)}</tbody></table></div>}</section>;
}
function OutcomeView({root,run,compare=false}:{root:string;run:string;compare?:boolean}){
 const [outcome,setOutcome]=useState<Outcome|null>(null),[error,setError]=useState("");
 useEffect(()=>{const abort=new AbortController();api<Outcome>(root+"/runs/"+run+"/metrics",{signal:abort.signal}).then(setOutcome).catch(e=>{if(!abort.signal.aborted)setError(message(e));});return()=>abort.abort();},[root,run]);
 return outcome?<Results {...outcome} comparison={compare}/>:error?<p className="notice error">{error}</p>:<Empty title="Loading evaluation">Reading the committed results.</Empty>;
}
function Experiments({root,workspace,datasets,runs,refresh}:{root:string;workspace:Workspace;datasets:Dataset[];runs:Run[];refresh:()=>Promise<void>}){
 const [dataset,setDataset]=useState("generate"),[seed,setSeed]=useState(42),[epochs,setEpochs]=useState(10),[sources,setSources]=useState(160),[target,setTarget]=useState(10),[latent,setLatent]=useState(32);
 const [holdout,setHoldout]=useState("8PSK"),[known,setKnown]=useState(["BPSK","QPSK","16QAM"]),[levels,setLevels]=useState(snrs),[review,setReview]=useState(false),[busy,setBusy]=useState(false),[fault,setFault]=useState(""),[selected,setSelected]=useState(""),[other,setOther]=useState("");
 const key=useRef<{identity:string;request:string}|null>(null);
 const run=runs.find(r=>r.id===selected)??runs[0];
 const [classifier,setClassifier]=useState<"cnn"|"residual_cnn"|"mlp">("cnn");
 const [reconstruction,setReconstruction]=useState<"historical"|"bottleneck"|"residual_bottleneck">("historical");
 const [bottleneck,setBottleneck]=useState<16|32|64|128>(32);
 const [extraScores,setExtraScores]=useState(false);
 const [temperature,setTemperature]=useState(1);
 const [shrinkage,setShrinkage]=useState(0.1);
 const [frequencyWeight,setFrequencyWeight]=useState(0);
 const open_set_scores:("energy"|"mahalanobis"|"prototype")[]=extraScores?["energy","mahalanobis","prototype"]:[];
 const cfg={classifier,reconstruction,bottleneck,open_set_scores,mlp_dropout:0.1,
            energy_temperature:temperature,covariance_shrinkage:shrinkage,denoising_frequency_weight:frequencyWeight,dataset_id:dataset,seed,epochs,sources,fpr:target/100,known:known.filter(x=>x!==holdout),unknown:[holdout],snrs:levels,latent};
 const writable=workspace.role!=="viewer";
 function update(){setReview(false);}
 async function launch(){
   setBusy(true);setFault("");
   const request=JSON.stringify(cfg);
   if(key.current?.request!==request)key.current={request,identity:crypto.randomUUID()};
   try{const {id}=await launchRun(workspace.id,cfg,key.current.identity);key.current=null;setSelected(id);setReview(false);await refresh();}
   catch(e){setFault(message(e));}finally{setBusy(false);}
 }
 return <><Heading title="Experiments" desc="Configure grouped splits, launch CPU training, and compare frozen detector conditions."/>
 <section className="panel big-panel"><div className="panel-head"><div><h2><FlaskConical size={18}/> Configure a run</h2><p>AE, DAE, and CNN confidence · global, nominal-SNR, and estimated-SNR calibration</p></div></div>
 {writable?<form className="form" onChange={update} onSubmit={e=>{e.preventDefault();if(levels.length<3){setFault("Choose at least three SNR levels.");return;}if(!cfg.known.length){setFault("Select at least one known modulation class.");return;}setFault("");setReview(true);}}>
 <label>Dataset version<select value={dataset} onChange={e=>setDataset(e.target.value)}><option value="generate">Generate controlled PSK / QAM</option>{datasets.filter(d=>d.metadata.reference&&d.metadata.grouping&&Object.values(d.metadata.partitions).every(Boolean)).map(d=><option key={d.id} value={d.id}>{d.name}</option>)}</select></label>
 <div className="fields"><label>Held-out class<select value={holdout} onChange={e=>{setHoldout(e.target.value);setKnown(items=>items.filter(x=>x!==e.target.value));}}>{classes.map(x=><option key={x}>{x}</option>)}</select></label><label>Seed<input type="number" min="0" max="2147483647" required value={seed} onChange={e=>setSeed(+e.target.value)}/></label><label>Nominal FPR target (%)<input type="number" min="2" max="25" required value={target} onChange={e=>setTarget(+e.target.value)}/></label><label>Epochs per model<input type="number" min="2" max="40" required value={epochs} onChange={e=>setEpochs(+e.target.value)}/></label><label>Sources per generated class<input type="number" min="80" max="600" required value={sources} disabled={dataset!=="generate"} onChange={e=>setSources(+e.target.value)}/></label><label>Classifier<select value={classifier} onChange={e=>setClassifier(e.target.value as typeof classifier)}><option value="cnn">Original 1D CNN</option><option value="residual_cnn">Residual 1D CNN</option><option value="mlp">Multilayer perceptron</option></select></label>
 <label>Reconstruction architecture<select value={reconstruction} onChange={e=>setReconstruction(e.target.value as typeof reconstruction)}><option value="historical">Historical convolutional</option><option value="bottleneck">Undercomplete autoencoder</option><option value="residual_bottleneck">Residual undercomplete autoencoder</option></select></label>
 {reconstruction==="historical"?<label>Latent width<input type="number" min="8" max="64" required value={latent} onChange={e=>setLatent(+e.target.value)}/></label>:<label>Latent dimensions<select value={bottleneck} onChange={e=>setBottleneck(Number(e.target.value) as typeof bottleneck)}>{[16,32,64,128].map(d=><option key={d} value={d}>{d}</option>)}</select></label>}
 <label><input type="checkbox" checked={extraScores} onChange={e=>setExtraScores(e.target.checked)}/> Evaluate energy and embedding scores</label>
 {extraScores&&<><label>Energy temperature<input type="number" min="0.05" max="20" step="0.05" required value={temperature} onChange={e=>setTemperature(+e.target.value)}/></label>
 <label>Covariance shrinkage<input type="number" min="0.01" max="1" step="0.01" required value={shrinkage} onChange={e=>setShrinkage(+e.target.value)}/></label></>}
 {reconstruction!=="historical"&&<label>Denoising spectral loss weight<input type="number" min="0" max="1" step="0.05" required value={frequencyWeight} onChange={e=>setFrequencyWeight(+e.target.value)}/></label>}</div>
 <fieldset><legend>Known modulation classes</legend><div className="class-fields">{classes.map(label=><label key={label}><input type="checkbox" checked={known.includes(label)} disabled={label===holdout} onChange={e=>setKnown(items=>e.target.checked?classes.filter(x=>x===label||items.includes(x)):items.filter(x=>x!==label))}/>{label}</label>)}</div></fieldset>
 <fieldset><legend>Nominal SNR levels</legend><div className="class-fields">{snrs.map(db=><label key={db}><input type="checkbox" checked={levels.includes(db)} onChange={e=>setLevels(e.target.checked?[...levels,db].sort((a,b)=>a-b):levels.filter(x=>x!==db))}/>{db} dB</label>)}</div></fieldset>
 <p className="small-meta">CPU queue · source-group partitions for training, model validation, calibration, and final testing</p><button className="button secondary">Review configuration</button></form>:<p className="panel-copy">Editor permission is required to launch a run.</p>}
 {review&&<div className="form"><div className="notice"><strong>Configuration ready</strong><br/>Known {cfg.known.join(", ")} · held out {holdout} · {levels.join(", ")} dB · seed {seed} · {epochs} epochs · {target}% nominal FPR</div><button className="button primary" onClick={()=>void launch()} disabled={busy}><Play size={16}/> {busy?"Launching…":"Launch experiment"}</button></div>}
 {fault&&<p className="notice error" role="alert">{fault}</p>}</section>
 <RunList runs={runs} title="Experiment history" onPick={setSelected}/>
 {run&&<Job key={run.id} root={root} run={run} writable={writable} refresh={refresh}/>}
 {run?.state==="succeeded"&&<><section className="panel big-panel"><div className="panel-head"><div><h2>Compare evaluated runs</h2><p>Read every run with its recorded protocol and calibration target.</p></div><select aria-label="Second evaluation" value={other===run.id?"":other} onChange={e=>setOther(e.target.value)}><option value="">Single run</option>{runs.filter(x=>x.id!==run.id&&x.state==="succeeded").map(x=><option key={x.id} value={x.id}>{x.id.slice(0,12)}</option>)}</select></div>{other&&other!==run.id&&(()=>{const second=runs.find(x=>x.id===other)?.manifest,first=run.manifest;const notes=first&&second?[first.fingerprint!==second.fingerprint?"dataset fingerprint":null,first.input!==second.input?"preprocessing":null,first.score!==second.score?"score definition":null,first.config.unknown.join()!==second.config.unknown.join()?"holdout":null,first.config.fpr!==second.config.fpr?"FPR target":null].filter(Boolean):[];return <p className="panel-copy">{notes.length?"Protocol differences: "+notes.join(", "):"Matching evaluated protocol metadata."}</p>;})()}</section><OutcomeView root={root} compare key={run.id} run={run.id}/>{other&&other!==run.id&&<OutcomeView root={root} compare key={other} run={other}/>}</>}
 </>;
}

function Job({root,run,writable,refresh}:{root:string;run:Run;writable:boolean;refresh:()=>Promise<void>}){
 const [events,setEvents]=useState<JobEvent[]>([]),[connectedStream,setConnected]=useState(true),[error,setError]=useState(""),[clock,setClock]=useState(0),[acting,setActing]=useState(false);
 const cursor=useRef(0),retryKey=useRef<string|null>(null);
 useEffect(()=>{const id=setInterval(()=>setClock(Date.now()),1000);return()=>clearInterval(id);},[]);
 useEffect(()=>{
   const controller=new AbortController(),isDone=terminal.includes(run.state);
   function accept(item:JobEvent){if(item.id<=cursor.current)return;cursor.current=item.id;setEvents(values=>[...values,item].slice(-120));}
   async function listen(){
    let streamFailed=false;
    while(!controller.signal.aborted){
      try{
       if(isDone||streamFailed){const items=await api<JobEvent[]>(root+"/runs/"+run.id+"/events?after="+cursor.current,{signal:controller.signal});items.forEach(accept);if(isDone&&items.length<100)return;if(!isDone){streamFailed=false;void refresh();}}
       else {await watchEvents(root,run.id,cursor.current,controller.signal,accept);if(!controller.signal.aborted){setConnected(true);void refresh();}}
      }catch{if(controller.signal.aborted)return;streamFailed=true;setConnected(false);}
      await new Promise(resolve=>setTimeout(resolve,1500));
    }
   }
   void listen();return()=>controller.abort();
 },[root,run.id,run.state,refresh]);
 const chronological=events.filter(x=>x.stage!=="heartbeat"),latest=chronological.at(-1);
 const start=run.started?new Date(run.started.endsWith("Z")||/[+-]\d\d:\d\d$/.test(run.started)?run.started:run.started+"Z").getTime():0;
 const end=run.finished?new Date(run.finished.endsWith("Z")||/[+-]\d\d:\d\d$/.test(run.finished)?run.finished:run.finished+"Z").getTime():clock;
 async function cancel(){setActing(true);setError("");try{await api(root+"/runs/"+run.id+"/cancel",{method:"POST"});await refresh();}catch(e){setError(message(e));}finally{setActing(false);}}
 async function retry(){
   setActing(true);setError("");
   retryKey.current??=crypto.randomUUID();
   try{await api(root+"/runs/"+run.id+"/retry",{method:"POST",headers:{"Idempotency-Key":retryKey.current}});await refresh();}
   catch(e){setError(message(e));}finally{setActing(false);}
 }
 return <section className="panel big-panel"><div className="panel-head"><div><h2><Activity size={18}/> {run.kind==="report"?"Report progress":run.kind==="batch"?"Batch progress":"Run timeline"} · {run.state}</h2><p>{run.id.slice(0,12)} {start&&end?"· "+Math.round(Math.max(0,end-start)/1000)+" seconds elapsed":""}</p></div>{writable&&["queued","running"].includes(run.state)&&<button className="button secondary compact" disabled={acting} onClick={()=>void cancel()}>Cancel job</button>}{writable&&["failed","cancelled"].includes(run.state)&&<button className="button secondary compact" disabled={acting} onClick={()=>void retry()}>Retry job</button>}</div>
 {latest?.epochs? <div className="job-progress"><label>{latest.stage} · epoch {latest.epoch} / {latest.epochs}</label><progress aria-label="Stage progress" value={latest.epoch} max={latest.epochs}/></div>:null}
 {!connectedStream&&!terminal.includes(run.state)&&<p className="notice">Progress stream disconnected. Reconnecting and polling saved events.</p>}{(run.failure||error)&&<p className="notice error" role="alert">{run.failure||error}</p>}
 <div className="job-timeline">{chronological.slice().reverse().map(x=><div className="data-line" key={x.id}><span>{x.reason?x.stage+" · "+x.reason:x.stage}{x.epoch&&x.epochs?" · "+x.epoch+"/"+x.epochs:""}</span><small>{x.validation!=null?"Validation "+x.validation.toFixed(5)+" · ":""}{date(x.at)}</small></div>)}</div></section>;
}

function Datasets({root,datasets,completed,writable,refresh}:{root:string;datasets:Dataset[];completed:Run[];writable:boolean;refresh:()=>Promise<void>}){
 const [file,setFile]=useState<File|null>(null),[metadata,setMetadata]=useState("{}"),[title,setTitle]=useState(""),[busy,setBusy]=useState(false),[error,setError]=useState("");
 async function importFile(e:React.FormEvent){
   e.preventDefault();if(!file)return;setBusy(true);setError("");
   try{if(file.size>32*1024*1024)throw Error("The file exceeds 32 MiB.");JSON.parse(metadata);
     const {id}=await api<{id:string}>(root+"/datasets",{method:"POST",body:JSON.stringify({name:title||file.name})});const body=new FormData();body.append("file",file);body.append("manifest",metadata);await api(root+"/datasets/"+id+"/finalize",{method:"POST",body});await refresh();setFile(null);setTitle("");setMetadata("{}");(document.querySelector("#dataset-file") as HTMLInputElement).value="";
   }catch(e){setError(message(e));}finally{setBusy(false);}
 }
 return <><Heading title="Datasets" desc="Validate immutable numeric dataset versions and inspect their acquisition metadata."/>
 {writable&&<section className="panel big-panel"><div className="panel-head"><div><h2><Database size={18}/> Import dataset</h2><p>NPY or NPZ · [N, 2, 128] · 32 MiB limit</p></div></div><form className="form" onSubmit={importFile}><label>Dataset name<input maxLength={120} value={title} onChange={e=>setTitle(e.target.value)}/></label><label>Numeric I/Q file<input id="dataset-file" type="file" accept=".npz,.npy" required onChange={e=>setFile(e.target.files?.[0]??null)}/></label><label>Optional JSON manifest<textarea rows={3} value={metadata} onChange={e=>setMetadata(e.target.value)} required/></label><button className="button primary" disabled={busy}>{busy?"Validating…":"Validate and import"}</button>{error&&<p className="notice error" role="alert">{error}</p>}</form></section>}
 {datasets.map(({id,name,metadata:m})=><section key={id} className="panel big-panel"><div className="panel-head"><div><h2>{name}</h2><p>{id} · {m.validation}</p></div><Link className="button secondary compact" href={"/app/signals/?dataset="+id}>Inspect</Link></div><dl className="facts"><div><dt>Shape and type</dt><dd>{m.shape.join(" × ")} · {m.dtype}</dd></div><div><dt>Classes</dt><dd>{m.classes.join(", ")}</dd></div><div><dt>SNR coverage</dt><dd>{m.snrs.length?m.snrs.join(", ")+" dB · "+m.snr_origin:"Unavailable"}</dd></div><div><dt>Grouping</dt><dd>{m.grouping?"Source grouping and overlap checked":"Source grouping unavailable"}</dd></div><div><dt>Aligned references</dt><dd>{m.reference?"Available":"Unavailable"}</dd></div><div><dt>Sampling rate</dt><dd>{m.sample_rate?m.sample_rate+" samples/s":"Unavailable"}</dd></div><div><dt>Partitions</dt><dd>{Object.entries(m.partitions).map(([k,v])=>k+" "+v).join(" · ")}</dd></div><div><dt>SHA-256</dt><dd>{m.checksum}</dd></div></dl></section>)}
 {!!completed.length&&<section className="panel big-panel"><div className="panel-head"><div><h2>Frozen evaluation datasets</h2><p>Every evaluation retains its exact input windows and split manifest.</p></div></div>{completed.map(r=><div className="data-line" key={r.id}><span>{r.id.slice(0,12)} · {r.manifest?.shape[0]} windows</span><Link className="text-button" href={"/app/signals/?run="+r.id}>Inspect samples</Link></div>)}</section>}
 {!datasets.length&&!completed.length&&<Empty title="No dataset versions yet">Import a numeric file or generate a dataset with an experiment.</Empty>}</>;
}
function Models({root,completed,active,writable,refresh}:{root:string;completed:Run[];active:Active|null;writable:boolean;refresh:()=>Promise<void>}){
 const [model,setModel]=useState<{run:string;bundle:string;manifest:Manifest;calibration:Policy}[]>([]),[error,setError]=useState("");
 const load=useCallback(()=>api<typeof model>(root+"/models").then(setModel).catch(e=>setError(message(e))),[root]);
 useEffect(()=>{void load();},[load,completed.length]);
 async function activate(run:string,bundle:string){try{await api(root+"/models/active",{method:"POST",body:JSON.stringify({run,bundle})});await refresh();}catch(e){setError(message(e));}}
 return <><Heading title="Detector Models" desc="Select immutable, evaluated detector bundles with verified input contracts."/>{error&&<p className="notice error">{error}</p>}{model.length?<div className="method-grid">{model.map(v=><article key={v.run+v.bundle} className="panel method-card"><Radio size={19}/><h2>{bundleLabel(v.bundle)}</h2><p>{v.run.slice(0,12)} · {v.manifest.input} · [2, 128]</p><p>{v.manifest.config.known.join(", ")} · {v.calibration.count} known calibration windows</p><Link className="button secondary compact" href={"/app/detection/?run="+v.run+"&bundle="+v.bundle}>Load</Link>{" "}{writable&&<button className="button secondary compact" disabled={active?.run===v.run&&active.bundle===v.bundle} onClick={()=>void activate(v.run,v.bundle)}>{active?.run===v.run&&active.bundle===v.bundle?"Active":"Set active"}</button>}</article>)}</div>:<Empty title="No evaluated detectors">A completed experiment publishes detector bundles to this workspace.</Empty>}</>;
}
function Reports({root,runs,completed,writable,refresh}:{root:string;runs:Run[];completed:Run[];writable:boolean;refresh:()=>Promise<void>}){
 const [pick,setPick]=useState(""),[error,setError]=useState(""),[busy,setBusy]=useState(false);
 const current=completed.find(r=>r.id===pick)?.id??completed[0]?.id??"";
 const reports=runs.filter(r=>r.kind==="report");
 async function create(){setBusy(true);setError("");try{await api(root+"/reports",{method:"POST",body:JSON.stringify({run:current}),headers:{"Idempotency-Key":"report:"+current+":"+reports.filter(x=>x.config.source===current&&["failed","cancelled"].includes(x.state)).length}});await refresh();}catch(e){setError(message(e));}finally{setBusy(false);}}
 async function save(id:string,type:string){try{const response=await fetchApi(root+"/reports/"+id+"/"+type);const url=URL.createObjectURL(await response.blob()),a=document.createElement("a");a.href=url;a.download="spectralab-"+id.slice(0,8)+"."+type;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}catch(e){setError(message(e));}}
 return <><Heading title="Reports" desc="Export CSV, JSON, and PDF from a frozen evaluation."/>
 {current&&writable?<section className="panel big-panel"><div className="panel-head"><div><h2>Render evaluation report</h2><p>Figures use the same recorded values as the workspace charts.</p></div><select aria-label="Report evaluation" value={current} onChange={e=>setPick(e.target.value)}>{completed.map(r=><option key={r.id} value={r.id}>{r.id.slice(0,12)}</option>)}</select></div><div className="report-buttons"><button className="button primary" disabled={busy||reports.some(x=>x.config.source===current&&!["failed","cancelled"].includes(x.state))} onClick={()=>void create()}>{busy?"Queuing…":"Generate report"}</button></div></section>:null}
 {error&&<p className="notice error">{error}</p>}
 {reports.length?reports.map(r=>r.state==="succeeded"?<section key={r.id} className="panel big-panel"><div className="panel-head"><div><h2>Evaluation {r.config.source?.slice(0,12)}</h2><p>Report {r.id.slice(0,12)} · {date(r.created)}</p></div></div><div className="report-buttons">{["csv","json","pdf"].map(t=><button key={t} className="button secondary" onClick={()=>void save(r.id,t)}><Download size={16}/> {t.toUpperCase()}</button>)}</div></section>:<Job key={r.id} root={root} run={r} refresh={refresh} writable={writable}/>):<Empty title="No reports yet">Choose a completed evaluation to render a report.</Empty>}</>;
}
function Preferences({root,workspace,items,pick,settings,refresh}:{root:string;workspace:Workspace;items:Workspace[];pick:(id:string)=>void;settings:Settings|null;refresh:()=>Promise<void>}){
 const [subject,setSubject]=useState(""),[role,setRole]=useState("viewer"),[notice,setNotice]=useState("");
 async function add(e:React.FormEvent){e.preventDefault();try{await api(root+"/settings/members",{method:"POST",body:JSON.stringify({subject,role})});setNotice("Membership saved.");setSubject("");await refresh();}catch(e){setNotice(message(e));}}
 return <><Heading title="Settings" desc="Manage workspace membership and check execution limits."/><section className="panel big-panel"><div className="panel-head"><div><h2>Workspace access</h2><p>Role · {workspace.role}</p></div></div><div className="form"><label>Workspace<select value={workspace.id} onChange={e=>pick(e.target.value)}>{items.map(x=><option key={x.id} value={x.id}>{x.name}</option>)}</select></label>{sessionClient()&&<button className="button secondary" onClick={()=>void sessionClient()?.auth.signOut()}>Sign out</button>}</div>{settings?.members.map(x=><div className="data-line" key={x.subject}><span>{x.subject}</span><small>{x.role}</small></div>)}{workspace.role==="owner"&&<form className="form" onSubmit={add}><label>Supabase account subject<input required maxLength={120} value={subject} onChange={e=>setSubject(e.target.value)}/></label><label>Role<select value={role} onChange={e=>setRole(e.target.value)}><option value="viewer">Viewer</option><option value="editor">Editor</option></select></label><button className="button primary">Save membership</button>{notice&&<p role="status">{notice}</p>}</form>}</section><ServiceReadiness/><section className="panel big-panel"><div className="panel-head"><div><h2>Compute limits</h2><p>CPU jobs and bounded numeric imports</p></div></div><dl className="facts">{Object.entries(settings?.limits??{}).map(([k,v])=><div key={k}><dt>{k.replaceAll("_"," ")}</dt><dd>{v}</dd></div>)}</dl></section></>;
}
function ServiceReadiness(){
 const [state,setState]=useState<"checking"|"ready"|"unavailable">("checking"),[error,setError]=useState(""),[retry,setRetry]=useState(0);
 useEffect(()=>{
   const controller=new AbortController();setState("checking");setError("");
   api("/ready",{signal:controller.signal}).then(()=>{if(!controller.signal.aborted)setState("ready");}).catch(e=>{if(!controller.signal.aborted){setState("unavailable");setError(message(e));}});
   return()=>controller.abort();
 },[retry]);
 return <section className="panel big-panel"><div className="panel-head"><div><h2>Service readiness</h2><p role="status">{state==="checking"?"Checking the research API…":state==="ready"?"Research API is ready.":"Research API is unavailable."}</p></div><button className="button secondary compact" disabled={state==="checking"} onClick={()=>setRetry(v=>v+1)}><RefreshCw size={15}/> Check again</button></div>{error&&<p className="notice error" role="alert">{error}</p>}</section>;
}
function ResearchLab({root,completed,datasets,active,inspect,writable,batches,refresh}:{root:string;completed:Run[];datasets:Dataset[];active:Active|null;inspect:boolean;writable:boolean;batches:Run[];refresh:()=>Promise<void>}){
 const search=useSearchParams();
 const [pick,setPick]=useState(search.get("run")??""),[dataPick,setDataPick]=useState(search.get("dataset")??"");
 const [outcome,setOutcome]=useState<Outcome|null>(null),[samples,setSamples]=useState<Sample[]>([]),[error,setError]=useState(""),[loading,setLoading]=useState(true),[retries,setRetries]=useState(0),[offset,setOffset]=useState(0);
 const [saved,setSaved]=useState<Saved[]>([]),[savedError,setSavedError]=useState("");
 const selected=completed.find(r=>r.id===pick)?.id??completed.find(r=>r.id===active?.run)?.id??completed[0]?.id??"";
 const dataset=inspect?datasets.find(x=>x.id===dataPick):null;
 const datasetId=dataset?.id;
 const analysisId=inspect?null:search.get("analysis");
 const readSaved=useCallback(async()=>{
   try{const data=await api<Saved[]>(root+"/analyses");setSaved(data);setSavedError("");}
   catch(e){setSavedError(message(e));}
 },[root]);
 useEffect(()=>{if(!inspect&&!analysisId)void readSaved();},[inspect,analysisId,readSaved]);
 useEffect(()=>{
   if(analysisId)return;
   const controller=new AbortController();const init={signal:controller.signal};
   setError("");setOutcome(null);setSamples([]);setLoading(Boolean(selected||datasetId));
   async function load(){
     try{
       if(datasetId){
         const windows=await api<Sample[]>(root+"/datasets/"+datasetId+"/samples?offset="+offset,init);
         if(!controller.signal.aborted)setSamples(windows);
       }else if(selected){
         const [result,windows]=await Promise.all([api<Outcome>(root+"/runs/"+selected+"/metrics",init),api<Sample[]>(root+"/runs/"+selected+"/samples?offset="+offset,init)]);
         if(!controller.signal.aborted){setOutcome(result);setSamples(windows);}
       }
     }catch(e){if(!controller.signal.aborted)setError(message(e));}
     finally{if(!controller.signal.aborted)setLoading(false);}
   }
   void load();return()=>controller.abort();
 },[root,selected,datasetId,offset,retries,analysisId]);
 const body=useCallback((sample:Sample,simulation:boolean)=>({run:selected,...(simulation||sample.id==="uploaded-window"?{iq:sample.iq,snr:sample.snr,...(simulation?{noise_seed:sample.noise_seed}:{})}:{sample_id:sample.id})}),[selected]);
 const analyze=useCallback((sample:Sample,bundle:string,simulation:boolean,signal:AbortSignal)=>api<Result>(root+"/models/"+bundle+"/infer",{method:"POST",body:JSON.stringify(body(sample,simulation)),signal}),[root,body]);
 async function save(sample:Sample,bundle:string,override:number|null,simulation:boolean){
   const {id}=await api<{id:string}>(root+"/analyses",{method:"POST",body:JSON.stringify({...body(sample,simulation),...(simulation?{source_sample_id:sample.id}:{}),bundle,override})});
   void readSaved();return (override===null?"Saved analysis ":"Saved exploration ")+id.slice(0,10);
 }
 const meta=dataset?.metadata;
 const fallback:Manifest|null=dataset&&meta?{id:dataset.id,protocol:"Numeric import",fingerprint:meta.checksum,shape:meta.shape,sample_rate:meta.sample_rate,publication:"dataset",revision:"import",counts:meta.partitions,input:"Raw I/Q",score:"Unavailable",config:{seed:0,sources:0,epochs:0,fpr:0,known:meta.classes,unknown:[],snrs:meta.snrs},versions:{}}:null;
 const manifest=outcome?.manifest??fallback;
 if(analysisId)return <AnalysisArchive key={analysisId} root={root} id={analysisId}/>;
 return <>
 {(completed.length||inspect&&datasets.length)?<div className="filters"><label>{inspect?"Evaluation dataset":"Evaluation"}<select value={dataset?"":selected} onChange={e=>{setPick(e.target.value);setDataPick("");setOffset(0);}}><option value="" disabled>Choose evaluation</option>{completed.map(r=><option key={r.id} value={r.id}>{r.id.slice(0,12)}</option>)}</select></label>{inspect&&!!datasets.length&&<label>Imported dataset<select value={dataset?.id??""} onChange={e=>{setDataPick(e.target.value);setOffset(0);}}><option value="">Choose dataset</option>{datasets.map(d=><option key={d.id} value={d.id}>{d.name}</option>)}</select></label>}<button className="button secondary compact" disabled={!offset||loading} onClick={()=>setOffset(x=>Math.max(0,x-60))}>Previous page</button><button className="button secondary compact" disabled={samples.length<60||loading} onClick={()=>setOffset(x=>x+60)}>Next sample page</button></div>:null}
 {manifest&&samples.length?<Lab key={"lab-"+manifest.id+"-"+offset} examples={samples} manifest={manifest} calibration={outcome?.calibration??{}} inspect={inspect} privateMode analyze={analyze} onSave={writable&&!inspect?save:undefined} initialBundle={active?.run===selected?active.bundle:undefined}/>:<><Heading title={inspect?"Signal Explorer":"Detection Lab"} desc="Inspect samples and their evaluated detector provenance."/>{error?<Empty title="Signal data unavailable"><p role="alert">{error}</p><button className="button secondary compact" onClick={()=>setRetries(v=>v+1)}><RefreshCw size={15}/> Retry</button></Empty>:loading?<Empty title="Loading signal windows">Reading the selected evaluation.</Empty>:selected||dataset?<Empty title="No samples on this page">Select another sample page.</Empty>:<Empty title="No completed evaluation"><Link className="button primary" href="/app/experiments/">Open experiments</Link></Empty>}</>}
 {!inspect&&<section className="panel big-panel"><div className="panel-head"><div><h2>Saved analyses</h2><p>Calibrated decisions and independent explorations</p></div></div>{savedError?<div className="panel-copy"><p role="alert">{savedError}</p><button className="text-button" onClick={()=>void readSaved()}>Retry saved analyses</button></div>:saved.length?<div className="table-scroll" role="region" aria-label="Saved analyses" tabIndex={0}><table><thead><tr><th scope="col">Analysis</th><th scope="col">Detector</th><th scope="col">Score</th><th scope="col">Result</th><th scope="col">Threshold</th></tr></thead><tbody>{saved.map(r=><tr key={r.id}><td><Link className="text-button" href={"/app/detection/?analysis="+encodeURIComponent(r.id)}>Open {r.id.slice(0,10)}</Link></td><td>{bundleLabel(r.bundle)}</td><td>{num(r.score,5)}</td><td>{r.decision==="suspected_unknown"?"Suspected unknown":"Consistent with known"}</td><td>{r.override===null?"Calibrated":num(r.override,5)+" exploratory"}</td></tr>)}</tbody></table></div>:<p className="panel-copy">Run a detector and save the result to add a record here.</p>}</section>}
 {!inspect&&outcome&&samples.length>0&&<BatchPanel key={"batch-"+selected+"-"+offset} root={root} run={selected} samples={samples} bundles={Object.keys(outcome.calibration)} batches={batches} refresh={refresh} writable={writable}/>}
 </>;
}

function AnalysisArchive({root,id}:{root:string;id:string}){
 const [snapshot,setSnapshot]=useState<SavedAnalysis|null>(null),[error,setError]=useState(""),[attempt,setAttempt]=useState(0);
 useEffect(()=>{
   const controller=new AbortController();setError("");
   api<SavedAnalysis>(root+"/analyses/"+encodeURIComponent(id),{signal:controller.signal})
     .then(value=>{if(!controller.signal.aborted)setSnapshot(value);})
     .catch(e=>{if(!controller.signal.aborted)setError(message(e));});
   return()=>controller.abort();
 },[root,id,attempt]);
 if(snapshot)return <Lab snapshot={snapshot} examples={[snapshot.sample]} manifest={snapshot.manifest} calibration={{}} privateMode/>;
 return <><Heading title="Saved analysis" desc="Review a previously recorded decision."><Link className="button secondary" href="/app/detection/">Back to Detection Lab</Link></Heading><Empty title={error?"Saved analysis unavailable":"Opening saved analysis"}>{error?<><p role="alert">{error}</p><button className="button secondary compact" onClick={()=>setAttempt(x=>x+1)}>Retry</button></>:"Reading the frozen signal and detector output."}</Empty></>;
}

function BatchPanel({root,run,samples,bundles,batches,refresh,writable}:{root:string;run:string;samples:Sample[];bundles:string[];batches:Run[];refresh:()=>Promise<void>;writable:boolean}){
 const [selected,setSelected]=useState<string[]>([]),[bundle,setBundle]=useState(bundles.includes("dae-estimated")?"dae-estimated":bundles[0]??""),[busy,setBusy]=useState(false),[error,setError]=useState("");
 const prior=useRef<{body:string;key:string}|null>(null);
 const recent=batches.filter(job=>job.config.source===run).slice(0,3);
 async function queue(){
   setBusy(true);setError("");
   const body=JSON.stringify({run,sample_ids:selected});
   if(prior.current?.body!==body)prior.current={body,key:crypto.randomUUID()};
   try{await api(root+"/models/"+bundle+"/batches",{method:"POST",body,headers:{"Idempotency-Key":prior.current.key}});setSelected([]);prior.current=null;await refresh();}
   catch(e){setError(message(e));}finally{setBusy(false);}
 }
 async function save(id:string,extension:string){
   try{const response=await fetchApi(root+"/batches/"+id+"/"+extension);download("batch-"+id.slice(0,12)+"."+extension,await response.text(),extension==="csv"?"text/csv":"application/json");}
   catch(e){setError(message(e));}
 }
 if(!writable&&!recent.length)return null;
 return <section className="panel big-panel"><div className="panel-head"><div><h2>Batch inference</h2><p>Queue an evaluated detector on up to 24 windows from this run.</p></div></div>
 {writable&&<details className="batch-form"><summary>Choose signal windows</summary><div className="form"><label>Batch detector<select value={bundle} onChange={e=>{prior.current=null;setBundle(e.target.value);}}>{bundles.map(b=><option key={b} value={b}>{bundleLabel(b)}</option>)}</select></label><fieldset><legend>{selected.length} of 24 selected</legend><div className="batch-windows">{samples.map(sample=><label key={sample.id}><input type="checkbox" checked={selected.includes(sample.id)} disabled={selected.length===24&&!selected.includes(sample.id)} onChange={e=>setSelected(items=>e.target.checked?[...items,sample.id]:items.filter(id=>id!==sample.id))}/> {sample.label} · {sample.snr??"SNR unavailable"} · {sample.id}</label>)}</div></fieldset><button className="button primary" disabled={!selected.length||!bundle||busy} onClick={()=>void queue()}>{busy?"Queuing…":"Queue batch"}</button></div></details>}
 {error&&<p className="notice error" role="alert">{error}</p>}
 {recent.map(job=>job.state==="succeeded"?<div className="report-buttons" key={job.id}><span>Batch {job.id.slice(0,12)} · {job.config.sample_ids?.length} windows</span>{["csv","json"].map(ext=><button className="button secondary compact" key={ext} onClick={()=>void save(job.id,ext)}><Download size={15}/> {ext.toUpperCase()}</button>)}</div>:<Job key={job.id} root={root} run={job} writable={writable} refresh={refresh}/>)}
 </section>;
}
