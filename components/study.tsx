"use client";
import {useEffect,useState} from "react";
import {FileDown,FlaskConical,History} from "lucide-react";
import Link from "next/link";
import {Evaluation,num,pct,Policy,bundleLabel} from "./pilot";
import {Results} from "./evaluation";
import {Empty,Heading} from "./shell";

type Delta={estimate:number;ci95:number[];groups:number};
type Run={holdout:string;seed:number;run:string;fingerprint:string;counts:Record<string,number>;heldout_test_file_sha:string;metrics:Record<string,Evaluation>;calibration:Record<string,Policy>;paired_deltas:Record<string,{recall:Delta;fpr:Delta}>};
type Study={protocol_id:string;protocol_sha:string;freeze_sha:string;revision:string;nominal_fpr:number;dataset_seed:number;training_seeds:number[];known:string[];holdouts:string[];snrs:number[];scope:string;conditions:string[];comparison_reference:string;paired_bootstrap_draws:number;runs:Run[]};

const names:Record<string,string>={ae:"Autoencoder",dae:"Denoising autoencoder",cnn:"Known-class CNN confidence"};
const rates=(values:(number|null)[])=>values.filter((v):v is number=>v!==null);
const average=(values:number[])=>values.length?values.reduce((sum,value)=>sum+value,0)/values.length:null;
const points=(value:number)=>`${value>=0?"+":"−"}${(Math.abs(value)*100).toFixed(1)} pp`;

export function ConfirmationStudy(){
 const [artifact,setArtifact]=useState<Study|null>(null),[error,setError]=useState(""),[retry,setRetry]=useState(0);
 const [holdout,setHoldout]=useState(""),[seed,setSeed]=useState<number|null>(null);
 useEffect(()=>{
   const controller=new AbortController();
   setError("");
   fetch("/study/summary.json",{signal:controller.signal}).then(async response=>{
     if(!response.ok)throw Error("The frozen confirmation artifact is unavailable.");
     const data:Study=await response.json();
     if(!data.runs?.length)throw Error("The confirmation artifact has no evaluated runs.");
     if(!controller.signal.aborted)setArtifact(data);
   }).catch(e=>{if(!controller.signal.aborted)setError(e.message);});
   return()=>controller.abort();
 },[retry]);
 if(!artifact)return <><Heading title="Confirmation study" desc="Independent synthetic evaluation."/><Empty title={error?"Study unavailable":"Loading frozen results"}>{error?<><p role="alert">{error}</p><button className="button secondary compact" onClick={()=>setRetry(v=>v+1)}>Retry</button></>:"Reading the declared protocol and stored results."}</Empty></>;
 const fold=holdout||artifact.holdouts[0], trainingSeed=seed??artifact.training_seeds[0];
 const run=artifact.runs.find(item=>item.holdout===fold&&item.seed===trainingSeed);
 const methods=[...new Set(artifact.conditions.map(condition=>condition.split("-")[0]))];
 return <>
   <Heading title="Confirmation study" desc="Fresh synthetic source groups evaluated under a frozen protocol."><Link className="button secondary" href="/demo/?view=experiments"><History size={16}/> Historical pilot</Link></Heading>
   <section className="panel big-panel study-section">
    <div className="panel-head"><div><h2><FlaskConical size={18}/> Independent CPU evaluation</h2><p>{artifact.runs.length} training runs · {artifact.conditions.length} detector conditions per run · {pct(artifact.nominal_fpr)} nominal FPR target</p></div><div className="inline-selects"><a className="button secondary compact" href="/study/metrics.csv" download><FileDown size={16}/> CSV</a><a className="button secondary compact" href="/study/summary.json" download><FileDown size={16}/> JSON</a><a className="button primary compact" href="/study/report.pdf" download><FileDown size={16}/> PDF</a></div></div>
    <div className="study-meta"><span>Protocol <strong className="monotext">{artifact.protocol_id}</strong></span><span>Known · {artifact.known.join(", ")}</span><span>Held out · {artifact.holdouts.join(", ")}</span><span>SNR · {artifact.snrs.join(", ")} dB</span></div>
    <p className="panel-copy">Each row summarizes the same method across the declared holdouts and training seeds. Seeds reuse test sources within a holdout, so these are descriptive averages of runs.</p>
    <div className="table-scroll" role="region" aria-label="Across-run method summary" tabIndex={0}><table><thead><tr><th scope="col">Method</th><th scope="col">Mean raw AUROC</th><th scope="col">AUROC range</th><th scope="col">Mean estimated-SNR recall</th><th scope="col">Mean estimated-SNR known FPR</th></tr></thead><tbody>{methods.map(method=>{
      const ranking=rates(artifact.runs.map(r=>r.metrics[method+"-global"]?.pooled.auroc??null));
      const estimates=artifact.runs.map(r=>r.metrics[method+"-estimated"]?.pooled);
      return <tr key={method}><th scope="row">{names[method]??method}</th><td>{num(average(ranking))}</td><td>{ranking.length?num(Math.min(...ranking))+"–"+num(Math.max(...ranking)):"Unavailable"}</td><td>{pct(average(rates(estimates.map(v=>v?.recall??null))))}</td><td>{pct(average(rates(estimates.map(v=>v?.fpr??null))))}</td></tr>;
    })}</tbody></table></div>
   </section>
   <section className="panel big-panel study-section"><div className="panel-head"><div><h2>Inspect a held-out evaluation</h2><p>{run?`${run.counts.test} final windows · ${run.counts.calibration} known calibration windows · ${run.run}`:"This configuration has no stored result."}</p></div><div className="inline-selects"><label>Held-out class <select value={fold} onChange={e=>setHoldout(e.target.value)}>{artifact.holdouts.map(v=><option key={v}>{v}</option>)}</select></label><label>Training seed <select value={trainingSeed} onChange={e=>setSeed(Number(e.target.value))}>{artifact.training_seeds.map(v=><option key={v}>{v}</option>)}</select></label></div></div></section>
   {run&&<><Results key={run.run} manifest={{id:run.run,config:{known:artifact.known,unknown:[run.holdout],fpr:artifact.nominal_fpr}}} evaluation={run.metrics} calibration={run.calibration} comparison/>
     <section className="panel big-panel"><div className="panel-head"><div><h2>Paired changes from {bundleLabel(artifact.comparison_reference)}</h2><p>Percentage points with 95% intervals from {artifact.paired_bootstrap_draws.toLocaleString()} paired source-group resamples.</p></div></div><div className="table-scroll" role="region" aria-label="Paired changes" tabIndex={0}><table><thead><tr><th scope="col">Condition</th><th scope="col">Unknown recall change</th><th scope="col">Known FPR change</th></tr></thead><tbody>{artifact.conditions.filter(c=>run.paired_deltas[c]&&c!==artifact.comparison_reference).map(c=><tr key={c}><th scope="row">{bundleLabel(c)}</th>{(["recall","fpr"] as const).map(metric=>{const d=run.paired_deltas[c][metric];return <td key={metric}>{points(d.estimate)} <small>[{d.ci95.map(points).join(", ")}] · {d.groups} groups</small></td>;})}</tr>)}</tbody></table></div></section>
     <section className="panel big-panel"><div className="panel-head"><div><h2>Study provenance</h2><p>Data and scoring were frozen before evaluating the held-out windows.</p></div></div><dl className="facts"><div><dt>Protocol digest</dt><dd className="hash">{artifact.protocol_sha}</dd></div><div><dt>Freeze digest</dt><dd className="hash">{artifact.freeze_sha}</dd></div><div><dt>Code revision</dt><dd className="hash">{artifact.revision}</dd></div><div><dt>Dataset seed</dt><dd>{artifact.dataset_seed}</dd></div><div><dt>Dataset fingerprint</dt><dd className="hash">{run.fingerprint}</dd></div><div><dt>Held-out test artifact digest</dt><dd className="hash">{run.heldout_test_file_sha}</dd></div></dl></section>
    </>}
 </>;
}

export function StudyLink(){
 return <section className="panel research-callout"><div><h2>Independent confirmation study</h2><p>Compare AE, DAE, and the known-class CNN on fresh held-out source groups.</p></div><Link className="button secondary compact" href="/demo/?view=study">Open study</Link></section>;
}
