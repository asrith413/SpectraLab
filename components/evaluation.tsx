"use client";
import {useMemo,useState} from "react";
import {ChartNoAxesCombined, FileDown, FlaskConical, Target} from "lucide-react";
import {bundleLabel,download,Evaluation,Manifest,Metrics,num,pct,Policy,scoreDescription} from "./pilot";
import {Chart,PALETTE} from "./charts";

function MetricValue({row,metric,rate=false}:{row:Metrics;metric:"recall"|"fpr"|"auroc"|"known_accuracy"|"average_precision"|"reference_mse"|"precision"|"f1";rate?:boolean}){
 const value=row[metric];
 if(value!=null)return <>{rate?pct(value):num(value,metric==="reference_mse"?5:3)}</>;
 const reason=row.undefined_reasons?.[metric]??(metric==="recall"?"No held-out windows in this subset.":metric==="fpr"||metric==="known_accuracy"?"No known windows in this subset.":row.ranking_reason??"The metric is unavailable for this detector and subset.");
 return <span className="undefined-metric" title={reason}>—<span className="sr-only">Unavailable. {reason}</span></span>;
}

export function Results({manifest,evaluation,calibration,comparison=false}:{manifest:{id:string;config:Pick<Manifest["config"],"known"|"unknown"|"fpr">};evaluation:Record<string,Evaluation>;calibration:Record<string,Policy>;comparison?:boolean}){
 const conditions=Object.keys(evaluation).filter(x=>calibration[x]);
 const [selection,setSelection]=useState("dae-estimated"),[alternative,setAlternative]=useState("");
 const bundle=evaluation[selection]?selection:conditions[0];
 const result=evaluation[bundle], policy=calibration[bundle];
 const compared=alternative&&alternative!==bundle?evaluation[alternative]:null;
 const traces=useMemo(()=>{
   if(!result)return [];
   const data=result.per_snr;
   const x=data.map(row=>row.snr);
   return [{name:"Unknown recall",x,y:data.map(row=>row.recall),color:PALETTE[0],mode:"lines+markers"},
    {name:"Observed known FPR",x,y:data.map(row=>row.fpr),color:PALETTE[2],mode:"lines+markers"},
    {name:"Nominal FPR target",x,y:data.map(()=>manifest.config.fpr),color:PALETTE[4],dash:"dot"},
    ...(comparison&&compared?[
      {name:"Comparison recall",x:compared.per_snr.map(row=>row.snr),y:compared.per_snr.map(row=>row.recall),color:PALETTE[1],dash:"dash"},
      {name:"Comparison known FPR",x:compared.per_snr.map(row=>row.snr),y:compared.per_snr.map(row=>row.fpr),color:PALETTE[3],dash:"dash"},
    ]:[])];
 },[result,manifest.config.fpr,comparison,compared]);
 if(!result)return null;
 const count=result.pooled;
 return <>
 <section className="panel big-panel study-section"><div className="panel-head"><div><h2>Detection across nominal SNR</h2><p><span className="monotext">{manifest.id}</span> · {manifest.config.known.join(", ")} known · {manifest.config.unknown.join(", ")} held out</p></div><div className="inline-selects"><select aria-label="Detector condition" value={bundle} onChange={e=>{setSelection(e.target.value);if(e.target.value===alternative)setAlternative("");}}>{conditions.map(x=><option key={x} value={x}>{bundleLabel(x)}</option>)}</select>{comparison&&<select aria-label="Compare detector condition" value={alternative} onChange={e=>setAlternative(e.target.value)}><option value="">Compare a condition</option>{conditions.filter(x=>x!==bundle).map(x=><option key={x} value={x}>{bundleLabel(x)}</option>)}</select>}</div></div>
 <div className="study-meta"><span>{scoreDescription(bundle,result.score_definition)}</span>{compared&&<span>Comparison · {bundleLabel(alternative)}</span>}</div>
 <Chart traces={traces} xlabel="Nominal SNR (dB)" ylabel="Rate" percent height={310} title="Per-SNR detection performance" responsiveHeight/>
 </section>
 <div className="summary-grid" aria-label="Pooled test metrics">
  <article className="panel summary-card"><ChartNoAxesCombined size={18}/><span>Unknown recall</span><strong><MetricValue row={count} metric="recall" rate/></strong><small>{count.unknown} held-out test windows {count.ci95?.recall&&"· 95% CI "+count.ci95.recall.map(pct).join("–")}</small></article>
  <article className="panel summary-card"><Target size={18}/><span>Observed known FPR</span><strong><MetricValue row={count} metric="fpr" rate/></strong><small>{count.known} known test windows · {pct(manifest.config.fpr)} target {count.ci95?.fpr&&"· 95% CI "+count.ci95.fpr.map(pct).join("–")}</small></article>
  <article className="panel summary-card"><FlaskConical size={18}/><span>Raw-score AUROC</span><strong><MetricValue row={count} metric="auroc"/></strong><small>{count.count} windows · {pct(count.prevalence)} unknown {count.source_groups!=null&&"· "+count.source_groups+" source groups"}</small></article>
 </div>
 <section className="panel big-panel"><div className="panel-head"><div><h2>Per-SNR results</h2><p>Window-weighted rates · 95% source-group bootstrap intervals in brackets</p></div></div><div className="table-scroll" role="region" aria-label="Per-SNR results" tabIndex={0}><table><thead><tr>{["Nominal SNR","Known","Unknown","Unknown recall","Observed FPR","AUROC"].map(x=><th scope="col" key={x}>{x}</th>)}</tr></thead><tbody>{result.per_snr.map(row=><tr key={row.snr}><th scope="row">{row.snr} dB</th><td>{row.known}</td><td>{row.unknown}</td><td><MetricValue row={row} metric="recall" rate/> {row.ci95?.recall&&<small>[{row.ci95.recall.map(pct).join(", ")}]</small>}</td><td><MetricValue row={row} metric="fpr" rate/> {row.ci95?.fpr&&<small>[{row.ci95.fpr.map(pct).join(", ")}]</small>}</td><td><MetricValue row={row} metric="auroc"/></td></tr>)}</tbody></table></div></section>
 <section className="panel big-panel"><div className="panel-head"><div><h2>Per-class results</h2><p>Recall applies to held-out classes and false-positive rate applies to known classes.</p></div></div><div className="table-scroll" role="region" aria-label="Per-class results" tabIndex={0}><table><thead><tr>{["Class","Scope","Windows","Unknown recall","Observed FPR","Known accuracy"].map(x=><th key={x} scope="col">{x}</th>)}</tr></thead><tbody>{result.per_class.map(r=><tr key={r.label}><th scope="row">{r.label}</th><td>{r.unknown?"Held out":"Known"}</td><td>{r.count}</td><td><MetricValue row={r} metric="recall" rate/></td><td><MetricValue row={r} metric="fpr" rate/></td><td><MetricValue row={r} metric="known_accuracy" rate/></td></tr>)}</tbody></table></div><div className="metric-strip">Average precision <MetricValue row={count} metric="average_precision"/> · Precision <MetricValue row={count} metric="precision" rate/> · F1 <MetricValue row={count} metric="f1"/> · Reference MSE <MetricValue row={count} metric="reference_mse"/></div></section>
 {policy&&<section className="panel big-panel"><div className="panel-head"><div><h2>Calibration snapshot</h2><p>{policy.count} known windows {policy.source_groups!=null&&"· "+policy.source_groups+" source groups"} · global cut {num(policy.global_threshold,5)} · {pct(policy.target)} nominal FPR target</p></div></div>
 {policy.mode!=="global"&&<><div className="study-meta"><span>SNR source · {policy.snr_origin??(policy.mode==="estimated"?"Frozen estimator":"Provided nominal SNR")}</span><span>Edges · {policy.edges.join(", ")} dB</span><span>Missing and out-of-range SNRs use the global cut.</span></div><div className="table-scroll" role="region" aria-label="Calibration bins" tabIndex={0}><table><thead><tr><th scope="col">Bin center</th><th scope="col">Known windows</th><th scope="col">Known groups</th><th scope="col">Threshold</th><th scope="col">Policy</th></tr></thead><tbody>{policy.bins.map(x=><tr key={x.snr}><th scope="row">{x.snr} dB</th><td>{x.count}</td><td>{x.source_groups??"Unavailable"}</td><td>{num(x.threshold,5)}</td><td>{x.fallback?"Global fallback":"Conditional"}</td></tr>)}</tbody></table></div></>}
 {policy.quantile&&<p className="panel-copy">Empirical quantile method {policy.quantile}. The detector flags scores strictly above the threshold.</p>}
 </section>}
 </>;
}

export function PublicReports({manifest,evaluation,calibration}:{manifest:Manifest;evaluation:Record<string,Evaluation>;calibration:Record<string,Policy>}){
 const rows=Object.entries(evaluation).flatMap(([b,r])=>r.per_snr.map(s=>[b,s.snr,s.count,s.known,s.unknown,s.recall,s.fpr,s.auroc,s.average_precision].join(",")));
 return <section className="panel big-panel"><div className="panel-head"><div><h2>Historical synthetic pilot</h2><p>{manifest.id} · {manifest.shape[0].toLocaleString()} total windows · {manifest.counts.test} final test windows</p></div></div><p className="panel-copy">The pilot compares the effect of training objective and calibration policy under matched nominal noise bins. Results are from one seed and one held-out class on controlled synthetic captures.</p><div className="report-buttons"><button className="button secondary" onClick={()=>download("spectralab-pilot.csv",["bundle,snr,count,known,unknown,recall,fpr,auroc,average_precision",...rows].join("\n"),"text/csv")}><FileDown size={16}/> CSV</button><button className="button secondary" onClick={()=>download("spectralab-pilot.json",JSON.stringify({manifest,evaluation,calibration},null,2))}><FileDown size={16}/> JSON</button><a className="button primary" href="/pilot/report.pdf" download><FileDown size={16}/> PDF</a></div></section>;
}
