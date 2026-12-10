"use client";

import {useEffect, useState} from "react";
import {Chart} from "./charts";
import {bundleLabel, num, pct} from "./pilot";
import {Empty, Heading, Shell} from "./shell";

type Method = {
  name:string; auroc:number; recall:number; fpr:number; known_accuracy:number;
  recall_by_snr:number[]; fpr_by_snr:number[];
};
type Research = {
  protocol:string; freeze:string; runs:number; snrs:number[]; methods:Method[];
  spectranet_parameters:number;
  explanation:{
    target:string; logit:number; label:string; nominal_snr_db:number;
    sample_id:string; integrated_gradients:number[][]; steps:number;
    completeness_error:number; checkpoint_sha256:string;
  };
};

export default function ResearchExplorer() {
  const [research,setResearch] = useState<Research|null>(null);
  const [error,setError] = useState("");
  const [method,setMethod] = useState("mahalanobis-global");
  const [activation,setActivation] = useState("relu");
  const [input,setInput] = useState(-1);
  useEffect(() => {
    const controller = new AbortController();
    fetch("/research/v2.json", {signal:controller.signal}).then(response => {
      if (!response.ok) throw Error("Measured results are currently unavailable.");
      return response.json() as Promise<Research>;
    }).then(setResearch).catch(err => {
      if (!controller.signal.aborted) setError(err.message);
    });
    return () => controller.abort();
  }, []);
  const score = research?.methods.find(row => row.name === method);
  const explanation = research?.explanation;
  const value = activation === "relu" ? Math.max(0,input) : Math.tanh(input);
  const gradient = activation === "relu" ? (input === 0 ? null : Number(input > 0)) : 1-value*value;
  return <Shell active="research" demo>
    <Heading title="Neural Network Explorer" desc="Compare measured open-set scores, inspect a checkpoint attribution and explore how activations transform inputs."/>
    {research && score && explanation ? <>
      <section className="panel big-panel">
        <div className="panel-head"><div><h2>Model comparison</h2><p>{research.runs} synthetic study runs with a global known-only cutoff.</p></div>
        <label>Detector score <select value={method} onChange={e=>setMethod(e.target.value)}>
          {research.methods.map(row=><option key={row.name} value={row.name}>{bundleLabel(row.name)}</option>)}
        </select></label></div>
        <div className="table-scroll" role="region" aria-label="Measured score comparison" tabIndex={0}>
          <table><thead><tr><th scope="col">Score</th><th scope="col">AUROC</th><th scope="col">Unknown recall</th><th scope="col">Known FPR</th></tr></thead>
          <tbody>{research.methods.map(row=><tr key={row.name}><th scope="row">{bundleLabel(row.name)}</th><td>{num(row.auroc)}</td><td>{pct(row.recall)}</td><td>{pct(row.fpr)}</td></tr>)}</tbody></table>
        </div>
        <Chart traces={[
          {name:"Unknown recall",x:research.snrs,y:score.recall_by_snr,color:"#1769c2",mode:"lines+markers"},
          {name:"Observed known FPR",x:research.snrs,y:score.fpr_by_snr,color:"#087f8c",mode:"lines+markers"}
        ]} xlabel="Nominal SNR (dB)" ylabel="Rate" title="Measured per-SNR performance" height={300} percent responsiveHeight/>
        <p className="panel-copy small-meta"><span className="monotext">{research.protocol}</span> · Freeze {research.freeze.slice(0,12)}</p>
      </section>
      <section className="panel big-panel">
        <div className="panel-head"><div><h2>SpectraNet checkpoint attribution</h2><p>Integrated gradients from zero input to a held-out waveform.</p></div></div>
        <dl className="facts"><div><dt>True modulation</dt><dd>{explanation.label}</dd></div><div><dt>Explained logit</dt><dd>{explanation.target}</dd></div><div><dt>Nominal SNR</dt><dd>{explanation.nominal_snr_db} dB</dd></div><div><dt>Completeness error</dt><dd>{num(explanation.completeness_error,5)}</dd></div><div><dt>Trainable parameters</dt><dd>{research.spectranet_parameters.toLocaleString()}</dd></div></dl>
        <Chart traces={explanation.integrated_gradients.map((channel,i)=>({name:i===0?"I attribution":"Q attribution",
          x:channel.map((_,j)=>j),y:channel,color:i===0?"#1769c2":"#087f8c",mode:"lines"}))}
          xlabel="Sample index" ylabel="Logit contribution" title="Input attribution by sample" height={270} responsiveHeight/>
        <p className="panel-copy">The sign indicates a contribution toward or away from the selected logit relative to the baseline. The graph describes this checkpoint and sample.</p>
      </section>
    </> : <Empty title={error?"Research results unavailable":"Loading research results"}>{error}</Empty>}
    <section className="panel big-panel">
      <div className="panel-head"><div><h2>Activation and gradient</h2><p>Illustrative scalar example</p></div>
      <div><label htmlFor="explorer-activation">Activation</label> <select id="explorer-activation" value={activation} onChange={e=>setActivation(e.target.value)}><option value="relu">ReLU</option><option value="tanh">Tanh</option></select></div></div>
      <div className="panel-copy"><label className="range-row">Input {num(input,2)}<input type="range" min={-4} max={4} step={.05} value={input} onChange={e=>setInput(Number(e.target.value))}/></label>
        <dl className="facts"><div><dt>Forward output</dt><dd>{num(value,3)}</dd></div><div><dt>Local derivative</dt><dd>{gradient===null?"Undefined at zero":num(gradient,3)}</dd></div></dl></div>
    </section>
  </Shell>;
}
