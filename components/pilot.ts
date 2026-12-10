export type IQ = number[][];
export type Sample = {id:string; label:string; group:string|null; snr:number|null; realized:number|null; sample_rate?:number|null; noise_seed:number; iq:IQ; reference:IQ|null};
export type Policy = {mode:string; target:number; count:number; source_groups?:number|null; quantile?:string; operator?:string; snr_origin?:string; bin_membership?:string; min_source_groups?:number; global_threshold:number; edges:number[]; bins:{snr:number;count:number;source_groups?:number|null;threshold:number;fallback:boolean}[]; estimate_range:number[]};
export type Metrics = {count:number;known:number;unknown:number;recall:number|null;fpr:number|null;auroc:number|null;average_precision:number|null;known_accuracy:number|null;precision:number|null;f1:number|null;prevalence:number|null;reference_mse:number|null; reference_mse_reason?:string|null;ranking_reason:string|null;source_groups?:number;undefined_reasons?:Record<string,string>;ci95?:Record<string,number[]|null>};
export type Evaluation = {model:string;mode:string;score_definition?:string;pooled:Metrics;per_snr:(Metrics & {snr:number})[];per_class:(Metrics & {label:string})[]};
export type Manifest = {id:string;fingerprint:string; shape:number[];sample_rate:number|null;publication:string;protocol:string;revision:string;counts:Record<string,number>;config:{seed:number;epochs:number;sources:number;fpr:number;known:string[];unknown:string[];snrs:number[]};versions:Record<string,string>;score:string;input:string};
export type Result = {score:number;threshold:number;threshold_origin:string;snr:number|null;estimated_snr:number;snr_bin:number|null;snr_source:string; decision:"accepted_known"|"suspected_unknown";classifier:string|null;observed:IQ;reconstruction:IQ|null;fingerprint:string;bundle:string;milliseconds?:number;score_definition?:string;score_version?:string;input_version?:string;run_id?:string;input_id?:string};
export type Layer = {op:"conv"|"relu"|"up"|"mean"|"linear";output:number;input:number;kernel:number;stride:number;padding:number;weights:number[];bias:number[]};
export type Pilot = {manifest:Manifest;examples:Sample[];evaluation:Record<string,Evaluation>;calibration:Record<string,Policy>;weights:Record<string,Layer[]>};
export const BUNDLES = ["ae-global","ae-oracle","ae-estimated","dae-global","dae-oracle","dae-estimated","cnn-global","cnn-oracle","cnn-estimated"];
export const bundleLabel = (name:string) => name.toUpperCase().replace("-", " / ").replace("ORACLE","NOMINAL SNR").replace("ESTIMATED","ESTIMATED SNR");
export const RECONSTRUCTION_SCORE="Mean squared difference between the normalized received window and its reconstruction.";
export const CNN_SCORE="One minus the classifier’s highest softmax score for a known class.";
const EXTRA_SCORE_TEXT:Record<string,string>={
  energy:"Negative temperature-scaled log-sum-exp of known-class logits.",
  mahalanobis:"Squared distance to the nearest known-class centroid with regularized covariance.",
  prototype:"Squared Euclidean embedding distance to the nearest known-class centroid."
};
export const scoreDescription=(bundle:string,explicit?:string)=>explicit&&!/^[a-z0-9-]+-v[0-9]+$/.test(explicit)?explicit:(EXTRA_SCORE_TEXT[bundle.split("-")[0]]??(bundle.startsWith("cnn-")?CNN_SCORE:RECONSTRUCTION_SCORE));
export type SavedAnalysis={id:string;created:string;calibrated:Result;override:number|null;exploration:{decision:Result["decision"]}|null;manifest:Manifest;sample:Sample};
export const pct = (n:number|null|undefined) => n == null ? "—" : (n*100).toFixed(1)+"%";
export const num = (n:number|null|undefined, places=3) => n == null ? "—" : n.toFixed(places);

async function pilotFile<T>(name:string):Promise<T>{
  const response=await fetch("/pilot/"+name+".json");
  if(!response.ok)throw Error("The evaluated pilot bundle is unavailable.");
  return response.json();
}

let examplesRequest:Promise<Sample[]>|null=null;
export function getExamples(){
  return examplesRequest??=pilotFile<Sample[]>("examples").catch(e=>{examplesRequest=null;throw e;});
}

let data:Promise<Pilot>|null = null;
export function getPilot(){
  if(!data){
    data = Promise.all([pilotFile<Manifest>("manifest"),getExamples(),pilotFile<Pilot["evaluation"]>("evaluation"),pilotFile<Pilot["calibration"]>("calibration"),pilotFile<Pilot["weights"]>("weights")])
      .then(([manifest,examples,evaluation,calibration,weights])=>({manifest,examples,evaluation,calibration,weights}))
      .catch(err=>{data=null;throw err;});
  }
  return data;
}

function forward(input:IQ, layers:Layer[]){
  let current = input;
  for(const layer of layers){
    if(layer.op==="relu"){ current=current.map(row=>row.map(x=>Math.max(0,x))); continue; }
    if(layer.op==="up"){ current=current.map(row=>row.flatMap(x=>[x,x])); continue; }
    if(layer.op==="mean"){ current=[current.map(row=>row.reduce((a,b)=>a+b,0)/row.length)]; continue; }
    if(layer.op==="linear"){
      current=[layer.bias.map((base,i)=>current[0].reduce((sum,x,j)=>sum+x*layer.weights[i*layer.input+j],base))];
      continue;
    }
    const length=current[0].length;
    const points=Math.floor((length+2*layer.padding-layer.kernel)/layer.stride)+1;
    const output=Array.from({length:layer.output},()=>Array<number>(points));
    for(let c=0;c<layer.output;c++){
      for(let t=0;t<points;t++){
        let value=layer.bias[c]; const start=t*layer.stride-layer.padding;
        for(let i=0;i<layer.input;i++){
          const offset=(c*layer.input+i)*layer.kernel;
          for(let k=0;k<layer.kernel;k++) if(start+k>=0 && start+k<length) value+=current[i][start+k]*layer.weights[offset+k];
        }
        output[c][t]=Math.fround(value);
      }
    }
    current=output;
  }
  return current;
}

export function scale(iq:IQ){return Math.sqrt(iq.reduce((s,channel)=>s+channel.reduce((a,x)=>a+x*x,0),0)/128);}
export function predict(pilot:Pilot,sample:Sample,bundle:string):Result{
  const started=performance.now();
  const power=scale(sample.iq);
  if(!Number.isFinite(power)||power<1e-7) throw Error("Every window must have finite, nonzero I/Q power.");
  const observed=sample.iq.map(r=>r.map(x=>Math.fround(x/power)));
  const reconstruction=forward(observed,pilot.weights[bundle.split("-")[0]]);
  const score=observed.reduce((total,row,c)=>total+row.reduce((s,y,i)=>s+(y-reconstruction[c][i])**2,0),0)/256;
  const estimate=forward(observed,pilot.weights.snr)[0][0]*18;
  const policy=pilot.calibration[bundle];
  const snr=policy.mode==="global"?null:policy.mode==="oracle"?sample.snr:estimate;
  let threshold=policy.global_threshold, bin:number|null=null, origin="global";
  if(policy.mode!=="global"){
    if(snr===null) origin="missing-snr-global-fallback";
    else if(snr<policy.estimate_range[0]||snr>policy.estimate_range[1]) origin="out-of-range-global-fallback";
    else {
      const cell=policy.bins[policy.edges.filter(edge=>snr>=edge).length];
      threshold=cell.threshold; bin=cell.snr; origin=cell.fallback?"sparse-bin-global-fallback":"conditional";
    }
  }
  const classifier=forward(observed,pilot.weights.classifier)[0];
  return {score,threshold,threshold_origin:origin,snr,snr_source:policy.mode==="estimated"?"frozen estimator":policy.mode==="oracle"?"nominal provided":"not used",snr_bin:bin,estimated_snr:estimate,decision:score>threshold?"suspected_unknown":"accepted_known",classifier:score<=threshold?pilot.manifest.config.known[classifier.indexOf(Math.max(...classifier))]:null,observed,reconstruction,fingerprint:pilot.manifest.fingerprint,bundle,milliseconds:performance.now()-started};
}

export function simulate(sample:Sample,target:number,seed:number):Sample{
  const reference=sample.reference;
  if(!reference) throw Error("An aligned reference is required for this simulation.");
  let state=seed>>>0 || 1;
  const uniform=()=>{state^=state<<13;state^=state>>>17;state^=state<<5;return ((state>>>0)+1)/4294967297;};
  const base=scale(reference)**2;
  const std=Math.sqrt(base/(2*10**(target/10)));
  let noise=0;
  const iq=reference.map(row=>row.map(x=>{
    const received=Math.fround(x+std*Math.sqrt(-2*Math.log(uniform()))*Math.cos(2*Math.PI*uniform()));
    noise+=(received-x)**2;return received;
  }));
  return {...sample,iq,snr:target,realized:10*Math.log10(base/(noise/128)),noise_seed:seed};
}

export function download(name:string,value:string,mime="application/json"){
  const url=URL.createObjectURL(new Blob([value],{type:mime}));
  const a=document.createElement("a");a.href=url;a.download=name;a.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}
