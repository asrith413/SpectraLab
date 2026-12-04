"use client";
import {useEffect,useRef} from "react";
import Link from "next/link";
import {Activity, AudioLines, BookOpen, ChartNoAxesCombined, FlaskConical, ScanLine} from "lucide-react";
import {Brand} from "./shell";
import {getExamples} from "./pilot";

function HeroSignal(){
 const ref=useRef<HTMLCanvasElement>(null);
 useEffect(()=>{
   let stopped=false;
   getExamples().then(examples=>{
     const canvas=ref.current;if(!canvas||stopped)return;
     const sample=examples.find(x=>x.id==="qpsk-+6")??examples[0];
     const ctx=canvas.getContext("2d");if(!ctx)return;
     const draw=()=>{
       const w=canvas.clientWidth,h=canvas.clientHeight;if(!w||!h)return;
       const dpr=window.devicePixelRatio||1;canvas.width=w*dpr;canvas.height=h*dpr;ctx.scale(dpr,dpr);
       ctx.font="11px ui-monospace";ctx.lineWidth=1;ctx.textAlign="right";
       const left=39,right=w-18,top=9,bottom=h-30;
       for(let i=0;i<5;i++){const y=top+(bottom-top)*i/4;ctx.strokeStyle=i===2?"#385269":"#233b50";ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(right,y);ctx.stroke();ctx.fillStyle="#a2b6c9";ctx.fillText(String(2-i),28,y+4);}
       ctx.textAlign="center";
       for(let i=0;i<9;i++){const x=left+(right-left)*i/8;ctx.strokeStyle="#233b50";ctx.beginPath();ctx.moveTo(x,top);ctx.lineTo(x,bottom);ctx.stroke();if(i%2===0){ctx.fillStyle="#a2b6c9";ctx.fillText(String(i*16),x,bottom+20);}}
       for(const [c,color] of ["#62d9e8","#bda1fb"].entries()){
         const trace=sample.iq[c];ctx.lineWidth=1.6;ctx.strokeStyle=color;ctx.beginPath();
         trace.forEach((v,i)=>{const x=left+(right-left)*i/(trace.length-1),y=(top+bottom)/2-v*(bottom-top)/4; if(i)ctx.lineTo(x,y);else ctx.moveTo(x,y);});ctx.stroke();
       }
     };
     draw();const observer=new ResizeObserver(draw);observer.observe(canvas); if(stopped)observer.disconnect(); else cleanup=()=>observer.disconnect();
   }).catch(()=>{});
   let cleanup=()=>{};
   return()=>{stopped=true;cleanup();};
 },[]);
 return <div className="hero-instrument">
   <div className="instrument-top"><span><Activity size={19}/> Signal monitor</span><small><i/> PILOT CAPTURE</small></div>
   <div className="instrument-info"><div><strong>Baseband I/Q</strong><p>QPSK · synthetic capture · nominal +6 dB</p></div><div className="legend"><span><i style={{background:"#62d9e8"}}/> I</span><span><i style={{background:"#bda1fb"}}/> Q</span></div></div>
   <canvas ref={ref} role="img" aria-label="Recorded synthetic QPSK baseband I and Q waveform at nominal plus 6 decibels"/>
   <div className="instrument-foot"><span>128 COMPLEX SAMPLES</span><span>200 kS/s</span></div>
 </div>;
}
export default function Landing(){return <div className="landing">
 <header className="landing-nav"><div><Brand/><nav aria-label="Main navigation"><Link href="/demo/">Demo</Link><Link href="/methodology/">Methodology</Link><Link className="button secondary" href="/app/">Open workspace</Link></nav></div></header>
 <main id="main">
  <section className="hero">
    <div className="hero-copy"><div className="eyebrow"><RadioStamp/> RF RESEARCH STUDIO</div><h1>What changes<br/>when noise<br/><em>enters the signal?</em></h1><p>Explore I/Q waveforms and test how open-set detectors distinguish unfamiliar RF modulation from familiar signals in noisy conditions.</p><div className="hero-actions"><Link className="button primary" href="/demo/">Launch the demo</Link><Link className="button quiet" href="/methodology/"><BookOpen size={17}/> Read the methodology</Link></div></div>
    <HeroSignal/>
  </section>
  <div className="protocol-strip"><div><span>FRONT END</span><strong>Complex baseband I/Q</strong></div><div><span>DETECTORS</span><strong>AE and DAE</strong></div><div><span>CALIBRATION</span><strong>Global and noise-conditioned</strong></div><div><span>BENCHMARK</span><strong>Grouped synthetic pilot</strong></div></div>
  <section className="workflows"><div className="eyebrow">RESEARCH WORKFLOW</div><h2>From waveform to evidence.</h2><div className="workflow-grid"><article><AudioLines/><h3>Inspect</h3><p>Trace the I and Q channels, examine the I/Q scatter, and check how a received window was generated.</p></article><article><ScanLine/><h3>Detect</h3><p>Run an evaluated model and see how its reconstruction score compares with the calibrated threshold.</p></article><article><ChartNoAxesCombined/><h3>Compare</h3><p>Read unknown recall beside the observed false-positive rate across nominal SNR levels.</p></article></div></section>
 </main>
 <footer className="landing-footer"><Brand/><span><FlaskConical size={16}/> Open-set RF modulation research</span><Link href="/methodology/">Methodology</Link></footer>
 </div>;}
function RadioStamp(){return <span className="eyebrow-dot"/>;}
