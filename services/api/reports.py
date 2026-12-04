import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def reports(run, dest):
    run, dest = Path(run), Path(dest)
    dest.mkdir(exist_ok=False,parents=True)
    manifest, evaluation, calibration = [json.loads((run/f"{f}.json").read_text()) for f in ("manifest","evaluation","calibration")]
    (dest/"report.json").write_text(json.dumps(dict(manifest=manifest,evaluation=evaluation,calibration=calibration),indent=2))
    names=["bundle","scope","group","count","known","unknown","recall","fpr","auroc","average_precision","precision","f1","known_accuracy","reference_mse","score_definition","source_groups","prevalence"]
    with (dest/"report.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,names,extrasaction="ignore")
        writer.writeheader()
        for key,r in evaluation.items():
            definition=r.get("score_definition",manifest["score"])
            writer.writerow(dict(bundle=key,scope="pooled",score_definition=definition,**r["pooled"]))
            for label,series in (("snr",r["per_snr"]),("label",r["per_class"])):
                for row in series:
                    writer.writerow(dict(bundle=key,scope=label,group=row[label],score_definition=definition,**row))
    style=getSampleStyleSheet()
    p=lambda value:Paragraph(str(value),style["BodyText"])
    cfg=manifest["config"]
    flow=[Paragraph("SpectraLab evaluation",style["Title"]),p(f"Run {manifest['id']} | {manifest['protocol']}"),Spacer(1,14),
          Paragraph("Research question",style["Heading2"]),p("How do reconstruction training and noise-conditioned calibration affect detection of held-out RF modulation?"),
          Paragraph("Protocol and units",style["Heading2"]),p(f"Known classes: {', '.join(cfg['known'])}. Held out: {', '.join(cfg['unknown'])}. Nominal SNR: {', '.join(str(x) for x in cfg['snrs'])} dB. Seed {cfg['seed']}. {cfg['epochs']} epochs per objective and predictor. Nominal FPR target {cfg['fpr']:.1%}."),
          p(f"Shape {manifest['shape']}, {manifest['dtype']}. Partitions: {manifest['counts']}. Metrics weight each received window once. Intervals use source-group resampling."),
          Paragraph("Limitations",style["Heading2"]),p("Single synthetic data protocol and seed. Unknown modulation is a statistical hypothesis about a waveform. A low false-positive rate on synthetic data gives no deployment guarantee."),
          Paragraph("Provenance",style["Heading2"]),p(f"Dataset SHA-256: {manifest['fingerprint']}"),p(f"Revision {manifest['revision']}. {manifest['hardware']}. {manifest['versions']}."),
          p(f"Preprocessing: {manifest['input']}. Raw score definition is declared on each condition page.")]
    def display(value):
        return "Unavailable" if value is None else f"{value:.1%}"
    def table(rows,widths):
        result=Table(rows,colWidths=widths,repeatRows=1)
        result.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e8f0f6")),
                                   ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f5f7fa")]),
                                   ("BOTTOMPADDING",(0,0),(-1,-1),6)]))
        return result
    for key,result in evaluation.items():
        cut=calibration[key]
        fig,ax=plt.subplots(figsize=(7.2,2.9),layout="constrained")
        x=[row["snr"] for row in result["per_snr"]]
        ax.plot(x,[row["recall"] for row in result["per_snr"]],"o-",label="Unknown recall",color="#1769c2")
        ax.plot(x,[row["fpr"] for row in result["per_snr"]],"o-",label="Observed known FPR",color="#087f8c")
        ax.axhline(cut["target"],color="#9a5b00",linestyle=":",label="Nominal FPR target")
        ax.set(xlabel="Nominal SNR (dB)",ylabel="Rate",ylim=(0,1.02),xticks=x)
        ax.grid(alpha=.2);ax.legend(loc="upper right")
        chart=dest/(key+".png");fig.savefig(chart,dpi=128);plt.close(fig)
        m=result["pooled"]
        flow += [PageBreak(),Paragraph(key.upper(),style["Heading1"]),p(f"{m['count']} final windows | unknown prevalence {display(m['prevalence'])} | recall {display(m['recall'])} | observed FPR {display(m['fpr'])}"),
                 p(f"Raw-score AUROC {m['auroc']:.3f} | average precision {m['average_precision']:.3f} | global cut {cut['global_threshold']:.5f} | {cut['count']} known calibration windows"),
                 p(f"Score definition: {result.get('score_definition',manifest['score'])}. Reference reconstruction MSE: "+(f"{m['reference_mse']:.5f}" if m.get("reference_mse") is not None else "Unavailable for this detector.")),
                 Image(str(chart),width=465,height=186),
                 table([["Nominal SNR","Known","Unknown","Recall","Observed FPR"]]+[[r["snr"],r["known"],r["unknown"],display(r["recall"]),display(r["fpr"])] for r in result["per_snr"]],[104,72,72,105,112]),
                 Spacer(1,10),table([["Class","Windows","Recall","Observed FPR","Known accuracy"]]+[[r["label"],r["count"],display(r["recall"]),display(r["fpr"]),display(r["known_accuracy"])] for r in result["per_class"]],[104,72,89,99,101])]
        if cut["mode"]!="global":
            flow += [Spacer(1,8),p("Calibration bin counts (nearest nominal center): "+", ".join(f"{b['snr']} dB: {b['count']} windows / {b.get('source_groups','unavailable')} groups"+(" (fallback)" if b["fallback"] else "") for b in cut["bins"]))]
    SimpleDocTemplate(str(dest/"report.pdf"),title="SpectraLab evaluation").build(flow)
