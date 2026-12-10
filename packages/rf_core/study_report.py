"""Render the frozen study aggregate report from the same result registry as the UI."""
from collections import defaultdict
from io import BytesIO
from statistics import mean
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

INK = colors.HexColor("#142235")
TEAL = colors.HexColor("#087f8c")
MUTED = colors.HexColor("#526277")


def pct(value):
    return "Unavailable" if value is None else f"{value:.1%}"


def number(value, places=3):
    return "Unavailable" if value is None else f"{value:.{places}f}"


def interval(value):
    return "Unavailable" if value is None else f"{value[0]*100:.1f} to {value[1]*100:.1f}"


def table(rows, widths):
    result = Table(rows,colWidths=widths,repeatRows=1,hAlign="LEFT")
    result.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),TEAL),("TEXTCOLOR",(0,0),(-1,0),colors.white),
        ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,0),8),
        ("FONTSIZE",(0,1),(-1,-1),8),("TEXTCOLOR",(0,1),(-1,-1),INK),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f2f6fa")]),
        ("LINEBELOW",(0,0),(-1,0),.5,TEAL),("TOPPADDING",(0,0),(-1,-1),6),
        ("BOTTOMPADDING",(0,0),(-1,-1),6),("VALIGN",(0,0),(-1,-1),"MIDDLE")
    ]))
    return result


def color_chart(summary, runs):
    """Plot descriptive seed averages and ranges, at each frozen nominal SNR."""
    modes = ["global","oracle","estimated"]
    fig, axes = plt.subplots(2,3,figsize=(9.2,4.65),sharex=True,sharey=True,layout="constrained")
    for col,mode in enumerate(modes):
        axes[0,col].set_title({"global":"Global","oracle":"Nominal SNR","estimated":"Estimated SNR"}[mode])
        for row,metric in enumerate(("recall","fpr")):
            ax=axes[row,col]
            for model,color in (("ae","#1769c2"),("dae","#7856b8"),("cnn","#087f8c"),
                                ("energy","#b04a18"),("mahalanobis","#83434a"),("prototype","#516723")):
                if f"{model}-{mode}" not in summary["conditions"]:
                    continue
                by_snr = list(zip(*[[cell[metric] for cell in run["metrics"][f"{model}-{mode}"]["per_snr"]] for run in runs]))
                ax.plot(summary["snrs"],list(map(mean,by_snr)),marker="o",markeredgewidth=0,ms=4,lw=1.5,color=color,label=model.upper())
                ax.fill_between(summary["snrs"],list(map(min,by_snr)),list(map(max,by_snr)),color=color,alpha=.15)
            if row==1:
                ax.axhline(summary["nominal_fpr"],color="#a66e24",linestyle="--",lw=1,label="Nominal target")
                ax.set_xlabel("Nominal SNR (dB)")
                ax.set_xticks(summary["snrs"])
            if col==0:
                ax.set_ylabel("Unknown recall" if row==0 else "Observed known FPR")
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            ax.set_ylim(0,1.02)
            ax.grid(axis="y",alpha=.23)
    axes[0,0].legend(frameon=False,fontsize=8,loc="upper left")
    axes[1,2].legend(labels=["Nominal target"],handles=[axes[1,2].lines[-1]],frameon=False,fontsize=8,loc="upper right")
    stream=BytesIO()
    fig.savefig(stream,format="png",dpi=162)
    plt.close(fig)
    stream.seek(0)
    return Image(stream,width=466,height=235.5)


def render(summary, path):
    style=getSampleStyleSheet()
    style.add(ParagraphStyle(name="SpectraTag",fontName="Helvetica-Bold",fontSize=9,leading=13,textColor=TEAL))
    style.add(ParagraphStyle(name="SpectraTitle",fontName="Helvetica-Bold",fontSize=29,leading=32,textColor=INK,spaceAfter=15))
    style.add(ParagraphStyle(name="SpectraText",fontName="Helvetica",fontSize=10,leading=15,textColor=INK,spaceAfter=8))
    style.add(ParagraphStyle(name="SpectraCaption",fontName="Helvetica",fontSize=8.5,leading=11,textColor=MUTED,spaceAfter=8))
    p=lambda text:Paragraph(text,style["SpectraText"])
    h=lambda text:Paragraph(text,style["Heading2"])
    note=lambda text:Paragraph(text,style["SpectraCaption"])

    by_holdout=defaultdict(list)
    for run in summary["runs"]:
        by_holdout[run["holdout"]].append(run)
    primary=[[ "Method and policy","Recall range","Observed FPR range","AUROC range","Mean AP" ]]
    for bundle in summary["conditions"]:
        values=[r["metrics"][bundle]["pooled"] for r in summary["runs"]]
        primary.append([bundle.upper(),
            f"{pct(min(v['recall'] for v in values))} to {pct(max(v['recall'] for v in values))}",
            f"{pct(min(v['fpr'] for v in values))} to {pct(max(v['fpr'] for v in values))}",
            f"{number(min(v['auroc'] for v in values))} to {number(max(v['auroc'] for v in values))}",
            number(mean(v["average_precision"] for v in values))])
    known=", ".join(summary["known"])
    unknown=", ".join(summary["holdouts"])
    seeds=", ".join(map(str,summary["training_seeds"]))
    first=summary["runs"][0]["metrics"]["ae-global"]["pooled"]
    content=[Paragraph("SPECTRALAB  /  INDEPENDENT CPU EVALUATION",style["SpectraTag"]),
             Paragraph("Noise-aware open-set<br/>modulation detection",style["SpectraTitle"]),
             p(f"Known modulation classes were {escape(known)}. The separately held-out categories were {escape(unknown)}. Training seeds were {seeds}. The nominal FPR target was {pct(summary['nominal_fpr'])}."),
             p(f"Each run evaluated {first['count']} held-out windows across {first['source_groups']} independent source groups. Unknown prevalence was {pct(first['prevalence'])}."),
             h("What the matrix shows"),
             table(primary,[118,86,100,96,64]),Spacer(1,10),
             note("Ranges are descriptive minima to maxima across completion runs. Mean average precision averages run-level AP. Test windows are shared across training seeds and known test windows are also shared across holdouts."),
             h("Design and decision"),
             p("The autoencoder (AE) reconstructs the normalized received window. The denoising autoencoder (DAE) reconstructs the aligned normalized pre-noise reference. Both scores use received-to-reconstruction MSE. The supervised CNN reuses known-class logits and scores 1 minus maximum known-class softmax. This score measures model confidence."),
             p("Training and model selection use known development examples. Thresholds use a separate known calibration partition. Fresh test arrays open after calibration. Thresholds are compared with a strict greater-than rule. Denoising reference MSE is a separate quality measure."),
             h("Provenance"),
             note(f"Protocol {escape(summary['protocol_id'])}<br/>Config SHA-256 {summary['protocol_sha']}<br/>Freeze SHA-256 {summary['freeze_sha']}<br/>Revision {summary['revision']}"),
             PageBreak(),h("Historical result and limitations"),
             p("The earlier held-out 8PSK pilot was used to motivate the comparison. Its raw-score AUROC was 0.491831 for AE and 0.493148 for DAE. DAE reduced reference MSE from about 0.0851 to 0.0660, while ranking changed by approximately 0.0013. The frozen pilot audit shows substantial residual overlap within SNR bins. Its preserved results are exploratory for method selection."),
             p("The independent study uses a synthetic baseband channel with separately evaluated holdout categories. Test results describe this channel, class mix, and source budget. An unfamiliar signal is a modulation hypothesis. Generalization to over-the-air captures would require a separate benchmark."),
             p("AUROC and average precision use unchanged raw scores across threshold policies. More unknown recalls can accompany more false alarms. Known calibration targets are estimated from finite data. Class-label supervision differs between the confidence baseline and reconstruction models."),
             h("Calibration and uncertainty"),
             p("Nominal SNR is the declared simulation target. Realized finite-window SNR and estimated SNR are stored independently. Estimated-SNR calibration and inference use the same frozen estimator. Interior bin edges are adjacent SNR midpoints, left inclusive. Independent source-group and window minimums both apply. Sparse bins, missing estimates, and out-of-range values use the global known-only threshold."),
             p(f"Each conditional interval resamples source groups within known and unknown strata. Paired differences versus {escape(summary['comparison_reference'].upper())} use {summary['paired_bootstrap_draws']} resamples with the same sources within each run. Descriptive comparisons across seeds treat their test windows as repeated measurements."),
             h("Accompanying machine-readable results"),
             p("Summary JSON and CSV contain all prespecified pooled, per-SNR, and per-class values. The study archive contains the frozen protocol, split manifests, checkpoints, calibration, individual test scores, and artifact digests. Null metrics include reasons in the JSON.")]
    averages = {b:{k:mean(r["metrics"][b]["pooled"][k] for r in summary["runs"])
                    for k in ("recall","fpr","auroc")}
                for b in summary["conditions"]}
    cnn_ranking = [r["metrics"]["cnn-global"]["pooled"]["auroc"] for r in summary["runs"]]
    quality = {b:mean(r["metrics"][b]["pooled"]["reference_mse"] for r in summary["runs"]) for b in ("ae-global","dae-global")}
    content.extend([h("Observed comparisons"),
        p(f"Mean raw-score AUROC was {number(averages['ae-global']['auroc'])} for AE, "
          f"{number(averages['dae-global']['auroc'])} for DAE, and {number(averages['cnn-global']['auroc'])} for CNN confidence. "
          f"CNN confidence ranged from {number(min(cnn_ranking))} to {number(max(cnn_ranking))} by run. "
          f"Estimated-SNR operating points for AE and DAE had mean observed known FPRs of "
          f"{pct(averages['ae-estimated']['fpr'])} and {pct(averages['dae-estimated']['fpr'])}, respectively."),
        p(f"Mean reference MSE was {number(quality['ae-global'],5)} for AE and {number(quality['dae-global'],5)} for DAE. "
          "The study retains all prespecified scores and calibration policies.")])
    for holdout,runs in by_holdout.items():
        content.extend([PageBreak(),Paragraph(f"Held out {escape(holdout)}",style["SpectraTitle"]),
                        p("Seed means and seed ranges by nominal SNR. Panels share a rate scale. Shading describes variation over training seed."),
                        color_chart(summary,runs),Spacer(1,8),
                        note("The dashed line is the nominal calibration target. Observed false-positive rate is measured on frozen known test data.")])
        denoise=[(r["seed"], r["metrics"]["ae-global"]["pooled"]["reference_mse"],r["metrics"]["dae-global"]["pooled"]["reference_mse"]) for r in runs]
        content += [h("Reference reconstruction quality"),table([["Seed","AE reference MSE","DAE reference MSE"]]+
                   [[seed,number(a,5),number(b,5)] for seed,a,b in denoise],[64,140,140])]
        for run in runs:
            heading=f"Seed {run['seed']}  /  {escape(run['run'])}"
            result_rows=[["Condition","Recall","FPR","AUROC","AP","Known acc.","ΔR 95% pp","ΔFPR 95% pp"]]
            for bundle,item in run["metrics"].items():
                metric=item["pooled"]
                delta=run["paired_deltas"][bundle]
                result_rows.append([bundle.upper(),pct(metric["recall"]),pct(metric["fpr"]),number(metric["auroc"]),
                                   number(metric["average_precision"]),pct(metric["known_accuracy"]),
                                   interval(delta["recall"]["ci95"]),interval(delta["fpr"]["ci95"])])
            content += [PageBreak(),h(heading),note(f"Dataset SHA-256 {run['fingerprint']}"),
                        table(result_rows,[91,43,42,49,42,60,67,69]),Spacer(1,8),
                        note(f"Δ intervals show the paired difference in percentage points versus {escape(summary['comparison_reference'].upper())}. Known accuracy uses all known test windows."),
                        h("Per-class rates by calibration policy")]
            class_rows=[["Condition",*known.split(", "),holdout]]
            for bundle,item in run["metrics"].items():
                class_rows.append([bundle.upper(),*(pct(x["recall"] if x["label"]==holdout else x["fpr"]) for x in item["per_class"])])
            content += [table(class_rows,[114,87,87,87,87]),Spacer(1,8),
                        note("Known columns show observed rejection rates. The held-out class column shows unknown recall.")]
    def footer(canvas,doc):
        canvas.setStrokeColor(colors.HexColor("#dce3eb"))
        canvas.line(64,48,A4[0]-64,48)
        canvas.setFillColor(MUTED)
        canvas.setFont("Helvetica",8)
        canvas.drawString(64,34,"SpectraLab · frozen confirmatory study")
        canvas.drawRightString(A4[0]-64,34,str(doc.page))
    SimpleDocTemplate(str(path),pagesize=A4,leftMargin=64,rightMargin=64,topMargin=55,bottomMargin=62,
                      title="SpectraLab independent CPU evaluation").build(content,onFirstPage=footer,onLaterPages=footer)
