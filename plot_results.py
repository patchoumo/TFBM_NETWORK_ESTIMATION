"""Optional supplementary figures from Appendix B. Run from the project root."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

out = Path("supplementary")
out.mkdir(exist_ok=True)
data = pd.read_csv("appendixB.csv")
for model in ["I", "II"]:
    fig, axes = plt.subplots(3,4,figsize=(13,8),sharey="row",sharex=True)
    fig.subplots_adjust(top=.82,left=.085,right=.98,bottom=.14,hspace=.2,wspace=.1)
    fig.text(.045,.935,f"TFBM-{model}   |   Estimation error by H and λ",size=20,weight="bold",color="#16304b")
    fig.text(.045,.89,"Each point shows the RMSE on common paths for one parameter pair. Lower values indicate smaller errors.",size=11)
    for i,(param,label) in enumerate([("H","H"),("lam","λ"),("loglam","log λ")]):
        for j,h in enumerate([.15,.35,.65,.85]):
            ax=axes[i,j]
            part=data[(data.type==model)&(data.H==h)&(data.parameter==param)]
            for method,name,c,marker in [("nn","NN","#007774","o"),("mle","MLE","#db602e","s"),("dwhittle","dWhittle","#54428c","^")]:
                d=part[part.method==method].sort_values("lam")
                ax.plot(range(len(d)),d.rmse,label=name,color=c,marker=marker,markersize=5,lw=1.6,markerfacecolor="white")
            ax.set_xticks(range(len(d)),[f"{v:g}" for v in d.lam],fontsize=8)
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.grid(axis="y",color="#dee5eb")
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0,pad=5)
            if i==0: ax.set_title(f"H = {h}",weight="bold")
            if j==0: ax.set_ylabel(f"{label} RMSE")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.98,.98),ncol=3,frameon=False)
    fig.text(.5,.075,"True λ  (equally spaced categories)",ha="center")
    fig.text(.045,.025,"Supplementary analysis   •   Appendix B   •   "+("5,000" if model=="I" else "1,000")+" paths per cell   •   NN seed 1234",color="#496279")
    for ext in ("pdf","png"):
        fig.savefig(out/f"TFBM_{model}_RMSE.{ext}",dpi=180)
    plt.close(fig)
