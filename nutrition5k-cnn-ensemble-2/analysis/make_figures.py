"""Fig. 3, Fig. 4, and Fig. 5 (efficiency) from the official-split predictions.
Usage: python make_figures.py ../predictions/official"""
import glob, os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Liberation Sans","DejaVu Sans"],
  "font.size":9,"axes.spines.top":False,"axes.spines.right":False})
T=["cal","mass","fat","carb","protein"]
HERE=os.path.dirname(os.path.abspath(__file__)); FIG=os.path.join(HERE,"..","figures")
src=sys.argv[1] if len(sys.argv)>1 else os.path.join(HERE,"..","predictions","official")
P=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(src,"*_rgbd_seed*.csv")))])
g=P.groupby(["seed","model","target"]).apply(lambda x:100*(x.y_pred-x.y_true).abs().mean()/x.y_true.mean(),include_groups=False).unstack()[T]
g["mean"]=g.mean(axis=1); seeds=[0,42,123]; tc=stats.t.ppf(.975,2)
print(g["mean"].unstack(0).round(2))
# ---- Fig 3
CF=[("resnet50","ResNet-50","s"),("densenet121","DenseNet-\n121","s"),("effnetb0","EfficientNet-\nB0","s"),
    ("pair_rn_eff_shared","Pair RN+Eff\n(shared)","p"),("ens3_uniform","Ens-3\nuniform","e"),("ens3_tw","Ens-3\ntarget-wise","e"),("ens3_shared","Ens-3\nshared","e")]
col={"s":"#7F8C99","p":"#5B84B8","e":"#1F4E79"}; mk={0:"o",42:"s",123:"^"}
fig,ax=plt.subplots(figsize=(7.6,4.0))
ref=np.mean([g.loc[(s,"resnet50"),"mean"] for s in seeds])
for i,(k,lab,grp) in enumerate(CF):
    v=np.array([g.loc[(s,k),"mean"] for s in seeds]); m=v.mean(); h=tc*v.std(ddof=1)/np.sqrt(3)
    ax.errorbar(i,m,yerr=h,fmt="D",color=col[grp],ms=7,capsize=5,lw=1.6,zorder=3)
    for s,val in zip(seeds,v): ax.scatter(i+0.22,val,marker=mk[s],facecolor="white",edgecolor=col[grp],s=22,zorder=4)
    ax.text(i-0.12,m,f"{m:.2f}",ha="right",va="center",fontsize=8.5)
ax.axhline(ref,color=col["s"],ls="--",lw=0.8,zorder=1)
ax.set_xticks(range(len(CF))); ax.set_xticklabels([c[1] for c in CF],fontsize=8.5)
ax.set_ylabel("Mean PMAE (%)"); ax.set_xlim(-0.6,len(CF)-0.4); ax.yaxis.grid(True,alpha=.3,zorder=0)
for s in seeds: ax.scatter([],[],marker=mk[s],facecolor="white",edgecolor="k",s=22,label=f"seed {s}")
ax.errorbar([],[],yerr=[],fmt="D",color="k",capsize=4,label="mean ± 95% CI")
ax.legend(frameon=False,fontsize=8,loc="upper right",ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(FIG,"Fig3.png"),dpi=600); plt.close(fig)
# ---- Fig 4
LAB={"cal":"Calories (kcal)","mass":"Mass (g)","fat":"Fat (g)","carb":"Carbohydrate (g)","protein":"Protein (g)"}
e=P[P.model=="ens3_shared"]; sc={0:"#4C72B0",42:"#DD8452",123:"#55A868"}
fig,axes=plt.subplots(1,5,figsize=(16,3.6))
for j,t in enumerate(T):
    ax=axes[j]; gg=e[e.target==t]; mx=max(gg.y_true.max(),gg.y_pred.max())*1.03
    for s in seeds:
        hh=gg[gg.seed==s]; ax.scatter(hh.y_true,hh.y_pred,s=7,alpha=.45,lw=0,marker=mk[s],color=sc[s],label=f"seed {s}")
    ax.plot([0,mx],[0,mx],"k--",lw=1); ax.set_xlim(0,mx); ax.set_ylim(0,mx); ax.set_aspect("equal")
    r2=1-((gg.y_true-gg.y_pred)**2).sum()/((gg.y_true-gg.y_true.mean())**2).sum(); pm=100*(gg.y_pred-gg.y_true).abs().mean()/gg.y_true.mean()
    ax.set_title(f"({'abcde'[j]}) {LAB[t]}\nR² = {r2:.3f} | PMAE = {pm:.1f}%",fontsize=9); ax.set_xlabel("Ground truth")
    if j==0: ax.set_ylabel("Predicted"); ax.legend(frameon=False,fontsize=7.5,markerscale=2)
fig.tight_layout(); fig.savefig(os.path.join(FIG,"Fig4.png"),dpi=600); plt.close(fig)
# ---- Fig 5: accuracy-efficiency trade-off (values of other methods from Table 10)
v=np.array([g.loc[(s,"ens3_shared"),"mean"] for s in seeds]); ours=v.mean(); hw=tc*v.std(ddof=1)/np.sqrt(3)
d=[("ACNet",129.61,72.10,24.2),("RDFNet",140.56,78.83,24.4),("RDFNet+CBAM",143.98,78.87,22.6),("RGB-D FusionNet",110.87,68.96,18.5),
   ("IMIR-Net",105.11,63.87,17.4),("Depth-Nutrition",106.83,17.05,16.74),("Z. Feng et al.",160.26,114.78,15.9),("Proposed",77.89,29.42,ours)]
off={"RDFNet":(8,2),"RDFNet+CBAM":(-30,-24),"ACNet":(-42,-4),"IMIR-Net":(6,-10),"RGB-D FusionNet":(6,4),"Depth-Nutrition":(8,-4),"Z. Feng et al.":(-75,6),"Proposed":(10,4)}
fig,ax=plt.subplots(figsize=(6.4,4.2))
for n,p_,f,pm in d:
    me=n=="Proposed"
    ax.scatter(f,pm,s=p_*4,color="#C44E52" if me else "#4C72B0",alpha=.75 if me else .5,edgecolor="k",lw=.8,zorder=3)
    ax.annotate(n,(f,pm),xytext=off[n],textcoords="offset points",fontsize=8.5,fontweight="bold" if me else "normal")
ax.errorbar(29.42,ours,yerr=hw,color="#C44E52",capsize=3,lw=1,zorder=4)
for p_ in (80,120,160): ax.scatter([],[],s=p_*4,color="#bbb",edgecolor="k",label=f"{p_}M params")
ax.legend(frameon=False,fontsize=8,loc="upper right",labelspacing=1.6,borderpad=1)
ax.set_xlabel("FLOPs (G)"); ax.set_ylabel("Mean PMAE (%), lower is better"); ax.set_xlim(0,130); ax.set_ylim(14,27); ax.grid(alpha=.3,zorder=0)
fig.tight_layout(); fig.savefig(os.path.join(FIG,"Fig5.png"),dpi=600); plt.close(fig)

