"""Render the main comparison from saved results."""
import json
import os
from pathlib import Path
from .run_rerank import OUT, METHODS, rr
os.environ.setdefault("MPLCONFIGDIR",str(OUT.parents[1]/".cache"/"matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.patches import Patch

def main():
    for name in ["/System/Library/Fonts/STHeiti Medium.ttc","/System/Library/Fonts/Supplemental/Arial Unicode.ttf"]:
        if Path(name).exists():
            fontManager.addfont(name)
            plt.rcParams["font.family"]=FontProperties(fname=name).get_name()
            break
    else:
        plt.rcParams["font.family"]=["Microsoft YaHei","Noto Sans CJK SC","DejaVu Sans"]
    d=json.loads((OUT/"metrics.json").read_text())["splits"]["holdout"]
    ink,mid,blue,green,orange,gray="#152F42","#465D70","#5378A8","#04776D","#C5552B","#97ABBE"
    methods=(*METHODS,rr.TIME,rr.CONTEXT,rr.ADDITIVE,rr.OURS)
    names=["BM25","Dense","Recency","Dense + Time","Dense + Context","上下文 + 全局时间","上下文内时间重排"]
    plt.rcParams.update({"text.color":ink,"xtick.color":mid,"ytick.color":ink,"font.size":12})
    fig=plt.figure(figsize=(13,6.5),facecolor="white")
    fig.text(.035,.91,"上下文与时间重排序   /   首位命中与错误类型",size=21)
    fig.text(.035,.842,"CUPID 留出集    ·    202 名用户    ·    每条请求从 8 段历史中检索",size=13,color=mid)
    a=fig.add_axes([.19,.16,.323,.50])
    b=fig.add_axes([.56,.16,.399,.50])
    fig.text(.19,.752,"总体 Hit@1",size=15)
    fig.text(.19,.693,"606 条请求，首位为当前偏好的比例",size=11,color=mid)
    fig.text(.56,.752,"偏好变化组的首位结果",size=15)
    b.legend(handles=[Patch(color=c,label=t) for t,c in zip(["当前偏好","过时偏好","其他场景"],[green,orange,gray])],
             ncol=3,loc="lower left",bbox_to_anchor=(-.025,1.005),frameon=False,
             columnspacing=1.7,handlelength=1,handletextpad=.5,fontsize=11)
    for ax in (a,b):
        ax.set_ylim(-.5,6.5)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=9)
        ax.tick_params(axis="x",labelsize=10)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#E1E9EE")
        ax.axhspan(-.48,.48,color="#E8F5F2",zorder=-2)
        ax.axhline(3.5,color="#CCD8DF",linewidth=.9)
    a.set_xlim(0,110)
    a.set_xticks([0,25,50,75,100],["0","25","50","75","100%"])
    a.set_yticks(range(6,-1,-1),names)
    b.set_xlim(0,201)
    b.set_xticks([0,50,100,150,201])
    b.set_yticks([])
    for j,m in enumerate(methods):
        y=6-j
        val=d[m]["overall"]["hit1"]*100
        a.barh(y,val,height=.55,color=green if m==rr.OURS else blue)
        a.text(val+1.4,y,f"{val:.2f}%",va="center",fontsize=11)
        counts=d[m]["changing_top1"]
        x=0
        tiny=0
        for key,c in zip(["match","different_preference","other_context"],[green,orange,gray]):
            n=counts.get(key,0)
            b.barh(y,n,left=x,height=.55,color=c)
            if n>=12:
                b.text(x+n/2,y,str(n),color=ink if c==gray else "white",va="center",ha="center")
            elif n>0:
                b.text(203,y,str(n),color=mid,fontsize=10,va="center")
            x+=n
    fig.text(.036,.045,"右图数字为请求数。偏好变化组排除 1 条无明确新旧冲突的样本，剩余 201 条。两种上下文与时间组合都包含 Dense。",color=mid,fontsize=11)
    fig.savefig(OUT/"comparison.png",dpi=180)
    plt.close(fig)
if __name__=="__main__":
    main()
