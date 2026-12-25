"""Generate an editable-by-code figure from the evaluated holdout split."""
import os
import json
from pathlib import Path
from .run_baselines import OUT, METHODS, SCENES
os.environ.setdefault("MPLCONFIGDIR",str(OUT.parents[1]/".cache"/"matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties,fontManager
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
    ink="#142D43"
    plt.rcParams.update({"font.size":12,"text.color":ink,"xtick.color":ink,"ytick.color":ink})
    fig=plt.figure(figsize=(13,6.2),facecolor="white")
    fig.text(.035,.91,"CUPID   /   首位命中率与偏好变化时的错误类型",size=22)
    fig.text(.035,.845,"留出集 606 条请求   ·   每条请求在 8 段历史会话中排序",color="#476071",size=13)
    left=fig.add_axes([.106,.174,.36,.45])
    right=fig.add_axes([.616,.174,.35,.45])
    teal,blue,gray,red="#067970","#4569B1","#94A8B9","#C55B31"
    for ax in [left,right]:
        ax.set_xlim(0,100)
        ax.set_xticks([0,25,50,75,100],["0","25","50","75","100%"])
        ax.tick_params(length=0,pad=8)
        ax.tick_params(axis="x",labelsize=10,colors="#637C8D")
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#E1E8EC")
    def legend(ax,labels,colors):
        ax.legend(handles=[Patch(color=c,label=t) for t,c in zip(labels,colors)],
                  ncol=3,loc="lower left",bbox_to_anchor=(-.024,1.012),
                  frameon=False,columnspacing=1.3,handlelength=1,handletextpad=.5,fontsize=11)
    fig.text(.036,.726,"各场景的 Hit@1",size=16)
    fig.text(.548,.726,"偏好变化时，第一条记忆属于哪一类？",size=16)
    legend(left,METHODS,[blue,teal,gray])
    legend(right,["当前偏好","旧偏好","其他场景"],[teal,red,gray])
    left.set_yticks([2,1,0],["偏好一致","相近场景\n偏好相反","偏好变化"])
    left.set_ylim(-.48,2.48)
    right.set_yticks([2,1,0],METHODS)
    right.set_ylim(-.48,2.48)
    for j,m in enumerate(METHODS):
        color=[blue,teal,gray][j]
        for i,s in enumerate(SCENES):
            value=d[m][s]["hit1"]*100
            y=2-i+.238*(1-j)
            left.barh(y,value,height=.196,color=color)
            left.text(value+1.5,y,f"{value:.1f}%",va="center",size=10)
        counts=d[m]["changing_top1"]
        x=0
        for key,c in zip(["match","different_preference","other_context"],[teal,red,gray]):
            n=counts.get(key,0)
            w=n/sum(counts.values())*100
            if n:
                right.barh(2-j,w,height=.52,left=x,color=c)
                right.text(x+w/2,2-j,str(n),ha="center",va="center",
                       color=ink if c==gray else "white",size=11 if w>5 else 9)
                x+=w
    fig.text(.036,.044,"各场景 202 条请求，显示首位命中的百分比。",size=11,color="#476071")
    fig.text(.548,.044,"数字为请求数。排除 1 条没有明确新旧冲突的样本，共 201 条。",size=11,color="#476071")
    fig.savefig(OUT/"comparison.png",dpi=160)
    plt.close(fig)

if __name__=="__main__":
    main()
