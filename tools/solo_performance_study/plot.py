"""Plot the measured mouth-corner trajectories after the normal-speed review."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from tools.solo_performance_study.analyze import signals
from tools.solo_performance_study.tracking import WORK, REPORT, read


def draw():
    from matplotlib import font_manager
    font=Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    conditions={'reference':('真人原片','#222b32'),'direct':('真人视频估计驱动','#00816a'),
                'generated':('当前声音驱动','#bf5528'),'range':('保留模型时机，匹配幅度分布','#ba5d1e'),
                'timed':('采用真人嘴角时机，同幅度分布','#2165a0')}
    values={}
    for key in conditions:
        v=signals(WORK/read(WORK/('scan-'+key+'.json'))['tracking'])['corner_height']
        values[key]=v-np.median(v)
    t=np.arange(len(v))/30
    fig, axes=plt.subplots(2,1,figsize=(10,6.5),sharex=True,sharey=True,layout='constrained')
    for ax,title,keys in zip(axes,['同一段原声，两种驱动','只替换左右嘴角控制'],[
            ('reference','direct','generated'),('reference','range','timed')]):
        for k in keys:
            label,color=conditions[k]
            ax.plot(t,values[k],color=color,lw=1.55 if k=='reference' else 1.7,label=label,
                    alpha=.85 if k=='reference' else .96)
        ax.set_title(title,loc='left',fontsize=13,fontweight='bold')
        ax.set_ylabel('嘴角高度变化 / 眼间距')
        ax.set_xlim(0,len(v)/30)
        ax.grid(axis='y',color='#d7dcdd',lw=.6)
        ax.legend(loc='upper left',ncol=3,frameon=False,fontsize=9)
    lo=min(v.min() for v in values.values())
    hi=max(v.max() for v in values.values())
    axes[0].set_ylim(lo-.012,hi+.035)
    axes[1].set_xlabel('独白播放时间（秒）')
    fig.savefig(REPORT/'嘴角逐帧曲线.png',dpi=155,bbox_inches='tight',facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    draw()
