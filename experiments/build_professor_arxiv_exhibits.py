"""Build both two-panel figures and TeX tables from saved, verified outputs."""
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from verify_professor_arxiv_43 import audit,ROOT,io

OUT = ROOT/'results/metrics/professor_model/arxiv_43'
PAPER = ROOT/'reports/professor_model/arxiv_20261128'
NAMES = ['OLS','OLS + penalty','Boosting']
COLORS = ['#38596d','#8b2549']

def build():
    audit(OUT)
    tables = PAPER/'tables'
    tables.mkdir(exist_ok=True)
    for name in ('portfolio','groups','risk_diagnostics','penalty_comparisons','calibration','population','ml_grid'):
        shutil.copyfile(OUT/(name+'.csv'),tables/(name+'.csv'))
    group = pd.read_csv(tables/'groups.csv').set_index(['scenario_id','method_id','B'])
    port = pd.read_csv(tables/'portfolio.csv').set_index(['scenario_id','method_id'])
    rows, group_rows = [], []
    for i,s in enumerate(io.SCENARIOS,1):
        for m,label in zip(io.METHODS,NAMES):
            r=port.loc[(s,m)]
            base=port.loc[(s,'ols_control'),'true_expected_portfolio_profit_USD']
            p=r.true_expected_portfolio_profit_USD
            values=[str(i),label,f'{r.number_approved:,.0f}',f'{p/1e6:,.2f}',f'{(p-base)/1e6:+,.2f}' if m!='ols_control' else '---', f'{100*(p/base-1):+.2f}' if m!='ols_control' else '---',f'{100*r.capital_utilization:.2f}']
            rows.append(' & '.join(values)+r' \\')
            a,b=[group.loc[(s,m,j)] for j in (0,1)]
            group_rows.append(' & '.join([str(i),label,f'{a.number_approved:,.0f}',f'{100*a.approval_rate:.2f}',f'{b.number_approved:,.0f}',f'{100*b.approval_rate:.2f}',f'{r.approval_gap_pp:+.2f}'])+r' \\')
        if i==1:
            rows.append(r'\addlinespace')
            group_rows.append(r'\addlinespace')
    for filename,lines in [('portfolio_rows',rows),('approval_rows',group_rows)]:
        (PAPER/(filename+'.tex')).write_text('\n'.join(lines)+'\n')
    plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    for outcome,unit,scale,top in [('approval_rate','Approved within group (%)',100,42),('true_expected_portfolio_profit_USD','Funded-loan profit ($ millions)',1e-6,2300)]:
        fig,axs=plt.subplots(1,2,figsize=(8.5,3.0),sharey=True)
        for i,(ax,s) in enumerate(zip(axs,io.SCENARIOS)):
            ax.set_title(['1. Equal risk distributions','2. Systemic risk difference'][i],loc='left',fontsize=12,fontweight='bold',pad=9)
            for b,label in enumerate(['Majority','Minority']):
                y=np.array([group.loc[(s,m,b),outcome]*scale for m in io.METHODS])
                bars=ax.bar(np.arange(3)+(b-.5)*.33,y,.32,color=COLORS[b],label=label,zorder=2)
                ax.bar_label(bars,labels=[f'{v:.1f}' if scale==100 else f'{v:,.0f}' for v in y],fontsize=8,padding=3)
            ax.set_ylim(0,top)
            ax.set_xticks(range(3),['OLS','OLS + penalty','Boosting'])
            ax.tick_params(axis='both',length=0,pad=4)
            ax.yaxis.grid(True,color='#d8dce0',lw=.6)
            ax.spines[['left','bottom']].set_color('#a2a8ac')
        axs[0].set_ylabel(unit)
        fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
        fig.subplots_adjust(left=.095,right=.99,top=.86,bottom=.24,wspace=.13)
        fig.savefig(PAPER/(('approvals' if scale==100 else 'profit')+'.pdf'),metadata={'CreationDate':None})
        plt.close(fig)

if __name__=='__main__':
    build()
