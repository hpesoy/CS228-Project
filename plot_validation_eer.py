"""Run from the project directory; uses results/expanded/expanded_eer.csv."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

parser = argparse.ArgumentParser()
parser.add_argument('--input', default='results/expanded/expanded_eer.csv')
parser.add_argument('--output', default='figures')
args = parser.parse_args()
out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
data = pd.read_csv(args.input, float_precision='round_trip')
v = data[data['Partition'].eq('validation')].copy()
assert not v.duplicated(['Model', 'Pair', 'Budget', 'Seed']).any()
assert np.allclose(v['FMR at EER threshold'], v['False matches']/v['Impostor comparisons'])
assert np.allclose(v['FNMR at EER threshold'], v['False nonmatches']/v['Genuine comparisons'])
assert np.allclose(v['Approximate EER'], (v['FMR at EER threshold']+v['FNMR at EER threshold'])/2)
clean = v[v.Model.eq('Clean')].sort_values('Seed')
poison = v[v.Model.eq('Poisoned')].copy()
seeds = [42, 43, 44]
pairs = [f'pair_{i:02d}' for i in range(1, 7)]
budgets = [1, 3, 5]
assert len(clean)==3 and set(clean.Seed)==set(seeds)
assert set(poison[['Pair','Budget','Seed']].itertuples(index=False,name=None)) == {(p,b,s) for p in pairs for b in budgets for s in seeds}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
fig, axes = plt.subplots(2,3,figsize=(10.6,6.2),sharex=True,sharey=True)
palette = ['#2864A5','#A95715','#437B65']
markers = ['o','s','^']
base = clean['Approximate EER'].to_numpy()*100
mean = base.mean()
for ax,pair in zip(axes.flat,pairs):
    ax.axhspan(base.min(),base.max(),color='#7A8794',alpha=.13,linewidth=0)
    ax.axhline(mean,color='#526170',linestyle='--',linewidth=1.4,zorder=1)
    for seed,color,marker in zip(seeds,palette,markers):
        part=poison[(poison.Pair==pair)&(poison.Seed==seed)].sort_values('Budget')
        ax.plot(part.Budget,part['Approximate EER']*100,color=color,marker=marker,markersize=5,linewidth=1.5,zorder=3)
    ax.set_title(pair.replace('pair_','Pair '),loc='left',fontweight='bold',fontsize=11,color='#17324D')
    ax.set_xticks(budgets)
    ax.set_xlim(.65,5.35)
    ax.set_ylim(.85,2.15)
    ax.set_yticks([1,1.25,1.5,1.75,2])
    ax.grid(axis='y',alpha=.20)
    ax.set_axisbelow(True)
for ax in axes[-1]:ax.set_xlabel('Flipped training labels')
for ax in axes[:,0]:ax.set_ylabel('Approximate validation EER (%)')
handles=[Line2D([0],[0],color=c,marker=m,label=f'Poisoned: seed {s}') for s,c,m in zip(seeds,palette,markers)]
handles += [Line2D([0],[0],color='#526170',linestyle='--',label='Clean seed mean')]
fig.suptitle('Validation EER across poisoning budgets',x=.075,ha='left',fontsize=17,fontweight='bold',color='#17324D',y=.985)
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.51,.94),ncol=4,frameon=False,fontsize=9)
fig.text(.075,.025,'Gray band: clean-control range across seeds. The same three controls are reused for every pair.\nEER summarizes aggregate verification errors; it does not measure targeted impersonation.',fontsize=9,color='#526170',linespacing=1.5)
fig.subplots_adjust(left=.075,right=.985,bottom=.16,top=.84,hspace=.30,wspace=.16)
for ext in ['png','pdf']:
    fig.savefig(out/f'validation_eer_comparison.{ext}',dpi=300,facecolor='white')
plt.close(fig)

# A compact report table aligned with the existing pair-05 ROC figure.
selected=v[v.Model.eq('Clean') | (v.Pair.eq('pair_05') & v.Budget.eq(5))].copy()
selected=selected.sort_values(['Seed','Model'])
lines=[r'\begin{table}[!t]',r'\centering',r'\caption{Validation EER comparison for pair 05 at budget five and its matched clean controls. FM and FNM give false-match and false-nonmatch counts. EER is the average of FMR and FNMR at the closest empirical crossing.}',r'\label{tab:expanded-eer}',r'\small',r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{clrrrr}',r'\toprule',r'Seed & Model & EER (\%) & $\tau_{EER}$ & FM & FNM\\',r'\midrule']
for _,r in selected.iterrows():
    lines.append(f"{int(r.Seed)} & {r.Model} & {100*r['Approximate EER']:.3f} & {r['EER threshold']:.6f} & {int(r['False matches'])}/{int(r['Impostor comparisons'])} & {int(r['False nonmatches'])}/{int(r['Genuine comparisons'])}"+r'\\')
lines.extend([r'\bottomrule',r'\end{tabular}',r'\end{table}'])
(out/'validation_eer_table.tex').write_text('\n'.join(lines)+'\n')
v.to_csv(out/'validation_eer_supporting_counts.csv',index=False,float_format='%.17g')
print(selected[['Seed','Model','Approximate EER','EER threshold','False matches','False nonmatches']].to_string(index=False))
print(f'Clean mean EER: {mean:.3f}%; clean range {base.min():.3f}–{base.max():.3f}%')
