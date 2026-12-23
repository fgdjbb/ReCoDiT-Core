"""Draw the two quantitative comparisons in Figure 6 from the numerical release."""
import csv,sys
from fractions import Fraction
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np

root=Path(__file__).resolve().parents[1]/'results/fitted'
def read(name):
    with (root/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def main():
    panels=['3408-P','3408-F','7373-P','7373-F']
    width={(r['case'],r['method']):float(Fraction(r['U_R'])-Fraction(r['L_R'])) for r in read('EV2_HISTORICAL_HYBRID_RESULTS.csv') if r['target']=='D'}
    b={r['method']:r for r in read('J12_2_CONTRAST_RESULTS.csv') if r['case']=='B4' and r['target']=='CZ'}
    methods=['Exact-local','Hybrid','Full']
    assert all(width[p,'Hybrid']<width[p,'Full'] for p in panels[:3])
    assert round(width[panels[-1],'Hybrid']-width[panels[-1],'Full'],5)==.04398
    assert float(b['M0']['hi'])>0 and float(b['M3']['hi'])<0
    fig,(a,c)=plt.subplots(1,2,figsize=(9,3.3),layout='constrained')
    x=np.arange(4)
    for i,label in enumerate(methods):
        a.bar(x+.25*(i-1),[width[p,label] for p in panels],.23,label=label,color=['#bbc9d3','#376a86','#19344c'][i])
    for i,p in enumerate(panels):
        a.text(i,width[p,'Exact-local']+.01,f"{100*(1-width[p,'Full']/width[p,'Exact-local']):.1f}%",ha='center',fontsize=8)
    a.set(xticks=x,xticklabels=panels,ylabel='Width of D (AP points)',ylim=(0,.39),title='(a) Interval widths on nuImages')
    a.legend(frameon=False,ncols=3,fontsize=8,loc='lower center',bbox_to_anchor=(.5,-.25))
    for i,(label,key) in enumerate(zip(['Exact-local','Fast-G','Full','Replay'],['M0','Fast-G','M3','M3'])):
        values=[float(b[key][('ref_' if i==3 else '')+k]) for k in ['lo','hi']]
        c.plot(values,[i,i],'-D' if i==3 else '-o',mfc='#19344c' if i==3 else 'white',color='#19344c')
    c.axvline(0,ls=':',color='black')
    c.set(yticks=range(4),yticklabels=['Exact-local','Fast-G','Full','Replay'],xlabel='AP points',ylim=(3.5,-.5),title=r'(b) B4 bounds and replay for $C_Z$')
    for ax in (a,c):ax.spines[['top','right']].set_visible(False)
    fig.savefig(sys.argv[1],metadata={'Title':'ReCoDiT numerical reconstruction of Figure 6','Creator':'ReCoDiT contributors'})
if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions')
    main()
