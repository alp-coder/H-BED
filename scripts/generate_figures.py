"""Generate publication figures from the archived numerical tables.
Figure 1 is separately generated directly from ../framework.tex using TikZ. All plotted numbers
come from data/*.csv, without interpolation except the explicitly linear line-cost curves.
Run via python run_pipeline.py reproduce to keep archived results immutable.
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
import argparse
_p=argparse.ArgumentParser(description='Render the six numerical publication figures from archived results')
_p.add_argument('--data',type=Path,required=True);_p.add_argument('--out',type=Path,required=True)
_a=_p.parse_args();D=_a.data.resolve();F=_a.out.resolve()
if F.exists(): raise SystemExit('Output folder already exists; choose a fresh output directory.')
if 'published' in F.parts: raise SystemExit('Published archive may not be overwritten.')
F.mkdir(parents=True)
r=lambda n:pd.read_csv(D/f'{n}.csv')
b=r('baseline_architecture_summary')
h=r('hbed_summary')
p=r('electricity_price_comparison')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'axes.labelsize':11,'axes.titlesize':11.5,'figure.dpi':150,'savefig.facecolor':'white','axes.facecolor':'white','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9aa9b2','axes.linewidth':.75,'axes.axisbelow':True,'legend.frameon':False,'pdf.fonttype':42,'ps.fonttype':42,'mathtext.default':'regular'})
def save(fig,name):
 fig.savefig(F/(name+'.pdf'),bbox_inches='tight',pad_inches=.1)
 fig.savefig(F/(name+'.png'),dpi=400,bbox_inches='tight',pad_inches=.10);plt.close(fig)
def grid(ax,axis='y'): ax.grid(axis=axis,color='#dbe4e9',lw=.7,alpha=.85)
navy='#334e68'; blue='#256d9a'; teal='#3c9a9a'; orange='#c77936'; green='#438654'; red='#ba626d'; gray='#8b9ba6'
colors=['#377ca9','#398e92','#c28a38','#a65063']
names=['Grid','Grid+PV','PV+BESS','PV+WT+BESS','PV+BESS+DG','PV+WT+BESS+DG']
codes=['$G_1$','$G_2$','$O_1$','$O_2$','$O_3$','$O_4$']
# Figure 2: cost–emissions map and service panel, no background regions.
fig,(ax,ay)=plt.subplots(1,2,figsize=(11.1,4.8),gridspec_kw={'width_ratios':[1.27,1]})
markers=['o','D','o','o','o','D']
pointcols=[blue,blue,gray,teal,orange,green]
positions=[(1200,16.2),(1000,6.8),(120,37.5),(90,20.0),(450,18.0),(350,8.0)]
for i,row in enumerate(b.itertuples()):
 xx=row.co2_kg/1000; yy=row.lcoh_usd_per_kg
 ax.scatter(xx,yy,s=70,marker=markers[i],color=pointcols[i],zorder=5)
 label=names[i]+(' (infeasible)' if not row.feasible else '')
 ax.annotate(label,(xx,yy),xytext=positions[i],textcoords='data',fontsize=9.5,weight='bold' if i in (1,5) else 'normal',ha='left',va='center',arrowprops=dict(arrowstyle='-',lw=.7,color=pointcols[i]),color=navy)
ax.set(xlabel='Operational CO$_2$ emissions (t/yr)',ylabel=r'LCOH (\$/kg H$_2$)',xlim=(-70,1700),ylim=(5,43),title='(a) Economic and environmental trade-off')
grid(ax)
vals=b.unmet_h2_fraction*100
bars=ay.barh(np.arange(6),vals,color=pointcols,edgecolor='white',height=.62)
if not b.feasible.iloc[2]:
 bars[2].set_facecolor('#e3e7e9');bars[2].set_edgecolor(gray);bars[2].set_hatch('//')
ay.set_yticks(range(6),[f'{c}  {n}' for c,n in zip(codes,names)],fontsize=9.0);ay.invert_yaxis()
for i,(v,l) in enumerate(zip(vals,b.loss_of_hydrogen_supply_hours)):
 ay.text(v+.0012,i,f'{v:.3f}%  |  {int(l)} h',va='center',fontsize=9,color=navy)
ay.set(xlabel='Unmet hydrogen mass (%)',xlim=(0,.14),title='(b) Hydrogen supply reliability')
grid(ay,'x');fig.subplots_adjust(wspace=.49,left=.08,right=.98,top=.88,bottom=.17)
save(fig,'architecture_tradeoff_map')
# Figure 3: original horizontal cost decomposition with current labels and hatch.
fig,ax=plt.subplots(figsize=(10.2,4.65)); y=np.arange(6); cumulative=np.zeros(6)
for field,label,col in [('annualized_capex_usd','EAC-based CAPEX',navy),('annual_energy_cost_usd','Electricity / fuel',red),('annual_oandm_usd','O&M + water',teal)]:
 vals=b[field].to_numpy()/1000; bars=ax.barh(y,vals,left=cumulative,height=.62,color=col,edgecolor='white',label=label)
 if not b.feasible.iloc[2]:bars[2].set_hatch('//');bars[2].set_edgecolor('#dae1e4')
 cumulative+=vals
assert np.allclose(cumulative,b.real_annual_cost_usd.to_numpy()/1000)
for i,v in enumerate(cumulative):
 ax.text(v+30,i,f'{v:,.1f} k\\$/yr | {b.lcoh_usd_per_kg.iloc[i]:.2f} \\$/kg'+('  (infeasible)' if not b.feasible.iloc[i] else ''),ha='left',va='center',fontsize=9.5,color=navy)
ax.set_yticks(y,[f'{n} ({c})' for n,c in zip(names,codes)]);ax.invert_yaxis()
ax.legend(loc='lower center',bbox_to_anchor=(.5,1.015),ncol=3,fontsize=9.5)
ax.set(xlabel='Real annual system cost (k\\$/yr)',xlim=(0,2850));grid(ax,'x')
fig.tight_layout();save(fig,'cost_structure_by_architecture')
# Figure 4: no shading. Distinguish assessed and extrapolated with line styles and labeled thresholds.
g=h[h.group=='baseline'].sort_values('gecc_usd_per_km').reset_index(drop=True)
fig,(ax,ay)=plt.subplots(1,2,figsize=(10.8,4.6),gridspec_kw={'width_ratios':[2.35,1]})
for i,row in enumerate(g.itertuples()):
 c=colors[i]; d=np.arange(0,101)
 ax.plot(d,(row.grid_cost_zero_usd+row.slope_usd_per_km_year*d)/1000,lw=1.9,color=c,label=f'{row.gecc_usd_per_km/1000:.0f} k\\$/km')
 d=np.arange(100,301); ax.plot(d,(row.grid_cost_zero_usd+row.slope_usd_per_km_year*d)/1000,lw=1.6,color=c,ls='--')
 x,y=row.hbed_km,row.offgrid_cost_usd/1000
 ax.scatter(x,y,s=42,fc='white',ec=c,lw=1.6,zorder=6);ax.vlines(x,510,y,ls=':',lw=.75,color=c)
 ax.annotate(f'{x:.2f} km'+('*' if x>100 else ''),(x,y),xytext=(0,[16,-24,16,-24][i]),textcoords='offset points',ha='center',va='center',fontsize=9.0,weight='bold',color=c,bbox=dict(facecolor='white',edgecolor='none',pad=1.0))
ax.axhline(g.offgrid_cost_usd.iloc[0]/1000,color='#49585e',ls='-.',lw=1.25,label='Off-grid reference')
ax.axvline(100,color='#8a959c',lw=.9,ls=':')
ax.text(50,1710,'Assessed distance',ha='center',fontsize=9.5,color='#49585e')
ax.text(202,1710,'Conditional extrapolation',ha='center',fontsize=9.5,color='#49585e')
ax.set(xlim=(0,310),ylim=(510,1760),xlabel='Grid-extension distance (km)',ylabel='Real annual cost (k\\$/yr)',title='(a) Cost parity')
ax.legend(loc='upper left',bbox_to_anchor=(.015,.89),fontsize=8.6,ncol=2);grid(ax)
bars=ay.barh(np.arange(4),g.hbed_km,color=colors,height=.60);ay.set_yticks(np.arange(4),[f'{q/1000:g} k\\$/km' for q in g.gecc_usd_per_km]);ay.invert_yaxis()
for i,(bar,v) in enumerate(zip(bars,g.hbed_km)):
 if v>100:bar.set_hatch('//');bar.set_edgecolor('white')
 ay.text(v+6,i,f'{v:.2f}'+('*' if v>100 else ''),va='center',fontsize=9.6,color=navy,weight='bold')
ay.axvline(100,color=gray,ls=':',lw=.9);ay.set(xlim=(0,235),xlabel='H-BED (km)',title='(b) GECC thresholds');grid(ay,'x')
ay.text(.02,-.24,'* Conditional extrapolation',transform=ay.transAxes,fontsize=9,color='#49585e')
fig.subplots_adjust(wspace=.35,right=.98,left=.10,top=.90,bottom=.20);save(fig,'HBED_decision_nomogram')
# Figure 5: decision heatmap + sampled critical-price bracket.
gecc=list(g.gecc_usd_per_km); price=[.15,.20,.21,.22,.35,.45];hp=h[h.group=='price'].copy();hp['price']=hp.condition.str.replace('PRICE_','',regex=False).astype(float)
mat=np.empty((4,len(price)+1));mat[:,0]=g.hbed_km
for i,x in enumerate(gecc):
 for j,v in enumerate(price):mat[i,j+1]=hp.loc[(hp.gecc_usd_per_km==x)&np.isclose(hp.price,v),'hbed_km'].iloc[0]
fig,(ax,ay)=plt.subplots(1,2,figsize=(11.1,4.0),gridspec_kw={'width_ratios':[1.6,1]})
cmap=LinearSegmentedColormap.from_list('decision',['#f2f5f5','#aacbd6','#4d8aae','#2c5e8b'])
im=ax.imshow(mat,aspect='auto',cmap=cmap,vmin=0,vmax=200)
for i in range(4):
 for j in range(len(price)+1):
  v=mat[i,j];label=f'{v:.1f}' if v>=10 else f'{v:.2f}'
  if v>100:label+='*'
  if np.isclose(v,0):label='0'
  ax.text(j,i,label,ha='center',va='center',fontsize=9.7,fontweight='bold',color='white' if v>110 else '#203f51')
ax.set_xticks(range(len(price)+1),['TOU']+[f'{v:.2f}' for v in price]);ax.set_yticks(range(4),[f'{x/1000:g}' for x in gecc])
ax.set(xlabel='Electricity price (\\$/kWh)',ylabel='GECC (k\\$/km)',title='(a) H-BED decision map')
ax.set_xticks(np.arange(-.5,mat.shape[1],1),minor=True);ax.set_yticks(np.arange(-.5,4,1),minor=True);ax.grid(which='minor',color='white',lw=1.5);ax.tick_params(which='minor',bottom=False,left=False)
cbar=fig.colorbar(im,ax=ax,fraction=.043,pad=.025);cbar.set_label('H-BED (km)')
ax.text(0,-.25,'* Conditional extrapolation; 0: off-grid competitive at zero distance',transform=ax.transAxes,fontsize=8.9,color='#49585e')
k=p[p.price_usd_per_kwh.between(.20,.23)].sort_values('price_usd_per_kwh')
ay.plot(k.price_usd_per_kwh,k.gap_grid_minus_offgrid/1000,'o--',color=navy,lw=1.25,ms=5)
ay.axhline(0,ls=':',color=gray,lw=1.2)
for v,c in [(.21,blue),(.22,orange)]:ay.axvline(v,color=c,ls='--',lw=1.2)
ay.annotate('0.21–0.22',xy=(.2165,0),xytext=(.201,15),arrowprops=dict(arrowstyle='->',lw=1,color=navy),fontsize=9.2,color=navy,weight='bold')
ay.set(xlabel='Flat grid price (\\$/kWh)',ylabel='Grid minus off-grid cost (k\\$/yr)',title='(b) Near-parity cost gap');grid(ay)
fig.subplots_adjust(wspace=.35,left=.08,right=.98,top=.89,bottom=.22);save(fig,'HBED_sensitivity_decision_map')
# Figure 6: original comparison styling with explicit absolute LCOH and delta.
fig,ax=plt.subplots(figsize=(9.9,4.2));k=h[(h.gecc_usd_per_km==40000)&h.group.isin(['technology','baseline'])].set_index('condition')
sc=['BASE','ELZ_MINUS20','ELZ_MINUS40','PV_MINUS20','BESS_MINUS20','FUTURE_COMBINED']; labels=['Base','Electrolyzer −20%','Electrolyzer −40%','PV −20%','BESS −20%','Future combined']
v=k.loc[sc,'hbed_km'];ll=k.loc[sc,'offgrid_lcoh'];cols=[gray,'#8974b4','#8974b4','#d1a142',teal,green]
ax.barh(labels,v,color=cols,height=.65);ax.invert_yaxis()
ax.axvline(v.iloc[0],ls='--',color=navy,lw=1.3)
for i,(x,cost) in enumerate(zip(v,ll)):
 delta=x-v.iloc[0];delta=0.0 if abs(delta)<.005 else delta;msg=f'{x:.2f} km | LCOH {cost:.2f} \\$/kg'
 if i:msg+=f' | Δ {delta:.2f} km' if delta==0 else f' | Δ {delta:+.2f} km'
 ax.text(x+.7,i,msg,va='center',fontsize=9.3,color=navy)
ax.set(xlabel='H-BED at 40 k\\$/km GECC (km)',xlim=(0,90));grid(ax,'x')
ax.text(v.iloc[0]+.65,-.53,'Reference H-BED',fontsize=9.2,color=navy,weight='bold')
fig.tight_layout();save(fig,'technology_cost_HBED_shift')
# Figure 7: seeded convergence and explicit initial reference.
cv=r('baseline_refinement_convergence')
fig,axs=plt.subplots(1,2,figsize=(10,3.7))
for ax,arch,title in zip(axs,[b.architecture.iloc[1],b.architecture.iloc[5]],['(a) Grid+PV ($G_2$)','(b) PV+WT+BESS+DG ($O_4$)']):
 for (alg,seed),q in cv[cv.architecture==arch].groupby(['algorithm','seed']):
  q=q.sort_values('evaluations');v=q.best_real_cost_usd.iloc[0]-q.best_real_cost_usd
  ax.plot(q.evaluations,v,label=f'{alg.upper()} {seed}',lw=1.25,ls='--' if alg=='de' else '-')
 ax.set(xlabel='Objective evaluations',ylabel='Cost reduction from initial best (\\$/yr)',title=title);grid(ax);ax.legend(fontsize=7.5,ncol=2)
fig.tight_layout();save(fig,'optimizer_convergence')
