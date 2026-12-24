"""Run from repository root. Recompute estimates and uncertainty from raw fits."""
import numpy as np, pandas as pd
from pathlib import Path
cells=[]; times=[]; means=[]; paired=[]
methods=['nn','mle','dwhittle']
for t,n,folders in [('I',5000,['paired_tfbm1']),('II',1000,['paired_tfbm2_mle','paired_tfbm2_dwhittle'])]:
 def read(name):
  return pd.read_csv(name).sort_values(['cell','rep'])
 x=read(t+'/mc_grid_raw.csv')
 if t=='I':
  for f in Path('independent_seed_runs').glob('*/mc_grid_raw.csv'):
   assert read(f).path_sha256.tolist()==x.path_sha256.tolist()
 fits=[x[x.rep<n].rename(columns={'Lambda_true':'lam_true','Lambda_hat':'lam_hat'}).assign(method='nn')]
 for d in folders:
  p=pd.read_csv(d+'/path_verification.csv')
  assert p.identical.all() and (p.paths_checked==n).all()
  fits.append(read(next(Path(d).glob('benchmarks*raw.csv'))))
  a=read(d+'/serial_timing_raw.csv')
  assert (a.threads==1).all()
  times.append(a.groupby('method').seconds.agg(['size','mean','median']).assign(session=d))
 data=pd.concat(fits)
 for (l,h),g in data.groupby(['lam_true','H_true']):
  for j,k in enumerate(['H','lam','loglam']):
   y=g.pivot(index='rep',columns='method',values='H_hat' if j==0 else 'lam_hat')[methods]
   assert len(y)==n and np.isfinite(y.values).all()
   e=[y-h,y-l,np.log(y.clip(lower=1e-300))-np.log(l)][j]
   if j: assert (y.values>0).all()
   r=(e**2).mean()**.5
   u=e**2/(2*r)
   for m in methods:
    cells.append([t,l,h,k,m,e[m].mean(),r[m],u[m].std()/np.sqrt(n),*(v for b in methods[1:] for v in (r.nn-r[b],(u.nn-u[b]).std()/np.sqrt(n)))])
c=pd.DataFrame(cells,columns='type lam H parameter method bias rmse mcse diff_mle se_mle diff_dwhittle se_dwhittle'.split())
for t in ['I','II']:
 for group in [[.001,.01,.1],[.01,.1],[1]]+([[.3],[.6]] if t=='I' else []):
  a=c[(c.type==t)&c.lam.isin(group)]
  for m in methods:
   b=a[a.method==m].groupby('parameter')
   means.append([t,str(group),m,*b.rmse.mean()])
   if m!='nn':
    paired.append([t,str(group),m,*[v for _,z in b for v in (z['diff_'+m].mean(),np.linalg.norm(z['se_'+m])/len(z))]])
pd.DataFrame(means,columns='type grid method H lam loglam'.split()).to_csv('table2.csv',index=False)
pd.DataFrame(paired,columns='type grid benchmark H se_H lam se_lam loglam se_loglam'.split()).to_csv('table3.csv',index=False)
pd.concat(times).to_csv('table5.csv')
c.iloc[:,:8].to_csv('appendixB.csv',index=False)
