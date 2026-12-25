from pathlib import Path
import pandas as pd,numpy as np,json,hashlib,ast
def digest(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
grid={}
for node in ast.parse(Path('tfbm_estimation_v2.py').read_text()).body:
 if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id in ['ACF_LAGS','DMA_WINDOWS','TAMSD_LAGS','PVAR_POWERS','PVAR_STRIDES']:
  grid[node.targets[0].id]=ast.literal_eval(node.value.args[0] if isinstance(node.value,ast.Call) else node.value)
pd.DataFrame([(k,str(list(v)),len(v)) for k,v in grid.items()],columns=['family','values','size']).to_csv('table1.csv',index=False)
for folder in Path('.').glob('paired_*'):
 j=json.loads(next(folder.glob('benchmark_run*.json')).read_text())
 kind=1 if 'tfbm1' in folder.name else 2
 assert digest('benchmarks/mc_benchmark_runner.py')==j['benchmark_code_sha256']
 assert digest(f'benchmarks/tfbm{kind}_benchmarks.py')==j['estimator_code_sha256']
 assert digest('I'*kind+'/mc_grid_raw.csv')==j['nn_raw_sha256']
rows=[]
for d in [Path('I'),Path('II'),*Path('independent_seed_runs').glob('tfbm*')]:
 p=json.loads((d/'provenance.json').read_text())
 assert all(digest('tfbm/'+k)==v for k,v in p['tfbm_sha256'].items())
 assert digest(('' if d.name!='I' else 'seeds/')+'tfbm_estimation_v2.py')==p['script_sha256']
 assert not p['training_paths_using_embedding_approximation']
 assert not pd.read_csv(d/'mc_grid_summary.csv').simulation_approximated.any()
 if d.name=='II':continue
 seed=json.loads((d/'run_config.json').read_text())['MASTER_SEED']
 for cell,x in pd.read_csv(d/'mc_grid_raw.csv').groupby('cell'):
  for k,e in [('H',x.H_hat-x.H_true),('lambda',x.Lambda_hat-x.Lambda_true),('log_lambda',np.log(x.Lambda_hat/x.Lambda_true))]:
   rows.append([seed,cell,k,x.Lambda_true.iloc[0],np.sqrt((e**2).mean())])
a=pd.DataFrame(rows,columns=['seed','cell','parameter','lambda_true','rmse'])
keys=['seed','cell','parameter']
np.testing.assert_allclose(a.sort_values(keys).rmse,pd.read_csv('TFBM_I_three_seed_cell_statistics.csv').sort_values(keys).rmse,atol=1e-12)
pd.concat([z.groupby(['seed','parameter']).rmse.mean().reset_index().assign(regime=k) for k,z in [('all',a),('low',a[a.lambda_true<=.1]),('moderate',a[a.lambda_true.isin([.01,.1])])]+[(str(l),a[a.lambda_true==l]) for l in [.3,.6,1]]]).to_csv('seed_means.csv',index=False)
