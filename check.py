import re,pandas as pd,sys
p=open(sys.argv[1]).read().replace('−','-').split('\f')
rows=[(i,j,x.strip()) for i,page in enumerate(p,1) for j,x in enumerate([x for x in page.splitlines() if x.strip()],1)]
def numbers(x):return re.findall(r'[-+]?\d+(?:\.\d+)?(?:e[-+]\d+)?',x)
log=[]
def check(t,i,j,s,a,fmt):
 assert len(s)==len(a),(t,i,j,s,a)
 for v,r in zip(s,a):
  ok=float(v)==float(format(r,fmt))
  log.append([t,i,j,v,r,ok])
  if not ok:print('difference',t,i,j,v,r)
c=pd.read_csv('appendixB.csv').set_index(['type','lam','H','parameter','method'])
for z,(i,j,x) in enumerate(rows):
 if i>=25 and x.startswith('Table '):t=int(x.split(':')[0].split()[1])
 if i>=25 and x.count('(')==3 and len(numbers(x))==5:
  l,h,*s=numbers(x);a=[c.loc['I' if t<9 else 'II',float(l),float(h),['H','lam','loglam'][(t-6)%3],m] for m in ['nn','mle','dwhittle']]
  check(t,i,j-1,numbers(rows[z-1][2]),[v for r in a for v in r[:2]],'.4g')
  check(t,i,j,s,[r.mcse for r in a],'.2g')
for t in [2,3,4,5]:
 a=pd.read_csv('table%d.csv'%t)
 if t==3:a=a.iloc[[0,2,6,8,4,10,12,14,1,3,7,9,5,11,13,15]]
 if t==5:a=a.iloc[[0,1,2,5,6,3,4]]
 b=[(i,j,x) for i,j,x in rows if i==min(13+t,17) and (x.startswith('I ') or x.startswith('II ') if t!=4 else x.startswith('0.'))]
 if t==4:b=[(i,j," ".join(numbers(x)[k:k+5])) for k in (0,5) for i,j,x in b]
 for (i,j,x),r in zip(b,a.values):
  k=6 if t==3 else 3 if t!=5 else 2
  check(t,i,j,numbers(x)[-k:],r[2:4] if t==5 else r[-k:],'.3g' if t==5 else '.5f')
out=pd.DataFrame(log,columns='table page line printed computed match'.split())
print(out.groupby('table').match.agg(['size','sum']))
out.to_csv('comparison.csv',index=False)
assert out.groupby('table').size().tolist()==[72,96,72,14,216,216,216,144,144,144]
assert out.match.all()
