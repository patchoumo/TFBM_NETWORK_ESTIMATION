import csv
from benchmarks.tfbm1_benchmarks import crlb_tfbm1
with open('table4.csv','w') as f:
 w=csv.writer(f)
 w.writerow(['H','lambda','sd_H','sd_lambda','sd_loglambda'])
 for l in [.001,.01,.1,.3,.6,1]:
  for h in [.15,.35,.65,.85]:
   r=crlb_tfbm1(h,l,4095,'exact')
   w.writerow([h,l,r['sd_H'],l*r['sd_loglam'],r['sd_loglam']])
   f.flush()
