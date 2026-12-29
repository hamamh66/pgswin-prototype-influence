import csv,numpy as np
def report(name,col):
 rows=list(csv.DictReader(open(name+'.csv')))
 for g in sorted(set([r[col] for r in rows]))+['all']:
  print(g)
  for k in list(rows[0])[3:]:
   x=np.array([float(r[k]) for r in rows if g=='all' or r[col]==g])
   print(k,round(x.sum(),6),round(x.mean(),6),round(x.min(),6),round(x.max(),6))
report('voxel','class');report('region','mode')
