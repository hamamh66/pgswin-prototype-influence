import numpy as np,pymupdf as pdf,csv,itertools
from pathlib import Path
if not Path('fig_seed_level.pdf').exists():
 y=np.loadtxt('points.csv',delimiter=',').reshape(2,6,10)
else:
 p=pdf.open('fig_seed_level.pdf')[0]
 pts=[(d['rect'].y0+d['rect'].y1)/2 for d in p.get_drawings() if 4.68<d['rect'].width<4.70]
 print(len(pts))
 y=np.array([q[:50]+q[50:]+[np.nan]*3 for q in [pts[:57],pts[57:]]]).reshape(2,6,10)
 y[0]=.9-(y[0]-64.146)*.008/(223.867-64.146)
 y[1]=.884-(y[1]-88.072)*.006/(218.838-88.072)
print(np.nanmean(y,2),np.nanstd(y,2,ddof=1))
np.savetxt('points.csv',y.reshape(12,10),delimiter=',')
r=list(csv.DictReader(open('repo/pgswin_pairwise.csv')))
P=np.array([float(i['p_raw']) for i in r])
sums=np.array(list(itertools.product([0,1],repeat=10)))@np.arange(1,11)
possible={min(1,2*(sums<=i).mean()) for i in range(56)}
with open('verification.csv','w') as f:
 w=csv.writer(f);w.writerow(['comparison','label','repo_delta','plot_delta','repo_dz','plot_dz','repo_raw','plot_order_raw','holm','bh','lo_boot','hi_boot'])
 for j,row in enumerate(r):
  a,b=[(5,0),(5,1),(5,2),(2,0),(3,1),(4,3)][j//2]
  diff=y[j%2,a]-y[j%2,b];diff=diff[np.isfinite(diff)]
  ranks=np.argsort(np.argsort(abs(diff)))+1
  u=ranks[diff>0].sum()
  v=min(1,2*(sums<=min(u,55-u)).mean()) if len(diff)==10 else None
  h=min(1,max(q*sum(P>=q) for q in P if q<=P[j]))
  bh=min(1,min(q*12/sum(P<=q) for q in P if q>=P[j]))
  assert abs(h-float(row['p_holm']))<1e-12 and abs(bh-float(row['p_bh_fdr']))<1e-12 and P[j] in possible
  w.writerow([row['comparison'],row['klass'],row['mean_delta'],diff.mean(),row['cohens_d'],diff.mean()/diff.std(ddof=1),P[j],v,h,bh,row['ci95_low'],row['ci95_high']])
  print(j,round(diff.mean(),7),round(diff.mean()/diff.std(ddof=1),5),v,P[j])
for c in range(2):
 rows=r[c:6:2];x=y[c,[0,1,2]];z=y[c,5,:7]
 m=np.array([float(o['mean_delta']) for o in rows]);sd=m/np.array([float(o['cohens_d']) for o in rows])
 k=9*sd**2+10*m**2-((z-x[:,:7])**2).sum(1)-(x[:,7:]**2).sum(1)
 M=np.vstack([np.ones(3),-2*(x[1:,7:]-x[0,7:])])
 zz=np.linalg.solve(M,np.r_[10*(x[0].mean()+m[0])-z.sum(),k[1:]-k[0]])
 u=np.r_[z,zz];print('inferred',zz,u.mean(),u.std(ddof=1),'cond',np.linalg.cond(M[1:]*1000))
 for i,d in enumerate(u-x):
  t=(np.argsort(np.argsort(abs(d)))+1)[d>0].sum()
  print(d.mean(),d.mean()/d.std(ddof=1),min(1,2*(sums<=min(t,55-t)).mean()),'residual',d.std(ddof=1)-sd[i])
 y[c,5]=u
np.savetxt('completed.csv',y.reshape(12,10),delimiter=',')
with open('seed_audit.csv','w') as f:
 w=csv.writer(f);w.writerow(['class','contrast','source','delta','dz','W','raw','holm','BH','seed_t_low','seed_t_high','bootstrap_low_repository','bootstrap_high_repository'])
 for j,row in enumerate(r):
  a,b=[(5,0),(5,1),(5,2),(2,0),(3,1),(4,3)][j//2]
  d=y[j%2,a]-y[j%2,b]
  t=(np.argsort(np.argsort(abs(d)))+1)[d>0].sum();u=min(t,55-t)
  pv=min(1,2*(sums<=u).mean())
  assert pv==P[j] and abs(d.mean()-float(row['mean_delta']))<1e-7 and abs(d.mean()/d.std(ddof=1)-float(row['cohens_d']))<.0001
  h=2.262157*d.std(ddof=1)/np.sqrt(10)
  w.writerow([row['klass'],row['comparison'],'completed' if a==5 else 'plot',d.mean(),d.mean()/d.std(ddof=1),u,pv,row['p_holm'],row['p_bh_fdr'],d.mean()-h,d.mean()+h,row['ci95_low'],row['ci95_high']])
# Check all order-preserving placements of seven observations in ten positions.
with open('placements.csv','w') as f:
 w=csv.writer(f);w.writerow(['class','missing_positions','max_SD_error'])
 for c in range(2):
  rows=r[c:6:2];x=y[c,[0,1,2]];z=y[c,5,:7]
  m=np.array([float(o['mean_delta']) for o in rows]);sd=m/np.array([float(o['cohens_d']) for o in rows]);errs=[]
  for missing in itertools.combinations(range(10),3):
   ix=list(missing);seen=[i for i in range(10) if i not in ix];xm=x[:,ix]
   k=9*sd**2+10*m**2-((z-x[:,seen])**2).sum(1)-(xm**2).sum(1)
   M=np.vstack([np.ones(3),-2*(xm[1:]-xm[0])])
   zz=np.linalg.solve(M,np.r_[10*(x[0].mean()+m[0])-z.sum(),k[1:]-k[0]])
   u=np.empty(10);u[seen]=z;u[ix]=zz
   err=max(abs((u-x).std(1,ddof=1)-sd));errs.append((err,missing))
   w.writerow([rows[0]['klass'],' '.join(str(i+1) for i in ix),err])
  print('Best and second SD residuals',sorted(errs)[:2])
