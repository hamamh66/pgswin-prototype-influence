from pathlib import Path
exec(Path('pilot.py').read_text().split('for sw,pr')[0])
def dice(p,t):
 return (2*(p&t).sum().item())/(p.sum()+t.sum()).item()
def region(log,y):
 v,i=log.max(0);p=(i+1)*(v>0)
 outer=((p>0)!=(y>0)).sum().item()
 swap=((p>0)&(y>0)&(p!=y)).sum().item()
 lhs=sum(((p==k)!=(y==k)).sum().item() for k in (1,2))
 assert lhs==outer+2*swap
 return [outer,swap,((log>0).all(0)).sum().item(),dice(p>0,y>0)]
rows=[];regions=[]
with torch.no_grad():
 for seed in [42,43,44]:
  m=PGSwinUNet3D(cfg).eval();m.load_state_dict(torch.load('ema%d.pt'%seed,weights_only=True))
  ctrl=PGSwinUNet3D(cfg,use_proto=False).eval();ctrl.load_state_dict(torch.load('control%d.pt'%seed,weights_only=True),strict=False)
  h=m.proto;rec={}
  def capture(name):
   def hook(m,args,out):rec[name]=out
   return hook
  h.to_feat.register_forward_hook(capture('p'));h.pix_proj.register_forward_hook(capture('x'))
  m.final_conv.register_forward_hook(capture('b'))
  for i in range(8,12):
   x=X[i:i+1];t=truth[i].bool();l=m(x)[0];b=rec['b'][0];c=ctrl(x)[0]
   p=F.normalize(rec['p'][0],dim=1).reshape(2,2,16)
   feat=F.normalize(rec['x'][0],dim=0)
   s=torch.einsum('kpf,fxyz->kpxyz',p,feat)
   a=(h.gamma*h.log_tau.exp()).item()
   m.use_proto=False;off=m(x)[0];m.use_proto=True
   assert torch.equal(b,off)
   pred=b+a*s.max(1).values
   assert (pred.sigmoid()>.5).equal(l.sigmoid()>.5)
   for name,z in [('full',l),('off',off),('retrained',c)]:regions.append([seed,ids[i],name]+region(z,Y[i]))
   for k in range(2):
    rho=(p[k,0]*p[k,1]).sum().item();bound=abs(a)*math.sqrt(2*(1-rho))
    full=l[k].sigmoid()>.5;base=b[k].sigmoid()>.5;flip=full!=base
    safe=b[k].abs()>abs(a);stable=l[k].abs()>bound
    diff=(a*(s[k,0]-s[k,1])).abs()
    assert diff.max()<=bound+1e-5
    single=((b[k]+a*s[k]).sigmoid()>.5)!=full
    assert not (safe&flip).any() and not (single&stable).any()
    rows.append([seed,ids[i],k,a,rho,bound,diff.max().item(),safe.sum().item(),flip.sum().item(),(flip&(full==t[k])).sum().item(),stable.sum().item(),single.sum().item(),dice(full,t[k]),dice(base,t[k]),dice(c[k].sigmoid()>.5,t[k])])
for fname,header,data in [('voxel','seed id class scale rho bound max_change safe flips fixed stable single full off retrained',rows),('region','seed id mode outer swaps overlap union',regions)]:
 with open(fname+'.csv','w') as f:
  w=csv.writer(f);w.writerow(header.split());w.writerows(data)
