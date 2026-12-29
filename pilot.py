import torch, numpy as np,torch.nn as nn,torch.nn.functional as F, math,gzip,struct,copy,hashlib,csv,time
from pathlib import Path
torch.set_num_threads(4)
src=Path('repo/code_complete.ipynb').read_bytes()
assert hashlib.sha256(src).hexdigest()=='c5b529d478486614f18595c2ca7dee67c1474d71656ee9f265b29f02d7b9b2fe'
exec('\n'.join(src.decode().splitlines()[314:651]))
ids=[1,3,4,6,7,8,11,14,15,17,19,20]
def read(folder,i):
 d=gzip.open('%s/hippocampus_%03d.nii.gz'%(folder,i)).read()
 assert struct.unpack_from('<3f',d,108)==(352,1,0)
 return torch.tensor(np.frombuffer(d,{2:'u1',16:'<f4'}[struct.unpack_from('<h',d,70)[0]],offset=352).reshape(struct.unpack_from('<3h',d,42),order='F').astype('f'))
X=[];Y=[]
for i in ids:
 a=read('imagesTr',i);y=read('labelsTr',i)
 print(i,a.min().item(),a.max().item(),y.unique()[:5])
 assert a.shape==y.shape and y.unique().tolist()==[0,1,2] and a.unique().numel()>3
 size=(32,40,32)
 X.append(F.interpolate(((a-a.mean())/a.std())[None,None],size,mode='trilinear',align_corners=False)[0])
 Y.append(F.interpolate(y[None,None],size,mode='nearest')[0,0])
X=torch.stack(X);Y=torch.stack(Y);truth=torch.stack([Y==1,Y==2],1).float()
cfg=dict(init_features=16,norm_groups=8,dropout_rate=.2,num_classes=2,in_channels=1)
for sw,pr in [(False,False),(True,False),(True,True)]:
 m=PGSwinUNet3D(cfg,sw,pr,False);print(sw,pr,sum(p.numel() for p in m.parameters()))
for seed in [42,43,44]:
 torch.manual_seed(seed);m=PGSwinUNet3D(cfg);ema=copy.deepcopy(m).eval()
 opt=torch.optim.AdamW(m.parameters(),lr=.0005,weight_decay=.0001);lossfn=BCEDiceLoss();t0=time.time()
 for epoch in range(20):
  for j,idx in enumerate(torch.randperm(8).split(2)):
   step=epoch*4+j
   out,aux=m(X[idx]);t=truth[idx];loss=(lossfn(out,t)+.5*lossfn(aux[0],t)+.25*lossfn(aux[1],t))/1.75
   opt.zero_grad();loss.backward();opt.step()
   with torch.no_grad():
    d=min(.995,(1+step)/(10+step))
    for p,q in zip(ema.parameters(),m.parameters()):p.mul_(d).add_(q,alpha=1-d)
  print(seed,epoch,loss.item(),time.time()-t0)
 torch.save(ema.state_dict(),'ema%d.pt'%seed)
