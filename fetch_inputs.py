"""Retrieve only the 12 public Task04 pairs and the two pinned model sources."""
from pathlib import Path
import urllib.request, hashlib
def get(name,url,h):
 p=Path(name);p.parent.mkdir(exist_ok=True)
 data=p.read_bytes() if p.exists() else urllib.request.urlopen(url,timeout=90).read()
 if hashlib.sha256(data).hexdigest()!=h:raise ValueError('Unexpected file digest '+name)
 if not p.exists():p.write_bytes(data)
 print('verified',p)
for line in Path('inputs.sha256').read_text().splitlines():
 h,name=line.split()
 get(name,'https://huggingface.co/datasets/MedOtter/msd-hippocampus/resolve/058bc3ff044b83160c6186e829f85b678f3834e5/'+name,h)
for name,h in [('code_complete.ipynb','c5b529d478486614f18595c2ca7dee67c1474d71656ee9f265b29f02d7b9b2fe'),('models_phase1_swin.py','5c74a2dd4954f744228b24495c2cea56764ce1018cbc79c13f79179f0942a579')]:
 get('repo/'+name,'https://raw.githubusercontent.com/Besma-Mabrouk/PG-Swin-A-Prototype-Guided-Shifted-Window-Transformer/a5e7156ceb46f37af580c5e546b86ab37a28cf39/'+name,h)
for name,h in [('pgswin_pairwise.csv','33d7da01aa4173a23e8de864c25506acf566a351b4e744f9c9f2ddaf68ed8fa4'),('pgswin_results.csv','225ff5c47bdf7beb551e787742aed94580abd107c850cd0706e9039a3fa753fa')]:
 get('repo/'+name,'https://raw.githubusercontent.com/Besma-Mabrouk/PG-Swin-A-Prototype-Guided-Shifted-Window-Transformer/a5e7156ceb46f37af580c5e546b86ab37a28cf39/'+name,h)
