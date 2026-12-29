from pathlib import Path
exec(Path('pilot.py').read_text().split('ids=')[0])
s=Path('repo/models_phase1_swin.py').read_bytes()
assert hashlib.sha256(s).hexdigest()=='5c74a2dd4954f744228b24495c2cea56764ce1018cbc79c13f79179f0942a579'
exec('\n'.join(s.decode().splitlines()[28:236]))
print(1412530+sum(p.numel() for p in SwinBottleneckGate3D(128).parameters()))
