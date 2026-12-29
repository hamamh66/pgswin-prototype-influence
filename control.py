# Shared starting weights and seeds. Dropout and shuffle streams can diverge.
from pathlib import Path
exec(Path('pilot.py').read_text().replace('ema=copy.deepcopy(m)','m.use_proto=False;ema=copy.deepcopy(m)').replace('ema%d.pt','control%d.pt'))
