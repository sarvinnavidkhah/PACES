#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p artifacts
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
python -m paces.cli doctor --out "artifacts/environment_${stamp}.json"
python - <<'PY'
from pathlib import Path
from paces.util import write_json,sha256
paths=[]
for p in sorted(Path('artifacts').rglob('*')):
 if p.is_file():paths.append({'path':str(p),'bytes':p.stat().st_size,'sha256':sha256(p)})
write_json('artifacts/OUTPUT_MANIFEST.json',{'files':paths,
 'scientific_warning':'toy outputs are not experimental results; emulated link is not measured WAN'})
PY
python - <<'PY'
from pathlib import Path
import zipfile
p=Path('artifacts')
with zipfile.ZipFile('PACES_RUN_OUTPUTS.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
 for f in p.rglob('*'):
  if f.is_file():z.write(f,f.relative_to(p.parent))
print('PACES_RUN_OUTPUTS.zip created')
PY
