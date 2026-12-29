#!/usr/bin/env python3
"""Merge independent Kaggle calibrated profiles ONLY when model/hardware match."""
import argparse,json
from pathlib import Path
from paces.util import write_json

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('paths',nargs='+');ap.add_argument('--out',required=True)
    args=ap.parse_args()
    data=[json.loads(Path(p).read_text(encoding='utf-8')) for p in args.paths]
    base=data[0]
    if not base['provenance'].startswith('MEASURED_'):raise ValueError('synthetic profile cannot be merged')
    for d in data[1:]:
        for f in ('model_id','model_revision','hidden_size','model_layers','provenance'):
            if d.get(f)!=base.get(f):raise ValueError(f'{f} mismatch')
        for field in ('cuda_devices','torch','transformers'):
            if d['hardware'].get(field)!=base['hardware'].get(field):
                raise ValueError(f'hardware or stack mismatch: {field}')
    rows={}
    for d in data:
        for row in d['rows']:
            key=tuple(row[k] for k in ('mode','cut','prefill_codec','decode_codec','prompt_tokens','generated_tokens'))
            if key in rows:raise ValueError(f'duplicate profile: {key}')
            rows[key]=row
    base['rows']=list(rows.values());base['merged_from']=args.paths
    write_json(args.out,base)
    print(f'merged {len(rows)} unique rows -> {args.out}')
if __name__=='__main__':main()
