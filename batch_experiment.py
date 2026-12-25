import argparse, csv, json, subprocess, sys
from pathlib import Path
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'batch_results'

def read_features(path):
    d = torch.load(path, map_location='cpu', weights_only=True)
    x = d['latent'].detach().float()
    if x.ndim != 3 or x.shape[0] != 1 or not torch.isfinite(x).all():
        raise ValueError('Unexpected or nonfinite latent tensor')
    return x[0]

def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)

def main():
    p = argparse.ArgumentParser(); p.add_argument('--limit', type=int); a = p.parse_args()
    samples = json.loads((ROOT/'sample_data/manifest.json').read_text(encoding='utf-8'))['samples']
    if a.limit is not None: samples = samples[:a.limit]
    OUT.mkdir(exist_ok=True)
    rows, failures, valid, means = [], [], [], {}
    scale = 1e-8
    for i,s in enumerate(samples,1):
        platform, hand, pair = s['platform'], s['hand'], s['pair_id']
        name = f'{platform}_{pair}_{hand}'
        dest = OUT/'features'/f'{name}.pt'; dest.parent.mkdir(exist_ok=True)
        tmp = dest.with_suffix('.tmp.pt')
        print(f'[{i}/{len(samples)}] {name}', flush=True)
        try:
            if dest.exists():
                try: x = read_features(dest)
                except Exception: dest.unlink()
            if not dest.exists():
                subprocess.run([sys.executable,'infer.py','--input-format',platform,'--bundle','checkpoints/lingbot-touch-tiny','--input',str(ROOT/'sample_data'/s['path']),'--output',str(tmp),'--device','cpu'],cwd=ROOT,check=True)
                x = read_features(tmp); tmp.replace(dest)
            scale = max(scale, x.abs().max().item())
            means[(platform,pair,hand)] = x.mean(0).numpy()
            rows.append(dict(platform=platform,pair_id=pair,hand=hand,tokens=x.shape[0],dimensions=x.shape[1],mean=x.mean().item(),std=x.std(unbiased=False).item(),abs_max=x.abs().max().item()))
            valid.append((s,dest,name))
        except Exception as e:
            failures.append(dict(sample=name,error=str(e))); print('FAILED:',e,flush=True)
        finally:
            if tmp.exists(): tmp.unlink()
    for s,dest,name in valid:
        try:
            x=read_features(dest)
            # Uniformly sample up to 100 tokens across the full sequence.
            idx=torch.linspace(0,x.shape[0]-1,min(100,x.shape[0])).round().long()
            folder=OUT/'heatmaps'/f"{s['platform']}_{s['hand']}"; folder.mkdir(parents=True,exist_ok=True)
            fig,ax=plt.subplots(figsize=(12,6))
            im=ax.imshow(x[idx].numpy(),aspect='auto',cmap='coolwarm',vmin=-scale,vmax=scale,interpolation='nearest')
            fig.colorbar(im,ax=ax,label='Feature value'); ax.set_xlabel('Feature dimension'); ax.set_ylabel('Uniformly sampled token index'); ax.set_title(name+' | latent features'); fig.tight_layout(); fig.savefig(folder/f'{name}.png',dpi=200); plt.close(fig)
        except Exception as e: failures.append(dict(sample=name,error='Plot: '+str(e)))
    pairs=[]
    for (platform,pair,hand),v in means.items():
        if hand!='left' or (platform,pair,'right') not in means: continue
        w=means[(platform,pair,'right')]; den=np.linalg.norm(v)*np.linalg.norm(w)
        pairs.append(dict(platform=platform,pair_id=pair,cosine_similarity=float(np.dot(v,w)/den) if den else 'undefined'))
    write_csv(OUT/'feature_statistics.csv',rows,['platform','pair_id','hand','tokens','dimensions','mean','std','abs_max'])
    write_csv(OUT/'similarity_results.csv',pairs,['platform','pair_id','cosine_similarity'])
    write_csv(OUT/'failures.csv',failures,['sample','error'])
    (OUT/'run_info.json').write_text(json.dumps(dict(requested=len(samples),valid=len(valid),failures=len(failures),color_limit=scale,task_labels_available=False),indent=2))
    print(f'Finished: {len(valid)}/{len(samples)} valid features; {len(failures)} failures. See {OUT}')

if __name__=='__main__': main()
