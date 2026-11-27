"""Median weight cosine (64-bit) between all traced OLMo 2 checkpoints, plus the Pre-Post pairs of Qwen2.5 and Llama 3.2."""
import argparse, csv, glob, itertools, time, numpy as np, torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

OLMO, INST = 'allenai/OLMo-2-0425-1B', 'allenai/OLMo-2-0425-1B-Instruct'
CKPTS = {'pre 0': (OLMO, 'stage1-step0-tokens0B'), 'pre 10k': (OLMO, 'stage1-step10000-tokens21B'),
         'pre 150k': (OLMO, 'stage1-step150000-tokens315B'), 'pre 1.14M': (OLMO, 'stage1-step1140000-tokens2391B'),
         'pre 1.91M': (OLMO, 'stage1-step1907359-tokens4001B'), 'mid 1k': (OLMO, 'stage2-ingredient3-step1000-tokens3B'),
         'mid 11k': (OLMO, 'stage2-ingredient3-step11000-tokens24B'), 'mid 23.9k (Pre)': (OLMO, 'stage2-ingredient3-step23852-tokens51B'),
         'base main': (OLMO, 'main'), 'post 200': (INST, 'step_200'), 'post 1.4k': (INST, 'step_1400'),
         'post 2k (Post)': (INST, 'step_2000'), 'post 2.6k': (INST, 'step_2600'), 'instruct main': (INST, 'main')}
PAIRS = {'Qwen2.5': ('Qwen/Qwen2.5-1.5B', 'Qwen/Qwen2.5-1.5B-Instruct'),
         'Llama 3.2': ('meta-llama/Llama-3.2-1B', 'meta-llama/Llama-3.2-1B-Instruct')}

def load(repo, rev='main'):
    p = snapshot_download(repo, revision=rev, allow_patterns=['*.safetensors', '*.json'])
    out = {}
    for f in glob.glob(p + '/*.safetensors'):
        with safe_open(f, 'pt') as s:
            out.update({k: s.get_tensor(k).float() for k in s.keys() if len(s.get_slice(k).get_shape()) == 2})
    return out

def cos(A, B):
    c = [float(torch.nn.functional.cosine_similarity(A[k].flatten().double(), B[k].flatten().double(), dim=0))
         for k in A if k in B and A[k].shape == B[k].shape]
    return len(c), np.median(c), min(c), max(c)

ap = argparse.ArgumentParser()
ap.add_argument('--out', default='outputs/checkpoint_cos.csv')
ap.add_argument('--threads', type=int, default=16)
a = ap.parse_args()
torch.set_num_threads(a.threads)
rows = []
for fam, (pre, post) in PAIRS.items():
    rows.append((f'{fam} Pre', f'{fam} Post', *cos(load(pre), load(post))))
    print(rows[-1], flush=True)
W = {}
for name, (repo, rev) in CKPTS.items():
    t = time.time(); W[name] = load(repo, rev); print(f'loaded {name} ({time.time() - t:.0f}s)', flush=True)
for x, y in itertools.combinations(CKPTS, 2):
    rows.append((x, y, *cos(W[x], W[y])))
    print(rows[-1], flush=True)
with open(a.out, 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['a', 'b', 'matrices', 'median', 'min', 'max']); w.writerows(rows)
print('wrote', a.out)
