# -*- coding: utf-8 -*-
"""listwise_ensemble.py —— id段划分下, 候选 listwise+软标签配置 vs 当前 bce 参照,
做同口径 3-seed 集成验证 (平滑后 raw logits 平均 -> 频率校准 -> Top5 -> F1@5)。

与 result_improve3 (当前提交) 的验证口径完全一致:
  - 划分: id段 train前90%/val后10% (用户不重叠)
  - 每 seed: 训练150ep const-lr -> sym-kNN k3 w0.1 平滑 -> 取 raw logits
  - 集成: 3 seed raw logits 平均 -> calibrated_rank(alpha) -> F1@5

若候选集成 F1 明确优于参照 (0.23453), 才值得重生成全量提交。

用法:
  python listwise_ensemble.py --configs bce_soft_l03 lw_soft_l03_g2_t15 \
      --seeds 2026 42 0 --epochs 150 --out listwise_ensemble_results.json
"""
import argparse, json, os, time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
import torch.nn.functional as F

from data import load_data, load_name_vectors, make_labels, pad_symptoms
from improve1_eval import seed_all, build_frequency, combo_freq
from improve1_final import raw_scores_base, calibrated_rank, f1_from_matrix
from sym_smooth import build_sym_neighbors, smooth_symptom_embeddings
from listwise_honest import make_loss
from model import HerbRecommender

ROOT = Path(__file__).resolve().parent
CONFIGS = {
    'bce_soft_l03':       ('bce', 0.3, 0.0, 1.0),
    'lw_soft_l03_g0_t10': ('lw',  0.3, 0.0, 1.0),
    'lw_soft_l03_g2_t15': ('lw',  0.3, 2.0, 1.5),
    'lw_soft_l03_g2_t07': ('lw',  0.3, 2.0, 0.7),
}
ALPHAS = [0.0, 0.05, 0.1, 0.15, 0.2]


def train_return_raw(features, labels, sv, hv, n_herb, train_ids, val_ids,
                     device, epochs, seed, cfg, freq, nb, wts, smooth_w,
                     beta, log_g=None):
    seed_all(seed)
    x = pad_symptoms(features, train_ids, device)
    model = HerbRecommender(sv, hv, 32).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    soft_cache = {u: torch.from_numpy(combo_freq(freq, features, u, n_herb)).to(device)
                  for u in train_ids}
    loss_fn = make_loss(*cfg)
    rng = np.random.default_rng(seed)
    for ep in range(1, epochs + 1):
        model.train(); idx = rng.permutation(len(train_ids)); tot = 0.0
        for st in range(0, len(idx), 256):
            b = idx[st:st + 256]; uids = [train_ids[int(i)] for i in b]
            logit = model(x[torch.as_tensor(b, device=device)])
            hard = make_labels(uids, labels, n_herb, device)
            soft = torch.stack([soft_cache[u] for u in uids])
            loss = loss_fn(logit, hard, soft)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        if ep % 50 == 0:
            print(f'    ep{ep} loss={tot/len(train_ids):.5f}', flush=True)
    smooth_symptom_embeddings(model, nb, wts, w=smooth_w)
    raw = raw_scores_base(model, features, val_ids, device)
    return raw


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--configs', nargs='+', default=['bce_soft_l03', 'lw_soft_l03_g2_t15'])
    p.add_argument('--seeds', type=int, nargs='+', default=[2026, 42, 0])
    p.add_argument('--epochs', type=int, default=150)
    p.add_argument('--beta', type=float, default=2.0)
    p.add_argument('--smooth-k', type=int, default=3)
    p.add_argument('--smooth-w', type=float, default=0.1)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--out', type=Path, default=ROOT / 'listwise_ensemble_results.json')
    a = p.parse_args()

    device = 'cpu'
    torch.set_num_threads(a.threads)
    torch.use_deterministic_algorithms(True)

    features, labels, test, herbs, symptoms = load_data(ROOT / 'data')
    sv = load_name_vectors(ROOT / 'features/symptom_bge.npz', symptoms, 'symptom_ids', 'symptom_names')
    hv = load_name_vectors(ROOT / 'features/herb_bge.npz', herbs, 'item_ids', 'herb_names')
    n_herb = len(herbs)
    ids = sorted(labels); cut = int(len(ids) * 0.9)
    tr, val = ids[:cut], ids[cut:]
    print(f'id段: train={len(tr)} val={len(val)} configs={a.configs} seeds={a.seeds}', flush=True)

    freq = build_frequency(features, labels, tr, n_herb, a.beta)
    log_g = freq['log_g']
    nb, wts = build_sym_neighbors(sv, k=a.smooth_k)

    data = json.loads(a.out.read_text(encoding='utf-8')) if a.out.exists() else {}
    data.setdefault('config', {'epochs': a.epochs, 'seeds': a.seeds, 'beta': a.beta,
                               'smooth_k': a.smooth_k, 'smooth_w': a.smooth_w,
                               'split': 'id-segment train90/val10', 'alphas': ALPHAS})
    data.setdefault('runs', {})

    summary = {}
    for name in a.configs:
        cfg = CONFIGS[name]
        data['runs'].setdefault(name, {})
        raws = []
        for seed in a.seeds:
            key = f's{seed}'
            raw_path = a.out.parent / f'_lwraw_{name}_{key}.npy'
            t0 = time.time()
            if raw_path.exists():
                raw = np.load(raw_path)
                print(f'\n== {name} {key} 复用缓存 raw ==', flush=True)
            else:
                print(f'\n== {name} cfg={cfg} seed={seed} ==', flush=True)
                raw = train_return_raw(features, labels, sv, hv, n_herb, tr, val,
                                       device, a.epochs, seed, cfg, freq, nb, wts,
                                       a.smooth_w, a.beta)
                np.save(raw_path, raw)
            single = {f'a{al:.2f}': f1_from_matrix(calibrated_rank(raw, log_g, al), val, labels)
                      for al in ALPHAS}
            data['runs'][name][key] = single
            a.out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
            print(f'  {key} single best={max(single.values()):.5f} a0.10={single["a0.10"]:.5f} '
                  f'({time.time()-t0:.0f}s)', flush=True)
            raws.append(raw)
        avg = np.mean(raws, axis=0)
        ens = {f'a{al:.2f}': f1_from_matrix(calibrated_rank(avg, log_g, al), val, labels)
               for al in ALPHAS}
        data['runs'][name]['ensemble'] = ens
        a.out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
        single_mean = {f'a{al:.2f}': float(np.mean([data['runs'][name][f's{s}'][f'a{al:.2f}']
                                                   for s in a.seeds])) for al in ALPHAS}
        summary[name] = {'ensemble': ens, 'single_mean': single_mean}
        print(f'\n>>> {name} 3-seed集成: ' +
              ' '.join(f'a{al:.2f}={ens[f"a{al:.2f}"]:.5f}' for al in ALPHAS), flush=True)

    data['summary'] = summary
    a.out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    print('\n=== 最终对比 (id段 3-seed 集成) ===', flush=True)
    for name, s in sorted(summary.items(), key=lambda kv: -kv[1]['ensemble']['a0.10']):
        e = s['ensemble']
        print(f'  {name:22s} a0.10={e["a0.10"]:.5f} '
              f'best={max(e.values()):.5f}({max(e, key=e.get)})', flush=True)
    print('\n结果:', a.out, flush=True)


if __name__ == '__main__':
    main()
