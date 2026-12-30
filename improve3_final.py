# -*- coding: utf-8 -*-
"""improve3_final.py —— 根据 improve3_eval 的结论生成最终提交。

可参数化三项获胜配置:
  --use-domain  none | dom155 | dom23      (ETCM 知识注入)
  --seeds       多个 seed 做 raw-logits 平均集成
  --epochs/--lam/--alpha/--smooth-k/--smooth-w  沿用最优超参

流程: 全量 27012 训练 -> 每 seed 训练(软标签+可选domain) -> sym-kNN 平滑
      -> raw logits 多 seed 平均 -> 频率校准 -> Top5 -> submission.csv
"""
import argparse, json, os
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch

from data import (load_data, load_name_vectors, load_herb_domain,
                  write_submission)
from improve1_eval import build_frequency, combo_freq
from improve1_final import raw_scores_base, calibrated_rank
from sym_smooth import build_sym_neighbors, smooth_symptom_embeddings
from improve3_eval import train_one

ROOT = Path(__file__).resolve().parent

DOMAIN_FILE = {'none': None, 'dom155': 'herb_domain.npz',
               'dom23': 'herb_domain_pure.npz'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--use-domain', choices=['none', 'dom155', 'dom23'], default='none')
    p.add_argument('--seeds', type=int, nargs='+', default=[2026])
    p.add_argument('--epochs', type=int, default=150)
    p.add_argument('--lam', type=float, default=0.3)
    p.add_argument('--alpha', type=float, default=0.10)
    p.add_argument('--beta', type=float, default=2.0)
    p.add_argument('--smooth-k', type=int, default=3)
    p.add_argument('--smooth-w', type=float, default=0.1)
    p.add_argument('--domain-dim', type=int, default=32)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--out', type=Path, default=ROOT / 'result_improve3')
    a = p.parse_args()

    device = 'cpu'
    torch.set_num_threads(a.threads)
    torch.use_deterministic_algorithms(True)

    features, labels, test, herbs, symptoms = load_data(ROOT / 'data')
    sv = load_name_vectors(ROOT / 'features/symptom_bge.npz', symptoms, 'symptom_ids', 'symptom_names')
    hv = load_name_vectors(ROOT / 'features/herb_bge.npz', herbs, 'item_ids', 'herb_names')
    n_herb = len(herbs)
    all_train = sorted(labels)
    test_ids = sorted(test)

    herb_domain, n_tags = None, 0
    if DOMAIN_FILE[a.use_domain]:
        herb_domain, n_tags = load_herb_domain(ROOT / 'features' / DOMAIN_FILE[a.use_domain], herbs)
        print(f'domain={a.use_domain} tags={n_tags}', flush=True)

    freq = build_frequency(features, labels, all_train, n_herb, a.beta)
    cache = {u: torch.from_numpy(combo_freq(freq, features, u, n_herb)).to(device) for u in all_train}
    log_g = freq['log_g']
    print(f'FULL train={len(all_train)} test={len(test_ids)} epochs={a.epochs} '
          f'seeds={a.seeds} domain={a.use_domain}', flush=True)

    raws = []
    for seed in a.seeds:
        print(f'training seed={seed} ...', flush=True)
        m = train_one(features, labels, sv, hv, herb_domain, n_tags, n_herb, all_train,
                      device, a.epochs, seed, a.lam, cache, a.domain_dim)
        nb, wts = build_sym_neighbors(sv, k=a.smooth_k)
        smooth_symptom_embeddings(m, nb, wts, w=a.smooth_w)
        raws.append(raw_scores_base(m, features, test_ids, device))
        print(f'  seed={seed} done', flush=True)

    avg_raw = np.mean(raws, axis=0)
    rank = calibrated_rank(avg_raw, log_g, a.alpha)
    preds = {u: [int(h) for h in rank[i][:5]] for i, u in enumerate(test_ids)}

    a.out.mkdir(parents=True, exist_ok=True)
    write_submission(a.out / 'submission.csv', preds)
    method = ('soft-label + freq-calibration + const-lr + sym-kNN smooth '
              '+ multiseed ensemble')
    if a.use_domain != 'none':
        method += ' + ETCM domain(%s)' % a.use_domain
    cfg = {
        'method': method,
        'epochs': a.epochs, 'lam': a.lam, 'alpha': a.alpha, 'beta': a.beta,
        'lr': 0.001, 'weight_decay': 0.0,
        'smooth_k': a.smooth_k, 'smooth_w': a.smooth_w,
        'use_domain': a.use_domain, 'domain_dim': a.domain_dim, 'n_tags': n_tags,
        'seeds': a.seeds,
    }
    (a.out / 'config.json').write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding='utf-8')
    print('submission written:', a.out / 'submission.csv', flush=True)


if __name__ == '__main__':
    main()
