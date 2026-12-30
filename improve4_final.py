# -*- coding: utf-8 -*-
"""improve4_final.py —— 用 listwise+软标签损失生成最终提交。

依据: id段 3-seed 集成验证 (listwise_ensemble_results.json):
  lw_soft_l03_g2_t15 = 0.23763(a0.10) / 0.23781(a0.15)
  bce_soft_l03(参照) = 0.23453  → 候选明确更优 +0.0031

流程: 全量27012训练 -> 每seed(lw focal γ2 τ1.5 + 软标签λ0.3, 150ep const-lr)
      -> sym-kNN k3 w0.1 平滑 -> raw logits 多seed平均 -> 频率校准 -> Top5

用法:
  python improve4_final.py --seeds 2026 42 0 --epochs 150 --alpha 0.15 \
      --out result_improve4
"""
import argparse, json, os
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch

from data import load_data, load_name_vectors, write_submission, make_labels, pad_symptoms
from improve1_eval import seed_all, build_frequency, combo_freq
from improve1_final import raw_scores_base, calibrated_rank
from sym_smooth import build_sym_neighbors, smooth_symptom_embeddings
from listwise_honest import make_loss
from model import HerbRecommender

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seeds', type=int, nargs='+', default=[2026, 42, 0])
    p.add_argument('--epochs', type=int, default=150)
    p.add_argument('--lam', type=float, default=0.3)
    p.add_argument('--gamma', type=float, default=2.0)
    p.add_argument('--tau', type=float, default=1.5)
    p.add_argument('--alpha', type=float, default=0.15)
    p.add_argument('--beta', type=float, default=2.0)
    p.add_argument('--smooth-k', type=int, default=3)
    p.add_argument('--smooth-w', type=float, default=0.1)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--out', type=Path, default=ROOT / 'result_improve4')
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

    freq = build_frequency(features, labels, all_train, n_herb, a.beta)
    log_g = freq['log_g']
    cache = {u: torch.from_numpy(combo_freq(freq, features, u, n_herb)).to(device) for u in all_train}
    nb, wts = build_sym_neighbors(sv, k=a.smooth_k)

    print(f'FULL train={len(all_train)} test={len(test_ids)} epochs={a.epochs} seeds={a.seeds} '
          f'loss=lw lam={a.lam} gamma={a.gamma} tau={a.tau} alpha={a.alpha}', flush=True)

    loss_fn = make_loss('lw', a.lam, a.gamma, a.tau)
    raws = []
    for seed in a.seeds:
        seed_all(seed)
        x = pad_symptoms(features, all_train, device)
        model = HerbRecommender(sv, hv, 32).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        rng = np.random.default_rng(seed)
        for ep in range(1, a.epochs + 1):
            model.train(); idx = rng.permutation(len(all_train)); tot = 0.0
            for st in range(0, len(idx), 256):
                b = idx[st:st + 256]
                uids = [all_train[int(i)] for i in b]
                logit = model(x[torch.as_tensor(b, device=device)])
                hard = make_labels(uids, labels, n_herb, device)
                soft = torch.stack([cache[u] for u in uids])
                loss = loss_fn(logit, hard, soft)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                tot += loss.item() * len(b)
            if ep % 50 == 0:
                print(f'  seed={seed} ep{ep} loss={tot/len(all_train):.5f}', flush=True)
        smooth_symptom_embeddings(model, nb, wts, w=a.smooth_w)
        raws.append(raw_scores_base(model, features, test_ids, device))
        print(f'  seed={seed} done', flush=True)

    avg_raw = np.mean(raws, axis=0)
    rank = calibrated_rank(avg_raw, log_g, a.alpha)
    preds = {u: [int(h) for h in rank[i][:5]] for i, u in enumerate(test_ids)}

    a.out.mkdir(parents=True, exist_ok=True)
    write_submission(a.out / 'submission.csv', preds)
    cfg = {
        'method': ('listwise-focal + soft-label + freq-calibration + const-lr '
                   '+ sym-kNN smooth + multiseed ensemble'),
        'loss': 'listwise', 'lam': a.lam, 'gamma': a.gamma, 'tau': a.tau,
        'epochs': a.epochs, 'alpha': a.alpha, 'beta': a.beta,
        'lr': 0.001, 'weight_decay': 0.0,
        'smooth_k': a.smooth_k, 'smooth_w': a.smooth_w,
        'use_domain': 'none', 'domain_dim': 0, 'n_tags': 0,
        'seeds': a.seeds,
        'val_id_segment': {
            'bce_soft_l03_ensemble': 0.23453,
            'lw_soft_l03_g2_t15_ensemble_a0.10': 0.23763,
            'lw_soft_l03_g2_t15_ensemble_a0.15': 0.23781,
        },
    }
    (a.out / 'config.json').write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding='utf-8')
    print('submission written:', a.out / 'submission.csv', flush=True)


if __name__ == '__main__':
    main()
