# -*- coding: utf-8 -*-
"""single_final.py —— 用 tail_match 验证胜出的 single10 配置生成全量提交。

配置(与 tail_holdout_eval.py 的 single10 完全同构)：
  单塔 multi-hot(390) -> MLP(1024, drop0.2) -> 805 logits
  损失 = listwise focal(lam0.3, gamma2.0, tau1.5) + 软标签(beta2.0)
  10 epochs, Adam lr0.001, batch256, 无平滑
  推理 = 3 seed(2026/42/0) raw logits 平均 -> alpha=0 排序 -> Top5

训练用全部 27012 条(train id 0..27011)，预测 test(id 27012..33764)。
输出: result_single_final/submission.csv + config.json
"""
import argparse, json, os
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch

from data import load_data, load_name_vectors
from improve1_eval import seed_all, build_frequency, combo_freq
from improve1_final import calibrated_rank
from listwise_honest import make_loss
from single_tower_eval import SingleTower, build_feat

ROOT = Path(__file__).resolve().parent


def train_return_raw(features, labels, sv, n_herb, n_sym, train_ids, test_ids,
                     device, epochs, seed, freq):
    seed_all(seed)
    ftr = build_feat(features, sv, train_ids, 'mh', n_sym).to(device)
    fte = build_feat(features, sv, test_ids, 'mh', n_sym).to(device)
    model = SingleTower(ftr.shape[1], n_herb, 1024, 0.2).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    cache = {u: torch.from_numpy(combo_freq(freq, features, u, n_herb)).to(device)
             for u in train_ids}
    loss_fn = make_loss('lw', 0.3, 2.0, 1.5)
    rng = np.random.default_rng(seed)
    for ep in range(1, epochs + 1):
        model.train(); idx = rng.permutation(len(train_ids)); tot = 0.0
        for st in range(0, len(idx), 256):
            b = idx[st:st + 256]
            uids = [train_ids[int(i)] for i in b]
            logit = model(ftr[torch.as_tensor(b, device=device)])
            hard = torch.zeros((len(b), n_herb), device=device)
            for j, u in enumerate(uids):
                hard[j, list(labels[u])] = 1.0
            soft = torch.stack([cache[u] for u in uids])
            loss = loss_fn(logit, hard, soft)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        print(f'  seed{seed} ep{ep} loss={tot/len(train_ids):.5f}', flush=True)
    model.eval()
    with torch.no_grad():
        return model(fte).cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seeds', type=int, nargs='+', default=[2026, 42, 0])
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--alpha', type=float, default=0.0)
    p.add_argument('--beta', type=float, default=2.0)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--out', type=Path, default=ROOT / 'result_single_final')
    a = p.parse_args()

    device = 'cpu'
    torch.set_num_threads(a.threads)
    torch.use_deterministic_algorithms(True)

    features, labels, test, herbs, symptoms = load_data(ROOT / 'data')
    # name vectors 仅需 symptom 侧(单塔不用 hv)，但保持加载以防未来扩展
    sv = load_name_vectors(ROOT / 'features/symptom_bge.npz', symptoms,
                           'symptom_ids', 'symptom_names')
    n_herb, n_sym = len(herbs), len(symptoms)
    train_ids = sorted(labels)
    test_ids = sorted(test)
    print(f'full train={len(train_ids)} test={len(test_ids)} seeds={a.seeds} '
          f'epochs={a.epochs} alpha={a.alpha}', flush=True)

    freq = build_frequency(features, labels, train_ids, n_herb, a.beta)
    log_g = freq['log_g']

    raws = []
    for seed in a.seeds:
        raw = train_return_raw(features, labels, sv, n_herb, n_sym, train_ids,
                               test_ids, device, a.epochs, seed, freq)
        raws.append(raw)
    avg = np.mean(raws, axis=0)
    rank = calibrated_rank(avg, log_g, a.alpha)
    preds = {u: [int(h) for h in rank[i][:5]] for i, u in enumerate(test_ids)}

    a.out.mkdir(parents=True, exist_ok=True)
    # 用 data.write_submission 保证格式一致
    from data import write_submission
    write_submission(a.out / 'submission.csv', preds)
    cfg = {
        'method': 'single-tower multi-hot MLP (listwise focal + soft label) '
                  '+ multiseed raw ensemble, no calibration',
        'model': 'SingleTower(390->1024,drop0.2->805)',
        'loss': 'listwise focal lam=0.3 gamma=2.0 tau=1.5',
        'beta': a.beta, 'epochs': a.epochs, 'lr': 0.001, 'batch': 256,
        'alpha': a.alpha, 'seeds': a.seeds,
        'smooth': False,
        'val_protocol': 'tail_match (train id 20259..27011 holdout), '
                        'single10 3seed ensemble F1@5 a0=0.22641',
        'n_train': len(train_ids), 'n_test': len(test_ids), 'n_herb': n_herb,
    }
    (a.out / 'config.json').write_text(
        json.dumps(cfg, indent=2, ensure_ascii=False), encoding='utf-8')
    print('submission written:', a.out / 'submission.csv', flush=True)


if __name__ == '__main__':
    main()
