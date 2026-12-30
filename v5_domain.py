"""v5_domain：在 ETCM 领域知识增强下重跑 v5 的 listwise focal + 温度调参。

与 v5_focal_temp.py 完全相同的损失网格与训练设置，唯一区别是：
  HerbRecommender 注入 herb_domain（性味归经/主治功效标签），走 model.py 的
  领域知识分支。--no-domain 可关闭以做 A/B 对比。

损失通式（805 维 logits 的 listwise softmax）：
    z    = logits / τ
    logp = log_softmax(z, dim=1);  p = exp(logp)
    L    = - Σ_{pos} (1-p_pos)^γ · logp_pos / npos
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from data import (load_data, load_name_vectors, load_herb_domain, make_labels,
                  pad_symptoms, write_submission, split_train)
from model import HerbRecommender
from metrics import f1_at_5


def parse_spec(spec):
    """'lw' | 'flw_g2' | 'lw_t05' | 'flw_g2_t15' -> (gamma, tau)"""
    gamma, tau = 0.0, 1.0
    for part in spec.split('_')[1:]:
        if part.startswith('g'):
            gamma = float(part[1:])
        elif part.startswith('t'):
            tau = float(part[1:]) / 10.0 if part[1:].isdigit() and len(part) > 2 else float(part[1:])
    return gamma, tau


def loss_fn_for(spec):
    gamma, tau = parse_spec(spec)

    def _loss(logits, target):
        z = logits / tau
        logp = F.log_softmax(z, dim=1)
        npos = target.sum(1).clamp(min=1)
        if gamma == 0:
            return -(target * logp).sum(1).div(npos).mean()
        p = logp.exp()
        w = (1.0 - p).pow(gamma)
        return -(target * w * logp).sum(1).div(npos).mean()

    return _loss


def new_model(symptom_names, herb_names, args, herb_domain, n_tags):
    return HerbRecommender(symptom_names, herb_names, args.dim,
                           herb_domain=herb_domain, n_tags=n_tags,
                           domain_dim=args.domain_dim).to(args.device)


# ---------------------------------------------------------------------------
def train_one(features, labels, train_ids, symptom_names, herb_names, args,
              seed, spec, herb_domain, n_tags):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if args.device == 'cuda':
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)

    model = new_model(symptom_names, herb_names, args, herb_domain, n_tags)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = loss_fn_for(spec)
    rng = np.random.default_rng(seed)
    x_train = pad_symptoms(features, train_ids, args.device)

    model.train()
    for _ in range(1, args.epochs + 1):
        perm = rng.permutation(len(train_ids))
        for start in range(0, len(perm), args.batch_size):
            batch = perm[start:start + args.batch_size]
            uids = [train_ids[int(i)] for i in batch]
            logits = model(x_train[torch.as_tensor(batch, dtype=torch.long,
                                                   device=args.device)])
            target = make_labels(uids, labels, len(herb_names), args.device)
            loss = loss_fn(logits, target)
            if not torch.isfinite(loss):
                raise ValueError(f'{spec}: 训练损失含 NaN/Inf')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model


@torch.inference_mode()
def logits_of(model, features, user_ids, args):
    model.eval()
    chunks = []
    for start in range(0, len(user_ids), args.batch_size):
        ids = user_ids[start:start + args.batch_size]
        chunks.append(model(pad_symptoms(features, ids, args.device)).cpu().numpy())
    return np.vstack(chunks)


def top5(scores, user_ids):
    ranked = np.argsort(-scores, axis=1, kind='stable')[:, :5]
    return {uid: row.tolist() for uid, row in zip(user_ids, ranked)}


def diversity(preds):
    return len(set(tuple(v) for v in preds.values()))


# ---------------------------------------------------------------------------
def run(args):
    if min(args.epochs, args.batch_size, args.threads, args.dim) <= 0 or args.lr <= 0:
        raise ValueError('轮数/批量/线程/维度/学习率必须为正')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError('结果目录非空，请用 --output-dir 指定新目录')

    torch.set_num_threads(args.threads)
    features, labels, test, herbs, symptoms = load_data(args.data_dir)
    symptom_names = load_name_vectors(args.features_dir / 'symptom_bge.npz', symptoms,
                                      'symptom_ids', 'symptom_names')
    herb_names = load_name_vectors(args.features_dir / 'herb_bge.npz', herbs,
                                   'item_ids', 'herb_names')

    herb_domain, n_tags = None, 0
    if not args.no_domain:
        domain_path = args.features_dir / args.domain_file
        herb_domain, n_tags = load_herb_domain(domain_path, herbs)
        print(f'领域知识: {args.domain_file}, tags={n_tags}', flush=True)
    else:
        print('领域知识: 关闭 (--no-domain)', flush=True)

    all_train = sorted(labels)
    test_ids = sorted(test)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f'数据: 训练 {len(all_train)} | 测试 {len(test_ids)} | 候选药 {len(herbs)}',
          flush=True)

    # ---------- 阶段 1：横比 ----------
    tr_ids, va_ids = split_train(labels, args.val_ratio, args.seed)
    va_truth = {u: sorted(labels[u]) for u in va_ids}
    print(f'\n[阶段1] 领域增强下 listwise 超参对比：训练 {len(tr_ids)} / 验证 {len(va_ids)}',
          flush=True)
    results = []
    for spec in args.specs:
        gamma, tau = parse_spec(spec)
        t0 = time.time()
        m = train_one(features, labels, tr_ids, symptom_names, herb_names,
                      args, args.seed, spec, herb_domain, n_tags)
        preds = top5(logits_of(m, features, va_ids, args), va_ids)
        f1 = f1_at_5(preds, va_truth)
        div = diversity(preds)
        results.append({'spec': spec, 'gamma': gamma, 'tau': tau,
                        'val_f1': f1, 'distinct': div, 'seconds': time.time() - t0})
        print(f'  {spec:12s} γ={gamma:g} τ={tau:g} val F1={f1:.6f} '
              f'多样性={div:4d} ({time.time()-t0:.0f}s)', flush=True)

    baseline_f1 = next(r['val_f1'] for r in results if r['spec'] == 'lw')
    for r in results:
        r['delta_vs_lw'] = r['val_f1'] - baseline_f1
    best = max(results, key=lambda r: (r['val_f1'], r['distinct']))
    print(f'  -> 最优: {best["spec"]} (γ={best["gamma"]:g}, τ={best["tau"]:g}) '
          f'val F1={best["val_f1"]:.6f} (相对 lw {best["delta_vs_lw"]:+.6f})',
          flush=True)

    # ---------- 阶段 2：全量数据多 seed 出提交 ----------
    print(f'\n[阶段2] 全量训练，spec={best["spec"]}，seeds={args.final_seeds}',
          flush=True)
    test_logits = []
    for seed in args.final_seeds:
        t0 = time.time()
        m = train_one(features, labels, all_train, symptom_names, herb_names,
                      args, seed, best['spec'], herb_domain, n_tags)
        test_logits.append(logits_of(m, features, test_ids, args))
        print(f'  seed={seed} 完成 ({time.time()-t0:.0f}s)', flush=True)

    avg_test = np.mean(test_logits, axis=0)
    predictions = top5(avg_test, test_ids)
    out = args.output_dir / 'submission.csv'
    write_submission(out, predictions)
    print(f'  提交文件: {out}  多样性={diversity(predictions)}', flush=True)

    summary = {
        'domain_file': None if args.no_domain else args.domain_file,
        'n_tags': n_tags,
        'comparison': results,
        'best_spec': best['spec'],
        'best_gamma': best['gamma'],
        'best_tau': best['tau'],
        'final_seeds': args.final_seeds,
        'submission_distinct': diversity(predictions),
    }
    (args.output_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print('\n完成。', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='v5_domain：领域增强下 listwise focal + 温度调参')
    p.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    p.add_argument('--features-dir', type=Path, default=ROOT / 'features')
    p.add_argument('--output-dir', type=Path, default=ROOT / 'result_v5_domain')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--domain-file', default='herb_domain.npz',
                   help='features/ 下标签矩阵: herb_domain.npz(155标签) 或 herb_domain_pure.npz(23标签)')
    p.add_argument('--no-domain', action='store_true', help='关闭领域知识增强(A/B)')
    p.add_argument('--domain-dim', type=int, default=32)
    p.add_argument('--specs', nargs='+',
                   default=['lw', 'flw_g2', 'flw_g4', 'lw_t05', 'lw_t15', 'lw_t20',
                            'flw_g2_t07', 'flw_g2_t15'])
    p.add_argument('--final-seeds', type=int, nargs='+', default=[2026, 42, 0])
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--dim', type=int, default=32)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--val-ratio', type=float, default=0.1)
    run(p.parse_args())
