"""hetero_ensemble.py —— 异质集成：融合错误模式不同的多个配置。

与"同配置多 seed"失败不同，这里集成的是不同损失/不同领域增强的配置：
  A flw_g4_dom155  155标签 focal-listwise γ=4
  B flw_g2_dom155  155标签 focal-listwise γ=2
  C lw_nodom       无增强 纯 listwise

多折 CV 显示三者势均力敌(0.22024/0.22022/0.21856)且逐折各有胜负 → 适合集成。

阶段1：诚实 id-segment 划分上比较单配置 / 等权 logits 平均 / 等权排序融合 /
       权重网格，选融合方式。设最小增益门槛，避免单折噪声过拟合。
阶段2：全量数据重训各配置，按阶段1选定的融合方式输出 submission.csv。
"""
import argparse
import itertools
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import honest_compare as H
import v5_domain as V
from data import load_data, load_name_vectors, load_herb_domain, write_submission
from metrics import f1_at_5

ROOT = Path(__file__).resolve().parent

CONFIGS = [
    ('flw_g4_dom155', 'flw_g4',  'herb_domain.npz'),
    ('flw_g2_dom155', 'flw_g2',  'herb_domain.npz'),
    ('lw_nodom',      'lw',      None),
]


def prep(features, labels, test, herbs, symptoms, data_dir, feat_dir):
    sv = load_name_vectors(feat_dir / 'symptom_bge.npz', symptoms, 'symptom_ids', 'symptom_names')
    hv = load_name_vectors(feat_dir / 'herb_bge.npz', herbs, 'item_ids', 'herb_names')
    doms = {}
    for _, _, f in CONFIGS:
        if f is not None:
            doms[f] = load_herb_domain(feat_dir / f, herbs)
    return sv, hv, doms


def domain_for(doms, fname):
    return doms[fname] if fname is not None else (None, 0)


def config_logits(features, labels, train_ids, target_ids, sv, hv, doms, args,
                  name, loss_name, domain_file, seeds):
    """训练某配置(多 seed)，返回 target 用户上的平均 logits [N,805]。"""
    dom, nt = domain_for(doms, domain_file)
    chunks = []
    for sd in seeds:
        t0 = time.time()
        model = H.train_one(features, labels, train_ids, sv, hv, args, sd, loss_name, dom, nt)
        chunks.append(V.logits_of(model, features, target_ids, args))
        print(f'    {name} seed={sd} ({time.time()-t0:.0f}s)', flush=True)
    return np.mean(chunks, axis=0)


def f1_from_logits(logits, user_ids, labels):
    preds = V.top5(logits, user_ids)
    return f1_at_5(preds, {u: sorted(labels[u]) for u in user_ids})


def rank_fusion(logit_list):
    """排序平均融合：每配置把 805 个分数转成名次，平均名次后取名次最小 top5（尺度无关）。"""
    ranks = np.argsort(np.argsort(-np.stack(logit_list), axis=2), axis=2).astype(np.float32)
    avg = ranks.mean(axis=0)
    # 返回伪分数：名次越小分数越高，方便复用 top5（argsort -score 取最小名次）
    return -avg


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--phase', type=int, choices=[1, 2], required=True)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--seeds', type=int, nargs='+', default=[2026, 42, 0])
    p.add_argument('--dim', type=int, default=32)
    p.add_argument('--domain-dim', type=int, default=32)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--device', default='cpu')
    p.add_argument('--val-ratio', type=float, default=0.1)
    p.add_argument('--output-dir', type=Path, default=ROOT / 'result_hetero')
    p.add_argument('--decision', type=Path, default=ROOT / 'hetero_decision.json')
    p.add_argument('--margin', type=float, default=0.0010,
                   help='集成须超过最佳单配置至少 margin 才被采纳')
    a = p.parse_args()

    V.torch.set_num_threads(a.threads)
    features, labels, test, herbs, symptoms = load_data(ROOT / 'data')
    sv, hv, doms = prep(features, labels, test, herbs, symptoms, ROOT / 'data', ROOT / 'features')
    args = SimpleNamespace(dim=a.dim, domain_dim=a.domain_dim, lr=a.lr,
                           batch_size=a.batch_size, epochs=a.epochs, device=a.device)

    if a.phase == 1:
        ids = sorted(labels)
        cut = int(len(ids) * (1 - a.val_ratio))
        ti, vi = ids[:cut], ids[cut:]
        print(f'阶段1 诚实划分: train={len(ti)} (id {ti[0]}..{ti[-1]}), '
              f'val={len(vi)} (id {vi[0]}..{vi[-1]})', flush=True)

        L = {}
        for name, loss_name, domain_file in CONFIGS:
            print(f'  训练配置 {name}...', flush=True)
            L[name] = config_logits(features, labels, ti, vi, sv, hv, doms, args,
                                    name, loss_name, domain_file, a.seeds)

        single = {name: f1_from_logits(L[name], vi, labels) for name, _, _ in CONFIGS}
        best_single = max(single, key=single.get)
        best_single_f1 = single[best_single]
        print('\n=== 单配置 ===', flush=True)
        for name in sorted(single, key=lambda k: -single[k]):
            print(f'  {name:16s} F1={single[name]:.5f}', flush=True)
        print(f'  最佳单配置: {best_single} {best_single_f1:.5f}', flush=True)

        names = [c[0] for c in CONFIGS]
        stack = np.stack([L[n] for n in names])  # [3, N, 805]

        # 等权 logits 平均
        eq_logit = stack.mean(axis=0)
        f1_eq = f1_from_logits(eq_logit, vi, labels)
        # 等权排序融合
        rk = rank_fusion([L[n] for n in names])
        f1_rk = f1_from_logits(rk, vi, labels)
        print('\n=== 等权融合 ===', flush=True)
        print(f'  logits平均 F1={f1_eq:.5f}  (delta vs best单={f1_eq-best_single_f1:+.5f})', flush=True)
        print(f'  排序平均   F1={f1_rk:.5f}  (delta vs best单={f1_rk-best_single_f1:+.5f})', flush=True)

        # 权重网格（步长 0.25）
        grid = []
        steps = [0.0, 0.25, 0.5, 0.75, 1.0]
        for w in itertools.product(steps, repeat=3):
            if abs(sum(w) - 1.0) < 1e-9:
                grid.append(w)
        best_grid = (best_single_f1, None, None)
        for w in grid:
            blended = sum(wi * stack[i] for i, wi in enumerate(w))
            f1 = f1_from_logits(blended, vi, labels)
            if f1 > best_grid[0]:
                best_grid = (f1, w, 'logit_grid')
        print(f'\n=== 权重网格最优 === F1={best_grid[0]:.5f} 权重={best_grid[1]} '
              f'(delta vs best单={best_grid[0]-best_single_f1:+.5f})', flush=True)

        # 决策：只有超过最佳单配置 margin 才采纳最优融合，否则退回等权 logits
        candidates = {
            'eq_logit': (f1_eq, {'type': 'eq_logit'}),
            'eq_rank': (f1_rk, {'type': 'eq_rank'}),
            'logit_grid': (best_grid[0], {'type': 'logit_grid', 'weights': best_grid[1]}),
        }
        viable = [(f1, k, meta) for k, (f1, meta) in candidates.items()
                  if f1 >= best_single_f1 + a.margin]
        if viable:
            f1, kind, meta = max(viable, key=lambda x: x[0])
            decision = {'adopt': True, 'fusion': kind, 'meta': meta,
                        'ensemble_f1': f1, 'best_single': best_single,
                        'best_single_f1': best_single_f1, 'margin': a.margin}
            print(f'\n>>> 采纳集成: {kind} F1={f1:.5f} (超最佳单配置 {f1-best_single_f1:+.5f})', flush=True)
        else:
            decision = {'adopt': False, 'fusion': None,
                        'reason': 'no fusion beats best single by margin',
                        'best_single': best_single, 'best_single_f1': best_single_f1,
                        'eq_logit_f1': f1_eq, 'eq_rank_f1': f1_rk,
                        'grid_f1': best_grid[0], 'margin': a.margin}
            print(f'\n>>> 不采纳集成：无融合超最佳单配置 {a.margin}。建议维持最佳单配置提交。', flush=True)

        decision['configs'] = [c[0] for c in CONFIGS]
        decision['seeds'] = a.seeds
        a.decision.write_text(json.dumps(decision, indent=2, ensure_ascii=False), encoding='utf-8')
        print(f'决策写入 {a.decision}', flush=True)

    else:  # phase 2
        if not a.decision.exists():
            raise FileNotFoundError('先运行 phase 1 生成决策文件')
        decision = json.loads(a.decision.read_text(encoding='utf-8'))
        if not decision.get('adopt'):
            raise SystemExit('阶段1 决策为不采纳集成；无需生成新提交。维持最佳单配置提交。')
        if a.output_dir.exists() and any(a.output_dir.iterdir()):
            raise FileExistsError('输出目录非空')
        a.output_dir.mkdir(parents=True, exist_ok=True)

        all_train = sorted(labels)
        test_ids = sorted(test)
        print(f'阶段2 全量训练: {len(all_train)} 用户, 融合={decision["fusion"]}', flush=True)
        L = {}
        for name, loss_name, domain_file in CONFIGS:
            print(f'  训练配置 {name}...', flush=True)
            L[name] = config_logits(features, labels, all_train, test_ids, sv, hv, doms, args,
                                    name, loss_name, domain_file, a.seeds)

        names = [c[0] for c in CONFIGS]
        meta = decision['meta']
        if meta['type'] == 'eq_logit':
            final = np.mean([L[n] for n in names], axis=0)
        elif meta['type'] == 'eq_rank':
            final = rank_fusion([L[n] for n in names])
        elif meta['type'] == 'logit_grid':
            stack = np.stack([L[n] for n in names])
            final = sum(w * stack[i] for i, w in enumerate(meta['weights']))
        else:
            raise ValueError(f'未知融合方式 {meta["type"]}')

        preds = V.top5(final, test_ids)
        out = a.output_dir / 'submission.csv'
        write_submission(out, preds)
        summary = {'fusion': decision['fusion'], 'meta': meta,
                   'configs': names, 'seeds': a.seeds, 'epochs': a.epochs,
                   'submission_distinct': V.diversity(preds),
                   'phase1_ensemble_f1': decision['ensemble_f1'],
                   'phase1_best_single_f1': decision['best_single_f1']}
        (a.output_dir / 'summary.json').write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
        print(f'\n提交写入 {out}  多样性={V.diversity(preds)}', flush=True)


if __name__ == '__main__':
    main()
