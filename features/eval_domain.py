# -*- coding: utf-8 -*-
"""A/B 对比: 有/无 ETCM 领域知识(性味归经+主治功效)在验证集上的 F1@5。

--domain-file 可指定 features/ 下不同标签矩阵, 对比不同知识版本:
  herb_domain_pure.npz  仅性味归经 (23 tags)
  herb_domain.npz       性味归经+主治功效 (155 tags)
"""
import argparse
import os
import random
import sys
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data import (load_data, load_name_vectors, load_herb_domain,
                  make_labels, pad_symptoms, split_train)
from model import HerbRecommender
from metrics import f1_at_5


@torch.inference_mode()
def predict(model, features, user_ids, batch_size, device):
    model.eval()
    preds = {}
    for start in range(0, len(user_ids), batch_size):
        ids = user_ids[start:start + batch_size]
        scores = model(pad_symptoms(features, ids, device)).cpu().numpy()
        ranked = np.argsort(-scores, axis=1, kind='stable')[:, :5]
        preds.update({uid: row.tolist() for uid, row in zip(ids, ranked)})
    return preds


def train_and_eval(features, labels, train_ids, val_ids, herbs,
                   symptom_names, herb_names, herb_domain, n_tags, args, device):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    model = HerbRecommender(symptom_names, herb_names, args.dim,
                            herb_domain=herb_domain, n_tags=n_tags,
                            domain_dim=args.domain_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    x_train = pad_symptoms(features, train_ids, device)
    truth = {uid: sorted(labels[uid]) for uid in val_ids}
    rng = np.random.default_rng(args.seed)
    best = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        indices = rng.permutation(len(train_ids))
        for start in range(0, len(indices), args.batch_size):
            batch = indices[start:start + args.batch_size]
            uids = [train_ids[int(i)] for i in batch]
            logits = model(x_train[torch.as_tensor(batch, device=device)])
            target = make_labels(uids, labels, len(herbs), device)
            loss = loss_fn(logits, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch % 10 == 0 or epoch == args.epochs:
            p = predict(model, features, val_ids, args.batch_size, device)
            score = f1_at_5(p, truth)
            best = max(best, score)
            print(f'  epoch {epoch}: f1@5={score:.5f}', flush=True)
    p = predict(model, features, val_ids, args.batch_size, device)
    return f1_at_5(p, truth), best


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--dim', type=int, default=32)
    p.add_argument('--domain-dim', type=int, default=32)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--device', default='cpu')
    p.add_argument('--domain-file', default='herb_domain.npz',
                   help='features/ 下的标签矩阵文件名 (A/B 时可指定不同版本)')
    p.add_argument('--skip-baseline', action='store_true',
                   help='跳过无 domain 的 baseline (只评估指定 domain 文件)')
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    device = args.device

    features, labels, test, herbs, symptoms = load_data(ROOT / 'data')
    train_ids, val_ids = split_train(labels, ratio=0.1, seed=args.seed)
    print(f'train={len(train_ids)} val={len(val_ids)} herbs={len(herbs)}', flush=True)
    symptom_names = load_name_vectors(ROOT / 'features' / 'symptom_bge.npz', symptoms, 'symptom_ids', 'symptom_names')
    herb_names = load_name_vectors(ROOT / 'features' / 'herb_bge.npz', herbs, 'item_ids', 'herb_names')
    domain_path = ROOT / 'features' / args.domain_file
    herb_domain, n_tags = load_herb_domain(domain_path, herbs)
    print(f'ETCM tags={n_tags} file={args.domain_file}', flush=True)

    b_final, b_best = 0.0, 0.0
    if not args.skip_baseline:
        print('=== baseline (no domain) ===', flush=True)
        b_final, b_best = train_and_eval(features, labels, train_ids, val_ids, herbs,
                                         symptom_names, herb_names, None, 0, args, device)
        print(f'BASELINE final={b_final:.5f} best={b_best:.5f}', flush=True)

    print('=== +ETCM domain ===', flush=True)
    d_final, d_best = train_and_eval(features, labels, train_ids, val_ids, herbs,
                                     symptom_names, herb_names, herb_domain, n_tags, args, device)
    print(f'DOMAIN   final={d_final:.5f} best={d_best:.5f}', flush=True)
    if not args.skip_baseline:
        print(f'DELTA final={d_final - b_final:+.5f} best={d_best - b_best:+.5f}', flush=True)


if __name__ == '__main__':
    main()
