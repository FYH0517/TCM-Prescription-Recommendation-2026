# -*- coding: utf-8 -*-
"""build_lookup_submission.py —— 梯队3：纯 lookup 记忆生成最终提交。

全量训练处方构造记忆 → 测试集打分排序 → Top5 提交。
验证集 F1@5 (id段5-seed): 0.24462 (η=0.3, β=2)。
"""
from pathlib import Path
import json

from data import load_data, write_submission
from lookup_memory import build_memory, score, rank_top5

ROOT = Path(r'F:\Users\Lenovo\Desktop\2026Project\Herb_Recommendation_2026')


def main():
    features, labels, test, herbs, symptoms = load_data(ROOT / 'data')
    all_train = sorted(labels)
    test_ids = sorted(test)
    mem = build_memory(features, labels, all_train, len(symptoms), len(herbs), beta=2.0)
    sc = score(mem, features, test_ids, len(herbs), eta=0.3)
    rk = rank_top5(sc, 5)
    preds = {u: [int(h) for h in rk[i]] for i, u in enumerate(test_ids)}

    out = ROOT / 'result_lookup'
    out.mkdir(parents=True, exist_ok=True)
    write_submission(out / 'submission.csv', preds)
    cfg = {
        'method': 'symptom-combo lookup memory + NB hybrid (zero-training)',
        'beta': 2.0, 'eta': 0.3,
        'n_combos': len(mem['combo_cnt']), 'n_train': len(all_train),
        'test_hit_rate': round(sum(tuple(sorted(set(features[u]))) in mem['combo_cnt'] for u in test_ids) / len(test_ids), 4),
        'val_f1_3seed': {'2026': 0.24561, '42': 0.23726, '0': 0.24615},
    }
    (out / 'config.json').write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'submission: {out / "submission.csv"}  rows={len(preds)}  hit={cfg["test_hit_rate"]}')


if __name__ == '__main__':
    main()
