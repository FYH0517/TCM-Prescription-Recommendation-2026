# -*- coding: utf-8 -*-
"""从 Zenodo TCM-MKG (源数据含 ETCM V2.0) 构建药品领域知识标签矩阵。

数据文件 (data/_etcm_backup/):
  D6_Chinese_herbal_pieces.tsv        CHP_ID -> 中文名 / 同义词 / 拼音
  D7_CHP_Medicinal_properties.tsv     CHP_ID -> 性/味/归经 (Therapeutic nature/Medicinal flavor/Meridian tropism)
  D3_CPM_TCMT.tsv                     中成药(CPM) -> 中医术语(治法/传统医学疾病等)  https://zenodo.org/records/15395588
  D4_CPM_CHP.tsv                      中成药(CPM) -> 草药饮片(CHP) 配方关系  https://zenodo.org/records/15395588

说明: Zenodo TCM-MKG 的 CHP(草药)层没有独立的 indication/功效字段, 故主治功效通过
      "草药→中成药→治法/疾病术语" 反推; ETCM v2.0 原生有 indication 字段但 API 长期不可达。

标签体系 (可通过 --no-indication 关闭功效标签, 退回纯性味归经):
  1) 性味归经: 直接来自 D7, 前缀 性:/味:/归:
  2) 主治功效 (indication): 草药→中成药(D4)→治法/疾病术语(D3) 反推
     - 只保留出现在 >= MIN_DF 味药中的术语 (高频、泛化), 类内按频率取 Top-K
     - 前缀 治:/病: 区分治法与传统医学疾病

对齐: 项目 805 味药名先精确匹配 D6 的 Chinese_herbal_pieces, 再匹配 Chinese_synonyms(按 |/ 分割)。

输出 features/herb_domain.npz:
  item_ids   : [805]
  herb_names : [805]
  domain_ids : [805, max_tags]  0=padding
  tag_names  : [n_tags]         tag_id i 对应 tag_names[i-1]
"""
import argparse
import collections
import csv
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ITEMS = os.path.join(ROOT, "data", "items.csv")
BK = os.path.join(ROOT, "data", "_etcm_backup")
D6 = os.path.join(BK, "D6_Chinese_herbal_pieces.tsv")
D7 = os.path.join(BK, "D7_CHP_Medicinal_properties.tsv")
D4 = os.path.join(BK, "D4_CPM_CHP.tsv")
D3 = os.path.join(BK, "D3_CPM_TCMT.tsv")
OUT = os.path.join(HERE, "herb_domain.npz")

# 功效标签筛选: 术语至少要出现在 MIN_DF 味药的配方中, 每味药每类最多取 TOP_K 个
MIN_DF = 20
TOP_K = 8
IND_GROUPS = {"治法": "治:", "传统医学疾病": "病:"}


def load_d6():
    rows = list(csv.DictReader(open(D6, encoding="utf-8"), delimiter="\t"))
    name2id, syn2id = {}, {}
    for r in rows:
        chp = r["CHP_ID"]
        nm = r["Chinese_herbal_pieces"].strip()
        if nm and nm not in name2id:
            name2id[nm] = chp
        for s in re.split(r"[|/]", r["Chinese_synonyms"] or ""):
            s = s.strip()
            if s and s not in syn2id:
                syn2id[s] = chp
    return name2id, syn2id


def load_d7():
    props = {}
    for r in csv.DictReader(open(D7, encoding="utf-8"), delimiter="\t"):
        props.setdefault(r["CHP_ID"], []).append((r["Class"], r["Medicinal_properties"].strip()))
    return props


def load_d3_d4():
    """返回 (chp -> [cpm]), (cpm -> [(group, term)])."""
    chp2cpms = collections.defaultdict(list)
    for r in csv.DictReader(open(D4, encoding="utf-8"), delimiter="\t"):
        chp2cpms[r["CHP_ID"]].append(r["CPM_ID"])
    cpm2terms = collections.defaultdict(set)
    for r in csv.DictReader(open(D3, encoding="utf-8"), delimiter="\t"):
        g = r["Chinese_group"]
        if g in IND_GROUPS and r["Chinese_term"]:
            cpm2terms[r["CPM_ID"]].add((g, r["Chinese_term"].strip()))
    return chp2cpms, cpm2terms


def make_tag(cls, value):
    """归一化成带类别前缀的标签名."""
    v = value.lower().strip()
    if cls == "Medicinal flavor":
        v = v.replace("medicinal", "").strip()
        return "味:" + v
    if cls == "Meridian tropism":
        v = v.replace("meridian", "").strip()
        return "归:" + v
    if cls == "Therapeutic nature":
        v = v.replace("therapeutic", "").strip()
        return "性:" + v
    return value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-indication", action="store_true",
                    help="关闭主治功效标签, 只保留性味归经 (A/B 对照用)")
    ap.add_argument("--min-df", type=int, default=MIN_DF,
                    help="功效术语至少出现在多少味药中 (默认 %d)" % MIN_DF)
    ap.add_argument("--top-k", type=int, default=TOP_K,
                    help="每味药每类功效最多取几个 (默认 %d)" % TOP_K)
    ap.add_argument("--out", default=None,
                    help="输出 npz 文件名(位于 features/ 下); 默认 herb_domain.npz")
    args = ap.parse_args()
    out_path = os.path.join(HERE, args.out) if args.out else OUT

    items = list(csv.DictReader(open(ITEMS, encoding="utf-8-sig")))
    herb_names = [r["herb_name"].strip() for r in items]
    item_ids = [int(r["item_id"]) for r in items]
    name2id, syn2id = load_d6()
    props = load_d7()

    # 药名 -> CHP_ID
    herb2chp = {name: name2id.get(name) or syn2id.get(name) for name in herb_names}

    # ---- 性味归经标签 ----
    base_tags = {}
    for name, chp in herb2chp.items():
        tags = []
        if chp is not None:
            for cls, val in props.get(chp, []):
                t = make_tag(cls, val)
                if t not in tags:
                    tags.append(t)
        base_tags[name] = tags

    # ---- 主治功效标签 (草药→中成药→治法/疾病术语) ----
    ind_tags = {name: [] for name in herb_names}
    if not args.no_indication:
        chp2cpms, cpm2terms = load_d3_d4()
        # 每味药的原始功效术语计数 (按该药参与方剂中术语出现的方剂数)
        raw = {}
        for name, chp in herb2chp.items():
            if chp is None:
                raw[name] = collections.Counter()
                continue
            cnt = collections.Counter()
            for cpm in chp2cpms.get(chp, []):
                for g, term in cpm2terms.get(cpm, []):
                    cnt[(g, term)] += 1
            raw[name] = cnt
        # 全局文档频率 df: 术语出现在多少味药中
        df = collections.Counter()
        for cnt in raw.values():
            for key in cnt:
                df[key] += 1
        kept = {k for k, v in df.items() if v >= args.min_df}
        print("功效术语: 总数=%d 保留(df>=%d)=%d" % (len(df), args.min_df, len(kept)))
        # 每味药每类(治法/疾病)按方剂共现频次取 Top-K
        for name in herb_names:
            by_group = collections.defaultdict(list)
            for (g, term), c in raw[name].items():
                if (g, term) in kept:
                    by_group[g].append((c, term))
            for g, items_ in by_group.items():
                items_.sort(key=lambda x: (-x[0], x[1]))
                for _, term in items_[:args.top_k]:
                    ind_tags[name].append(IND_GROUPS[g] + term)

    # 合并: 性味归经 + 主治功效
    per_herb = []
    miss = []
    for name in herb_names:
        tags = list(base_tags[name])
        for t in ind_tags[name]:
            if t not in tags:
                tags.append(t)
        if herb2chp[name] is None:
            miss.append(name)
        per_herb.append(tags)

    tag2id = {}
    for tags in per_herb:
        for t in tags:
            if t not in tag2id:
                tag2id[t] = len(tag2id) + 1
    tag_names = [""] * (len(tag2id) + 1)
    for t, i in tag2id.items():
        tag_names[i] = t

    max_tags = max((len(t) for t in per_herb), default=1)
    domain_ids = np.zeros((len(herb_names), max_tags), dtype=np.int64)
    for r, tags in enumerate(per_herb):
        for c, t in enumerate(tags):
            domain_ids[r, c] = tag2id[t]

    # 用固定长度 unicode 而非 object, 便于 allow_pickle=False 加载
    herb_arr = np.asarray(herb_names, dtype=np.str_)
    tag_arr = np.asarray(tag_names[1:], dtype=np.str_)
    np.savez(
        out_path,
        item_ids=np.asarray(item_ids, dtype=np.int64),
        herb_names=herb_arr,
        domain_ids=domain_ids,
        tag_names=tag_arr,
    )
    print("herbs=%d tags=%d max_tags/herb=%d matched=%d miss=%d indication=%s" %
          (len(herb_names), len(tag2id), max_tags, len(herb_names) - len(miss), len(miss),
           "off" if args.no_indication else "on"))
    print("miss sample:", miss[:20])
    print("tag sample:", tag_names[1:25])
    print("out=", out_path)


if __name__ == "__main__":
    main()
