"""改进实验（第 1–5 项）。不修改 matching.py；需要笔记本 1 生成的 intermediate/。
不使用嵌入向量和 Kev。每一轮的所有选择只用该轮 Train 的答案。"""
import numpy as np
import pandas as pd
from recordlinkage.index import Block, SortedNeighbourhood
from recordlinkage.preprocessing import phonetic

import matching as mt


def _sorted_join(x, y):
    t = sorted(v for v in (x, y) if isinstance(v, str) and v.strip())
    return " ".join(t) if t else np.nan


def screening_combos(a, b, use_ssn=True):
    """与笔记本 1 相同的 11 个初筛方案；use_ssn=False 时去掉社保号分块。"""
    def keys_of(df):
        out = df.copy()
        out["name_key"] = [_sorted_join(g, s) for g, s in zip(df["given_name"], df["surname"])]
        for m in ("soundex", "nysiis"):
            g, s = phonetic(df["given_name"], m), phonetic(df["surname"], m)
            out[f"{m}_g"], out[f"{m}_s"] = g, s
            out[f"{m}_pair"] = [_sorted_join(x, y) for x, y in zip(g, s)]
        return out

    ka, kb = keys_of(a), keys_of(b)
    cache = {}

    def block(col):
        return ("B", col, None)

    def sn(col, w):
        return ("S", col, w)

    def run(spec):
        if spec not in cache:
            kind, col, w = spec
            alg = Block(left_on=col, right_on=col) if kind == "B" else \
                SortedNeighbourhood(left_on=col, right_on=col, window=w)
            cache[spec] = np.unique(mt.pair_keys(alg.index(ka, kb), a.index, b.index))
        return cache[spec]

    exact = [block("postcode"), block("date_of_birth")] + ([block("soc_sec_id")] if use_ssn else [])
    name_rules = [
        ("基础：SN 姓 + SN 名 (w=5)", [sn("surname", 5), sn("given_name", 5)]),
        ("A：SN 姓名键 (w=5)", [sn("name_key", 5)]),
        ("A：SN 姓名键 (w=3)", [sn("name_key", 3)]),
        ("B：SN 姓 + SN 名 (w=3)", [sn("surname", 3), sn("given_name", 3)]),
        ("C：Soundex 姓 + 名", [block("soundex_s"), block("soundex_g")]),
        ("C：NYSIIS 姓 + 名", [block("nysiis_s"), block("nysiis_g")]),
        ("C：Soundex 姓名对", [block("soundex_pair")]),
        ("C：NYSIIS 姓名对", [block("nysiis_pair")]),
        ("A+C：姓名键 w=5 + Soundex 对", [sn("name_key", 5), block("soundex_pair")]),
        ("A+C：姓名键 w=3 + Soundex 对", [sn("name_key", 3), block("soundex_pair")]),
        ("只有精确键", []),
    ]
    return {name: np.unique(np.concatenate([run(s) for s in exact + rules])) for name, rules in name_rules}


def choose_with_floor(combos, true_train, floor):
    """第 2 项：Train 完整度达到 floor 的方案里取候选最少的；都达不到时取完整度最高的。"""
    pc = {n: np.isin(true_train, k).mean() for n, k in combos.items()}
    ok = [n for n in combos if pc[n] >= floor]
    if not ok:
        ok = [n for n in combos if pc[n] == max(pc.values())]
    return min(ok, key=lambda n: len(combos[n]))


def segment_fuzzy(df, types, min_len=5):
    """第 4 项：精确后缀认不出时，接受与唯一一个类型 Damerau-Levenshtein 距离为 1 的后缀。"""
    from jellyfish import damerau_levenshtein_distance as dist
    out = mt.segment_address(df, types)
    todo = out.index[out["full"].notna() & out["type"].isna()]
    for i in todo:
        full, hits = out.at[i, "full"], {}
        for t in types:
            if len(t) < min_len:
                continue
            for n in (len(t), len(t) + 1, len(t) - 1):
                if len(full) > n and dist(full[-n:], t) == 1:
                    hits[t] = n
                    break
        if len(hits) == 1:
            t, n = next(iter(hits.items()))
            out.at[i, "type"], out.at[i, "name"] = t, full[:-n]
    return out


def address_scores(pairs, a, b, types, spaceless, fuzzy):
    seg = segment_fuzzy if fuzzy else mt.segment_address
    left, right = seg(a, types), seg(b, types)
    names = mt.jw_pairs(pairs, left["name"], right["name"])
    suffix = mt.jw_pairs(pairs, left["type"], right["type"])
    ta = left["type"].reindex(pairs.get_level_values(0)).to_numpy()
    tb = right["type"].reindex(pairs.get_level_values(1)).to_numpy()
    known = pd.notna(ta) & pd.notna(tb) & ~np.isnan(names)
    return np.where(known & (ta == tb), names, np.where(known, names * suffix, spaceless))


def one_to_one(keys, pred, score, n_b):
    """第 3 项：按分数从高到低贪心保留，每条 A、每条 B 最多用一次。"""
    keep = np.zeros_like(pred)
    used_a, used_b = set(), set()
    idx = np.flatnonzero(pred)
    for i in idx[np.argsort(-score[idx], kind="stable")]:
        a, b = divmod(int(keys[i]), n_b)
        if a not in used_a and b not in used_b:
            keep[i] = True
            used_a.add(a)
            used_b.add(b)
    return keep


class Lab:
    def __init__(self, folder="intermediate"):
        self.a, self.b = mt.read_table("df_a", folder), mt.read_table("df_b", folder)
        gt = mt.ground_truth(self.a.index, self.b.index)
        self.truth = mt.pair_keys(pd.MultiIndex.from_frame(gt[["id_a", "id_b"]]), self.a.index, self.b.index)
        self.combos = {s: screening_combos(self.a, self.b, s) for s in (True, False)}
        self.base, self.addr = {}, {}

    def features(self, ssn, chosen):
        if (ssn, chosen) not in self.base:
            pairs = mt.make_pairs(self.combos[ssn][chosen], self.a.index, self.b.index)
            f = mt.compute_features(pairs, self.a, self.b)
            c1 = mt.jw_pairs(pairs, self.a["given_name"], self.b["surname"])
            c2 = mt.jw_pairs(pairs, self.a["surname"], self.b["given_name"])
            cross = np.nan_to_num(np.minimum(c1, c2))
            self.base[ssn, chosen] = f, cross, mt.spaceless_scores(pairs, self.a, self.b)
        return self.base[ssn, chosen]

    def run(self, seed, cross=False, floor=None, fuzzy=False, ssn=True, n_train=None, test_size=0.3):
        n_b, a = len(self.b), self.a.index
        in_test = mt.split_by_a(a, seed, test_size).to_numpy()
        train_ids = a[~in_test]
        if n_train is not None:
            order = np.random.default_rng([seed, 1]).permutation(len(train_ids))
            train_ids = train_ids[order[:n_train]]
        in_train = a.isin(train_ids)
        true_tr = self.truth[in_train[self.truth // n_b]]
        true_te = self.truth[in_test[self.truth // n_b]]
        combos = self.combos[ssn]
        chosen = mt.choose_screening(combos, true_tr) if floor is None else choose_with_floor(combos, true_tr, floor)
        keys = combos[chosen]
        base, cross_score, spaceless = self.features(ssn, chosen)
        types = mt.learn_address_types(self.a.loc[train_ids, "address_1"])
        key = ssn, chosen, tuple(types), fuzzy
        if key not in self.addr:
            self.addr[key] = address_scores(base.index, self.a, self.b, types, spaceless, fuzzy)
        fields = [c for c in mt.WEIGHTS if ssn or c != "soc_sec_id"]
        x = base[fields].copy()
        if cross:
            x["name_cross"] = cross_score
        tr, te = in_train[keys // n_b], in_test[keys // n_b]
        y = np.isin(keys, self.truth)
        versions = {"整串": base["address_1"].to_numpy(), "整串去空格": spaceless, "分情况": self.addr[key]}
        method, _ = mt.choose_address({k: v[tr] for k, v in versions.items()}, x[tr], y[tr], seed)
        x["address_1"] = versions[method]

        # M1b
        rule = [c for c in fields if c != "street_number"]
        agree = x[rule] >= 0.85
        if ssn:
            agree["soc_sec_id"] = x["soc_sec_id"] >= 0.60
        agree["postcode"] = x["postcode"] == 1
        counts = agree.sum(axis=1).to_numpy()
        k = max(range(1, len(rule) + 1), key=lambda k: (mt.metrics(counts[tr] >= k, y[tr], len(true_tr))["F1"], -k))
        weights = pd.Series(mt.WEIGHTS)[fields]
        weighted = ((x[fields] * weights).sum(axis=1) / weights.sum()).to_numpy()
        # M3
        model, t_lr, _, _ = mt.logistic(x, tr, te, y[tr], seed, len(true_tr))
        prob = model.predict_proba(x)[:, 1]

        rows = []
        for name, pred, score in [("M1b", counts >= k, counts + weighted / 10), ("M3", prob >= t_lr, prob)]:
            for unique in (False, True):
                p = one_to_one(keys, pred, score, n_b) if unique else pred
                st = mt.metrics(p[te], y[te], len(true_te))
                rows.append({"种子": seed, "方法": name, "一对一": unique, **st, "候选对": len(keys),
                             "初筛漏掉": len(true_te) - int(y[te].sum()), "初筛方案": chosen, "k": k,
                             "address_1": method})
        return rows
