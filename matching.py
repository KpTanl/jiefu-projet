import json
import os
import re
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import recordlinkage
import requests
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict

MIN_TYPE_COUNT = 3
LOW, HIGH = 0.05, 0.95
WEIGHTS = {
    "given_name": 1.5, "surname": 1.5, "street_number": 1.0,
    "address_1": 1.0, "address_2": 0.5, "suburb": 1.0,
    "postcode": 1.0, "state": 0.5, "date_of_birth": 2.0, "soc_sec_id": 3.0,
}
RULE_FIELDS = [field for field in WEIGHTS if field != "street_number"]
METHODS = {
    "M1a": "固定计数规则", "M1b": "训练集计数规则",
    "M2a": "固定加权和", "M2b": "训练集加权和",
    "M3": "逻辑回归", "M4": "逻辑回归 + 嵌入",
    "M5a": "M3 + Kev zero-shot", "M5b": "M3 + Kev few-shot",
}
JUDGES = {"K0": "M5a", "K2": "M5b"}


class LMStudio:
    def __init__(self):
        port = int(os.getenv("LM_STUDIO_PORT", "1234"))
        self.url = f"http://127.0.0.1:{port}/v1"
        self.session = requests.Session()
        self.session.trust_env = False
        if token := os.getenv("LM_API_TOKEN"):
            self.session.headers["Authorization"] = f"Bearer {token}"

    def request(self, endpoint, payload=None):
        try:
            response = self.session.request(
                "GET" if payload is None else "POST", f"{self.url}/{endpoint}",
                json=payload, timeout=(5, 180), allow_redirects=False,
            )
        except requests.ConnectionError as exc:
            raise ConnectionError(f"无法连接 {self.url}，请在 LM Studio 的 Developer 中启动本地服务") from exc
        if response.status_code in (401, 403):
            raise PermissionError("请检查 LM Studio 的访问权限和 LM_API_TOKEN")
        if response.status_code in (404, 501) and endpoint == "systemone":
            raise RuntimeError("请确认 LM Studio 支持 /v1/systemone，且已加载 Kev-0.8B 决策模型")
        response.raise_for_status()
        return response.json()

    def model_id(self, name, variable):
        if identifier := os.getenv(variable):
            return identifier
        models = [m["id"] for m in self.request("models")["data"]]
        matches = [model for model in models if name.lower() in model.lower()]
        if len(matches) != 1:
            raise ValueError(f"请在 LM Studio 加载 {name}，或用 {variable} 指定模型 ID。可见模型 {models}")
        return matches[0]

    def embed(self, texts, model, batch_size=64):
        vectors = np.empty((len(texts), 384), dtype=np.float32)
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            result = self.request("embeddings", {"model": model, "input": batch})
            rows = sorted(result["data"], key=lambda row: row["index"])
            if [r["index"] for r in rows] != list(range(len(batch))):
                raise ValueError("LM Studio 返回的嵌入索引与输入记录不一致")
            values = np.asarray([r["embedding"] for r in rows], dtype=np.float32)
            if values.shape != (len(batch), 384):
                raise ValueError(f"期望 MiniLM 的 384 维向量，实际维度为 {values.shape}")
            norms = np.linalg.norm(values, axis=1, keepdims=True)
            if not np.isfinite(norms).all() or (norms == 0).any():
                raise ValueError("MiniLM 返回了无效向量")
            vectors[start:start + len(batch)] = values / norms
        return vectors


def ground_truth(a, b):
    def entities(index, name):
        return pd.DataFrame({name: index, "entity_id": index.str.extract(r"rec-(\d+)-", expand=False)}).dropna()

    return entities(a, "id_a").merge(entities(b, "id_b"), on="entity_id", validate="one_to_one")


def pair_keys(pairs, a, b):
    i = a.get_indexer(pairs.get_level_values(0))
    j = b.get_indexer(pairs.get_level_values(1))
    assert (i >= 0).all() and (j >= 0).all(), "记录对中出现了未知的标识符"
    return i.astype(np.int64) * len(b) + j


def make_pairs(keys, a, b):
    return pd.MultiIndex.from_arrays(
        [a.take(keys // len(b)), b.take(keys % len(b))], names=["rec_id_a", "rec_id_b"]
    )


def split_by_a(index, seed, test_size):
    mask = pd.Series(False, index=index)
    n = round(len(index) * test_size)
    mask.iloc[np.random.default_rng(seed).choice(len(index), n, replace=False)] = True
    return mask


def choose_screening(combos, true_train):
    def rank(name):
        keys = combos[name]
        return -np.isin(true_train, keys).sum(), len(keys)

    return min(combos, key=rank)


def learn_address_types(addresses, min_count=MIN_TYPE_COUNT):
    words = addresses.dropna().str.split()
    last = words[words.str.len() > 1].str[-1].value_counts()
    return sorted(last[last >= min_count].index, key=lambda t: (-len(t), t))


def segment_address(df, types):
    full = df["address_1"].str.replace(" ", "", regex=False)
    out = pd.DataFrame({"full": full, "name": np.nan, "type": np.nan}, index=df.index, dtype="object")
    if types:
        suffix = re.compile(r"^(.*?)(" + "|".join(map(re.escape, types)) + r")$")
        parts = full.str.extract(suffix)
        out["name"], out["type"] = parts[0].replace("", np.nan), parts[1]
    return out


def compute_features(pairs, a, b, fields=WEIGHTS):
    compare = recordlinkage.Compare()
    for field in fields:
        if field == "state":
            compare.exact(field, field, label=field)
        else:
            numeric = field in ("street_number", "postcode", "date_of_birth", "soc_sec_id")
            method = "levenshtein" if numeric else "jarowinkler"
            compare.string(field, field, method=method, label=field)
    return compare.compute(pairs, a, b)


def jw_pairs(pairs, left, right):
    compare = recordlinkage.Compare()
    compare.string("v", "v", method="jarowinkler", missing_value=np.nan, label="v")
    scores = compare.compute(pairs, left.to_frame("v"), right.to_frame("v"))
    return scores["v"].to_numpy(dtype=float)


def spaceless_scores(pairs, a, b):
    left = a["address_1"].str.replace(" ", "", regex=False)
    right = b["address_1"].str.replace(" ", "", regex=False)
    return np.nan_to_num(jw_pairs(pairs, left, right), nan=0.0)


def address_by_type(pairs, a, b, types, spaceless):
    left, right = segment_address(a, types), segment_address(b, types)
    names = jw_pairs(pairs, left["name"], right["name"])
    suffixes = jw_pairs(pairs, left["type"], right["type"])
    ta = left["type"].reindex(pairs.get_level_values(0)).to_numpy()
    tb = right["type"].reindex(pairs.get_level_values(1)).to_numpy()
    known = pd.notna(ta) & pd.notna(tb) & ~np.isnan(names)
    same, diff = known & (ta == tb), known & (ta != tb)
    scores = np.where(same, names, np.where(diff, names * suffixes, spaceless))
    cases = pd.Categorical.from_codes(
        np.select([same, diff], [0, 1], default=2),
        ["两侧类型相同", "两侧类型不同", "类型认不出 / 地址缺失"],
    )
    return scores, cases


def cosine_scores(keys, n_b, ea, eb):
    values = np.empty(len(keys), dtype=ea.dtype)
    for i in range(0, len(keys), 20000):
        batch = keys[i:i + 20000]
        values[i:i + len(batch)] = (ea[batch // n_b] * eb[batch % n_b]).sum(axis=1)
    return np.clip(values, 0, 1)


def metrics(pred, labels, total_true=None):
    tp = int((pred & labels).sum())
    fp = int(pred.sum()) - tp
    fn = (int(labels.sum()) if total_true is None else total_true) - tp
    return {
        "TP": tp, "FP": fp, "FN": fn,
        "精确率": tp / (tp + fp) if tp + fp else 0.0,
        "召回率": tp / (tp + fn) if tp + fn else 0.0,
        "F1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
    }


def best_threshold(scores, labels, grid=np.linspace(0.01, 0.99, 197), total_true=None):
    f1s = np.array([metrics(scores >= t, labels, total_true)["F1"] for t in grid], dtype=float)
    best = float(f1s.max())
    tied = grid[np.isclose(f1s, best, atol=1e-12, rtol=0.0)]
    threshold = float(np.median(tied))
    if metrics(scores >= threshold, labels, total_true)["F1"] < best - 1e-12:
        threshold = float(tied[len(tied) // 2])
    return threshold, best


def choose_address(versions, train, labels, seed):
    groups = train.index.get_level_values(0)
    n_splits = min(5, int(groups.nunique()))
    rows = []
    for name, scores in versions.items():
        x = train.assign(address_1=scores)
        probs = cross_val_predict(
            LogisticRegression(max_iter=1000, random_state=seed), x, labels,
            groups=groups, cv=GroupKFold(n_splits=n_splits), method="predict_proba",
        )[:, 1]
        threshold, f1 = best_threshold(probs, labels)
        stats = metrics(probs >= threshold, labels)
        pos, neg = scores[labels].mean(), scores[~labels].mean()
        rows.append({
            "方式": name, "真实配对（均值）": pos, "非匹配（均值）": neg, "区分差值": pos - neg,
            "ROC-AUC": roc_auc_score(labels, scores), "M3 交叉验证 F1": f1,
            "FP": stats["FP"], "FN": stats["FN"], "错误数": stats["FP"] + stats["FN"],
            "log-loss": log_loss(labels, probs, labels=[False, True]),
        })
    table = pd.DataFrame(rows).set_index("方式")
    return table.sort_values(["错误数", "log-loss"]).index[0], table


def read_table(name, folder="intermediate"):
    df = pd.read_parquet(Path(folder) / f"{name}.parquet")
    obj = df.select_dtypes(include="object").columns
    df[obj] = df[obj].where(df[obj].notna(), np.nan)
    return df


class Experiment:
    def __init__(self, folder="intermediate"):
        path = Path(folder)
        self.config = json.loads((path / "stage1.json").read_text(encoding="utf-8"))
        if self.config.get("EMB_BACKEND") != "LM Studio":
            raise ValueError("请先运行笔记本 1，使用 LM Studio 生成本轮嵌入向量")
        self.a, self.b = read_table("df_a", path), read_table("df_b", path)
        gt = ground_truth(self.a.index, self.b.index)
        links = pd.MultiIndex.from_frame(gt[["id_a", "id_b"]])
        self.truth = pair_keys(links, self.a.index, self.b.index)
        with np.load(path / "screening_combos.npz") as z:
            self.combos = {c: z[f"c{i}"] for i, c in enumerate(self.config["初筛方案列表"])}
        with np.load(path / "embeddings.npz") as z:
            self.ea, self.eb = z["E_a"], z["E_b"]
        self.fixed = {}
        self.address_cache = {}

    def features(self, chosen, train_ids):
        keys = self.combos[chosen]
        if chosen not in self.fixed:
            pairs = make_pairs(keys, self.a.index, self.b.index)
            self.fixed[chosen] = (
                compute_features(pairs, self.a, self.b),
                spaceless_scores(pairs, self.a, self.b),
                cosine_scores(keys, len(self.b), self.ea, self.eb),
            )
        base, spaceless, cosine = self.fixed[chosen]
        types = learn_address_types(self.a.loc[train_ids, "address_1"], self.config["道路类型最少出现次数"])
        cache_key = chosen, tuple(types)
        if cache_key not in self.address_cache:
            self.address_cache[cache_key] = address_by_type(base.index, self.a, self.b, types, spaceless)
        by_type, cases = self.address_cache[cache_key]
        versions = {"整串": base["address_1"].to_numpy(), "整串去空格": spaceless, "分情况": by_type}
        return base, cosine, versions, types, cases


def rule_agreements(features):
    agree = features[RULE_FIELDS] >= 0.85
    agree["soc_sec_id"] = features["soc_sec_id"] >= 0.60
    agree["postcode"] = features["postcode"] == 1
    return agree.sum(axis=1).to_numpy()


def score_curve(scores, labels, total_true, grid, name):
    return pd.DataFrame([
        {name: t, **metrics(scores >= t, labels, total_true)} for t in grid
    ]).set_index(name)[["精确率", "召回率", "F1"]]


def logistic(features, train, test, labels, seed, total_true=None):
    x = features[train]
    groups = x.index.get_level_values(0)
    n_splits = min(5, int(groups.nunique()))
    if n_splits >= 2:
        p_train = cross_val_predict(
            LogisticRegression(max_iter=1000, random_state=seed), x, labels,
            groups=groups, cv=GroupKFold(n_splits=n_splits), method="predict_proba",
        )[:, 1]
    else:
        p_train = LogisticRegression(max_iter=1000, random_state=seed).fit(x, labels).predict_proba(x)[:, 1]
    model = LogisticRegression(max_iter=1000, random_state=seed).fit(x, labels)
    threshold, _ = best_threshold(p_train, labels, total_true=total_true)
    return model, threshold, p_train, model.predict_proba(features[test])[:, 1]


def grey_indices(probs, limit=None, exclude=None):
    mask = (probs >= LOW) & (probs < HIGH)
    if exclude is not None:
        mask &= ~exclude
    idx = np.flatnonzero(mask)
    return idx[np.argsort(np.abs(probs[idx] - 0.5))][:limit]


class Round:
    def __init__(self, data, seed, n_train, test_size):
        self.seed = seed
        self.n_b = len(data.b)
        a = data.a.index
        in_test = split_by_a(a, seed, test_size)
        self.test_ids = a[in_test]
        self.train_ids = a[~in_test]
        if n_train is not None:
            order = np.random.default_rng([seed, 1]).permutation(len(self.train_ids))
            self.train_ids = self.train_ids[order[:n_train]]
        in_train = a.isin(self.train_ids)
        truth_a = data.truth // self.n_b
        self.true_train = data.truth[in_train[truth_a]]
        self.true_test = data.truth[in_test.to_numpy()[truth_a]]
        self.chosen = choose_screening(data.combos, self.true_train)
        self.keys = data.combos[self.chosen]
        self.train = in_train[self.keys // self.n_b]
        self.test = in_test.to_numpy()[self.keys // self.n_b]
        self.y_train = np.isin(self.keys[self.train], self.true_train)
        self.y_test = np.isin(self.keys[self.test], self.true_test)

        base, cosine, versions, self.types, cases = data.features(self.chosen, self.train_ids)
        self.train_pairs, self.test_pairs = base.index[self.train], base.index[self.test]
        self.address_train = {name: scores[self.train] for name, scores in versions.items()}
        self.case_train = cases[self.train]
        self.address_method, self.address_table = choose_address(
            self.address_train, base[self.train], self.y_train, seed
        )
        self.features = base.assign(address_1=versions[self.address_method])
        self.embedded = self.features.assign(embedding_cosine=cosine)
        self.feature_time = 0.0
        self.classic_time = 0.0
        self.calib_time = 0.0
        self.apply_time = 0.0
        self.cascade_time = 0.0

    def predict_classic(self):
        tr, te = self.train, self.test
        start = perf_counter()
        self.counts = rule_agreements(self.features)
        self.k_curve = score_curve(
            self.counts[tr], self.y_train, len(self.true_train), range(1, len(RULE_FIELDS) + 1), "k"
        )
        self.k = int(self.k_curve["F1"].idxmax())
        t1 = perf_counter()
        weights = pd.Series(WEIGHTS)
        self.weighted = ((self.features * weights).sum(axis=1) / weights.sum()).to_numpy()
        t_weighted, _ = best_threshold(self.weighted[tr], self.y_train, total_true=len(self.true_train))
        t2 = perf_counter()
        _, t_lr, self.p_train, self.p_test = logistic(
            self.features, tr, te, self.y_train, self.seed, len(self.true_train)
        )
        t3 = perf_counter()
        self.model_emb, t_emb, _, p_emb = logistic(
            self.embedded, tr, te, self.y_train, self.seed, len(self.true_train)
        )
        self.classic_cost = {"M1": t1 - start, "M2": t2 - t1, "M3": t3 - t2, "M4": perf_counter() - t3}

        self.thresholds = {"M1a": 8, "M1b": self.k, "M2a": 0.80, "M2b": t_weighted, "M3": t_lr, "M4": t_emb}
        scores = {
            "M1a": self.counts[te], "M1b": self.counts[te], "M2a": self.weighted[te],
            "M2b": self.weighted[te], "M3": self.p_test, "M4": p_emb,
        }
        self.predictions = {code: score >= self.thresholds[code] for code, score in scores.items()}
        pos = self.train_pairs[self.y_train][self.p_train[self.y_train].argmin()]
        neg = self.train_pairs[~self.y_train][self.p_train[~self.y_train].argmax()]
        self.examples = ((pos, True), (neg, False))
        self.example_mask = self.train_pairs.isin([pos, neg])

    def save_train(self, folder="intermediate"):
        table = self.train_pairs.to_frame(index=False)
        table["y"], table["p_m3"], table["few_shot"] = self.y_train, self.p_train, self.example_mask
        table.to_parquet(Path(folder) / "stage2_train.parquet", index=False)

    def calibrate_cascade(self, judge, limit=None):
        start = perf_counter()
        self.calib = grey_indices(self.p_train, limit, self.example_mask)
        labels = self.y_train[self.calib]
        self.fallback = ""
        if len(labels) == 0:
            self.fallback = "校准集为空"
        elif labels.all() or not labels.any():
            self.fallback = "校准集仅含真实配对" if labels.all() else "校准集仅含非匹配"

        self.calibration = {}
        self.judge_cost = {}
        for code, method in JUDGES.items():
            threshold = np.nan
            if not self.fallback:
                probs = judge.score(code, self.train_pairs[self.calib], self.examples)
                threshold, f1 = best_threshold(probs, labels)
                self.calibration[code] = {
                    "阈值": threshold, "F1": f1, "阈值 0.50 的 F1": metrics(probs >= 0.5, labels)["F1"],
                }
                self.judge_cost[code] = {
                    "Train 校准推理 (s)": judge.cost(code, self.train_pairs[self.calib], self.examples),
                }
            self.thresholds[method] = threshold
        self.calib_time = perf_counter() - start
        self.cascade_time = self.calib_time + self.apply_time

    def apply_cascade(self, judge, limit=None):
        start = perf_counter()
        self.grey = grey_indices(self.p_test, limit)
        self.grey_probs = {}
        for code, method in JUDGES.items():
            decisions = self.predictions["M3"].copy()
            if not self.fallback:
                self.grey_probs[code] = judge.score(code, self.test_pairs[self.grey], self.examples)
                decisions[self.grey] = self.grey_probs[code] >= self.thresholds[method]
                self.judge_cost[code]["Test 灰区推理 (s)"] = judge.cost(
                    code, self.test_pairs[self.grey], self.examples
                )
            self.predictions[method] = decisions
        self.apply_time = perf_counter() - start
        self.cascade_time = self.calib_time + self.apply_time

    def predict_cascade(self, judge, limit=None):
        self.calibrate_cascade(judge, limit)
        self.apply_cascade(judge, limit)

    @property
    def elapsed(self):
        return self.feature_time + self.classic_time + self.cascade_time

    def evaluate(self):
        rows = {}
        for code, pred in self.predictions.items():
            stats = metrics(pred, self.y_test, len(self.true_test))
            fp_b = self.keys[self.test][pred & ~self.y_test] % self.n_b
            in_train = int(np.isin(fp_b, self.true_train % self.n_b).sum())
            in_test = int(np.isin(fp_b, self.true_test % self.n_b).sum())
            rows[code] = {
                "名称": METHODS[code], "参数": self.thresholds[code], **stats,
                "精筛 F1": metrics(pred, self.y_test)["F1"],
                "FP（B 属于 Train）": in_train, "FP（B 属于 Test）": in_test,
                "FP（B 未使用）": stats["FP"] - in_train - in_test,
            }
        return pd.DataFrame.from_dict(rows, orient="index").rename_axis("方法")

    def info(self):
        info = {
            "种子": self.seed, "初筛方案": self.chosen, "address_1 方式": self.address_method,
            "道路类型数": len(self.types), "道路类型表": tuple(self.types), "候选对": len(self.keys),
            "Test 真实配对": len(self.true_test), "Test 完整度": self.y_test.sum() / len(self.true_test),
            "Test 漏掉": len(self.true_test) - int(self.y_test.sum()), "Test 候选对": len(self.test_pairs),
            "Test 灰区": len(grey_indices(self.p_test)), "k": self.k,
            "加权和阈值": self.thresholds["M2b"], "LR 阈值": self.thresholds["M3"],
            "用时 (s)": self.elapsed,
        }
        if "M5a" in self.predictions:
            info.update({
                "Train 校准对": len(self.calib), "校准对中真实配对": int(self.y_train[self.calib].sum()),
                "K0 阈值": self.thresholds["M5a"], "K2 阈值": self.thresholds["M5b"],
                "回退 M3": self.fallback,
            })
        return info


def run_round(data, seed, judge=None, n_train=None, test_size=None, limit=None):
    start = perf_counter()
    if test_size is None:
        test_size = data.config["TEST_SIZE"]
    result = Round(data, seed, n_train, test_size)
    result.feature_time = perf_counter() - start
    result.predict_classic()
    result.classic_time = perf_counter() - start - result.feature_time
    if judge is not None:
        result.predict_cascade(judge, limit)
    return result


def local_scores(pred, labels, name, probs):
    auc = roc_auc_score(labels, probs) if len(np.unique(labels)) > 1 else np.nan
    return {"判官": name, **metrics(pred, labels), "TN": int((~pred & ~labels).sum()), "ROC-AUC": auc}


def match_all(a, b, candidates, types, address_method, k):
    fields = [c for c in RULE_FIELDS if c != "address_1" or address_method == "整串"]
    features = compute_features(candidates, a, b, fields)
    if address_method != "整串":
        scores = spaceless_scores(candidates, a, b)
        if address_method == "分情况":
            scores, _ = address_by_type(candidates, a, b, types, scores)
        features["address_1"] = scores
    counts = rule_agreements(features)
    keep = counts >= k
    hits = candidates[keep].to_frame(index=False)
    hits["一致属性数"] = counts[keep]
    hits["一对多"] = hits["rec_id_a"].duplicated(keep=False)
    hits["多对一"] = hits["rec_id_b"].duplicated(keep=False)
    hits["判定结果"] = np.where(hits["一对多"] | hits["多对一"], "冲突待核对", "匹配")
    result = a.index.to_frame(index=False, name="rec_id_a").merge(hits, how="left", on="rec_id_a")
    result["一致属性数"] = result["一致属性数"].astype("Int64")
    result["判定结果"] = result["判定结果"].fillna("未匹配")
    for flag in ["一对多", "多对一"]:
        result[flag] = result[flag].eq(True)
    return result


class KevJudge:
    def __init__(self):
        self.studio = LMStudio()
        self.model = self.studio.model_id("kev-0.8b", "LM_STUDIO_KEV_MODEL")
        self.text_a, self.text_b = read_table("text_a")["text"], read_table("text_b")["text"]
        self.cache = {}
        self.context = (
            "You compare two records from a population register. "
            "Records can contain typos, missing values, swapped values or abbreviations."
        )
        self.questions = {
            "same_person": {
                "type": "noul",
                "instructions": "Do Record A and Record B of the pair to judge describe the same real person?",
                "criteria": {
                    "true": "Both records refer to one and the same individual; differences come from typing errors, "
                            "abbreviations, swapped values or empty fields.",
                    "false": "The records refer to two distinct individuals.",
                },
            }
        }

    def decide(self, pair, examples=(), records=None):
        a, b = records if records is not None else (self.text_a, self.text_b)

        def describe(ids):
            return f"Record A: {a.loc[ids[0]]}\nRecord B: {b.loc[ids[1]]}"

        parts = [self.context]
        for n, (ids, label) in enumerate(examples, 1):
            parts.append(f"Solved example {n}:\n{describe(ids)}\nSame person: {str(label).lower()}")
        if examples:
            parts.append("Pair to judge:")
        parts.append(describe(pair))
        result = self.studio.request("systemone", {
            "model": self.model, "state": "\n\n".join(parts), "questions": self.questions,
        })
        probability = result["answers"]["same_person"]["noul"]
        if type(probability) not in (int, float) or not 0 <= probability <= 1:
            raise ValueError("Kev 返回的同人概率无效")
        usage = result.get("usage") or {}
        return probability, usage.get("input_tokens")

    def cost(self, code, pairs, examples):
        prompts = tuple(examples) if code == "K2" else ()
        cache = self.cache[code, prompts]
        return sum(cache[pair][1] for pair in pairs)

    def score(self, code, pairs, examples):
        prompts = tuple(examples) if code == "K2" else ()
        cache = self.cache.setdefault((code, prompts), {})
        for pair in pairs:
            if pair not in cache:
                start = perf_counter()
                probability, _ = self.decide(pair, prompts)
                cache[pair] = probability, perf_counter() - start
        return np.array([cache[pair][0] for pair in pairs], dtype=float)
