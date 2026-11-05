"""统计口径：样本均值/标准差、置信区间、相邻等级可分性与配对检验。

E3-v2 修订（第 5 节）新增：公共格集比较、按工况聚类的置信区间、确认率、
按工况配对的检验（McNemar / 聚类置换）与面积级保形校准。
"""
import numpy as np
from scipy.stats import binomtest, kendalltau, mannwhitneyu, norm, wilcoxon


def coverage_rate(errors, sigmas, k=1.96):
    """区间覆盖率：|误差| ≤ k·σ 的格比例（E3.0 的验收量）。

    非有限误差或 σ 不计入；全部无效时返回 None。
    k=1.96 为双侧 95%，与判决用的单侧 confidence_k=1.645 是两个口径。
    """
    error = np.asarray(errors, float).ravel()
    sigma = np.asarray(sigmas, float).ravel()
    if error.shape != sigma.shape:
        raise ValueError('errors and sigmas must have the same shape')
    if not np.isfinite(k) or k <= 0:
        raise ValueError('invalid coverage multiplier')
    keep = np.isfinite(error) & np.isfinite(sigma) & (sigma >= 0)
    if not keep.any():
        return None
    return float(np.mean(np.abs(error[keep]) <= k*sigma[keep]))


def rmse(values):
    """均方根误差；无有限值时返回 None。"""
    data = np.asarray(values, float).ravel()
    data = data[np.isfinite(data)]
    if data.size == 0:
        return None
    return float(np.sqrt(np.mean(data**2)))


def percentile(values, q=95.):
    """分位数（默认 P95）；无有限值时返回 None。"""
    data = np.asarray(values, float).ravel()
    data = data[np.isfinite(data)]
    if data.size == 0:
        return None
    return float(np.percentile(data, q))


def wilson_ci(successes, n, confidence=0.95):
    """二值比例的 Wilson 置信区间；n 为 0 时返回 None。

    用于误达率这类小样本比例：点估计 0/30 与 1/30 的区间明显不同，
    不能只报点估计。
    """
    if not isinstance(n, (int, np.integer)) or n < 0 or not 0 <= successes <= n:
        raise ValueError('invalid binomial counts')
    if n == 0:
        return None
    if not 0 < confidence < 1:
        raise ValueError('invalid confidence level')
    z = float(norm.ppf(0.5 + confidence/2))
    p = successes/n
    denominator = 1. + z**2/n
    center = (p + z**2/(2*n))/denominator
    half = z*np.sqrt(p*(1-p)/n + z**2/(4*n**2))/denominator
    low, high = center-half, center+half
    # 浮点误差可能给出 5e-17 这类"正零"，统一钳到精确边界。
    return (0. if abs(low) < 1e-12 else max(0., low),
            1. if abs(high-1.) < 1e-12 else min(1., high))


def summarize(records, metrics):
    """逐指标给出 mean/std/n；缺失或非有限值不计入。"""
    summary = {'episodes': len(records)}
    for name in metrics:
        values = [float(r[name]) for r in records
                  if r.get(name) is not None and np.isfinite(r[name])]
        summary[name+'_mean'] = float(np.mean(values)) if values else None
        summary[name+'_std'] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.
        summary[name+'_n'] = len(values)
    return summary


def bootstrap_ci(values, statistic=np.mean, resamples=2000, confidence=0.95, seed=0):
    """自助法置信区间；样本不足 2 个时返回 None。

    返回 (下界, 上界)；统计量默认取均值。
    """
    data = np.asarray([float(v) for v in values if np.isfinite(v)], float)
    if len(data) < 2:
        return None
    rng = np.random.default_rng(seed)
    samples = data[rng.integers(0, len(data), size=(resamples, len(data)))]
    estimates = np.sort(np.asarray(statistic(samples, axis=1), float))
    tail = (1-confidence)/2
    return float(np.quantile(estimates, tail)), float(np.quantile(estimates, 1-tail))


def adjacent_separation(a, b, *, min_gap=0.03, min_sd=2.0, alpha=0.01):
    """判断两组样本是否"可分"（E2.3b 的等级判据）。

    四条判据同时成立才算可分：
      1. 合并标准差口径：|mean_a - mean_b| > min_sd * s_p，s_p = sqrt((s_a^2+s_b^2)/2)
      2. Mann–Whitney 检验 p < alpha
      3. 实际差异不小于 min_gap（默认 3 个百分点，防"统计显著但差异空洞"）
      4. 均值顺序与传入顺序一致（便于断言单调性）

    Returns:
        字典：两组均值/标准差、合并标准差、差值、以标准差计的间隔、
        检验 p 值、以及四项判据的布尔结果。
    """
    x = np.asarray([v for v in a if np.isfinite(v)], float)
    y = np.asarray([v for v in b if np.isfinite(v)], float)
    if len(x) < 2 or len(y) < 2:
        return {'separable': False, 'reason': 'samples too few',
                'n_a': int(len(x)), 'n_b': int(len(y))}
    mean_x, mean_y = float(x.mean()), float(y.mean())
    std_x = float(x.std(ddof=1)) if len(x) > 1 else 0.
    std_y = float(y.std(ddof=1)) if len(y) > 1 else 0.
    pooled = float(np.sqrt((std_x**2 + std_y**2)/2))
    diff = mean_y - mean_x
    p_value = float(mannwhitneyu(x, y, alternative='two-sided').pvalue)
    gap_ok = abs(diff) >= min_sd*pooled
    test_ok = p_value < alpha
    practical_ok = abs(diff) >= min_gap
    order_ok = diff > 0
    return {'n_a': int(len(x)), 'n_b': int(len(y)),
            'mean_a': mean_x, 'mean_b': mean_y,
            'std_a': std_x, 'std_b': std_y, 'pooled_std': pooled,
            'diff': diff, 'gap_in_sd': float(abs(diff)/pooled) if pooled > 0 else float('inf'),
            'p_value': p_value,
            'gap_ok': bool(gap_ok), 'test_ok': bool(test_ok),
            'practical_ok': bool(practical_ok), 'order_ok': bool(order_ok),
            'separable': bool(gap_ok and test_ok and practical_ok and order_ok)}


def kendall_tau(a, b):
    """Kendall τ 秩相关，用于判断两组参数下的敏感度排序是否一致。

    任一组为常数（例如输出饱和、全部 μ* 为 0）时排序无意义，返回 None，
    避免把 nan 写进 summary。
    """
    x, y = np.asarray(a, float), np.asarray(b, float)
    if x.shape != y.shape or len(x) < 3:
        return None
    if np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return None
    result = kendalltau(x, y)
    if not np.isfinite(result.statistic):
        return None
    return {'tau': float(result.statistic), 'p_value': float(result.pvalue), 'n': int(len(x))}


def top_k_agreement(values_a, values_b, names, k=4):
    """两档扰动下"前 k 名集合"是否一致（E2.1b 的补充口径）。

    只作说明用，不参与通过/不通过的判定：尾部参数的 μ* 常常只有主控参数的
    千分之一，名次纯噪声，逐位比较完整排序会被这些噪声拖低。

    Returns:
        字典：两档各自的前 k 名、重合个数、是否完全一致、重合率。
    """
    a = dict(zip(names, np.asarray(values_a, float)))
    b = dict(zip(names, np.asarray(values_b, float)))
    if len(a) != len(b) or len(a) < k:
        return None
    top_a = set(sorted(a, key=lambda n: -a[n])[:k])
    top_b = set(sorted(b, key=lambda n: -b[n])[:k])
    shared = top_a & top_b
    return {'k': int(k), 'top_a': sorted(top_a), 'top_b': sorted(top_b),
            'shared': sorted(shared), 'shared_count': len(shared),
            'fraction': len(shared)/k, 'identical': len(shared) == k}


def bootstrap_kendall(index_pair, n, resamples=300, confidence=0.95, seed=0):
    """Kendall τ 的自助法置信区间。

    Args:
        index_pair: 可调用对象，`index_pair(pick)` 返回 (向量 a, 向量 b)。
            `pick` 是长度为 n 的重采样下标数组；传 None 表示用全样本（点估计）。
        n: 设计点个数（Sobol 的基样本数或 Morris 的轨迹数）。
        resamples: 重采样次数。

    Returns:
        字典：点估计 τ 与 95% 置信区间；点估计为 None 时返回 None。
    """
    if not callable(index_pair) or n < 3:
        return None
    point = kendall_tau(*index_pair(None))
    if point is None:
        return None
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(resamples):
        pick = rng.integers(0, n, n)
        result = kendall_tau(*index_pair(pick))
        if result is not None:
            draws.append(result['tau'])
    if len(draws) < 10:
        return {'tau': point['tau'], 'ci_low': None, 'ci_high': None,
                'resamples': len(draws)}
    tail = (1-confidence)/2
    return {'tau': point['tau'],
            'ci_low': float(np.quantile(draws, tail)),
            'ci_high': float(np.quantile(draws, 1-tail)),
            'resamples': len(draws)}


def paired_wilcoxon(baseline, proposed):
    """配对样本 Wilcoxon 符号秩检验；样本不足时返回 None。"""
    a, b = np.asarray(baseline, float), np.asarray(proposed, float)
    if a.shape != b.shape or len(a) < 6 or np.allclose(a, b):
        return None
    result = wilcoxon(a, b)
    return {'statistic': float(result.statistic), 'p_value': float(result.pvalue),
            'n': int(len(a))}


# ---- E3-v2 统计口径修正（修订计划第 5 节） ----

def common_cell_metrics(variants):
    """RMSE/P95 在公共格集上比较（第 5 节第 2 条）。

    Args:
        variants: {名称: (误差数组, 有效掩码)}，各数组同形状。有效掩码为
            该变体认为有效的格（含有限误差）。公共格集 = 所有变体都有效的格。

    Returns:
        字典：'common_cells' 公共格数；每个变体给 'rmse_m'/'p95_m'
        （公共格集）与 'rmse_m_own'/'p95_m_own'/'own_cells'（各自有效格，
        与旧口径对照）。公共格集为空时公共指标为 None。
    """
    if not variants:
        raise ValueError('variants must not be empty')
    names = list(variants)
    shapes = {np.asarray(variants[name][0]).shape for name in names}
    if len(shapes) != 1:
        raise ValueError('all variants must share one grid shape')
    common = None
    for name in names:
        error = np.asarray(variants[name][0], float)
        valid = np.asarray(variants[name][1], bool) & np.isfinite(error)
        common = valid if common is None else (common & valid)
    result = {'common_cells': int(common.sum())}
    for name in names:
        error = np.asarray(variants[name][0], float)
        valid = np.asarray(variants[name][1], bool) & np.isfinite(error)
        result[name] = {
            'rmse_m': rmse(error[common]), 'p95_m': percentile(np.abs(error[common]), 95),
            'rmse_m_own': rmse(error[valid]), 'p95_m_own': percentile(np.abs(error[valid]), 95),
            'own_cells': int(valid.sum()),
        }
    return result


def cluster_bootstrap_ci(values, clusters, statistic=np.mean, resamples=2000,
                         confidence=0.95, seed=0):
    """按工况聚类的 bootstrap 置信区间（第 5 节第 3 条）。

    以工况（cluster 标签）为单位有放回重采样，把抽中工况的全部样本合并后
    算统计量；比逐样本 bootstrap 保守（样本在工况内相关）。
    工况不足 2 个时返回 None。
    """
    value = np.asarray(values, float)
    label = np.asarray(clusters)
    if value.shape != label.shape or value.ndim != 1:
        raise ValueError('values and clusters must be aligned 1-D arrays')
    finite = np.isfinite(value)
    value, label = value[finite], label[finite]
    unique = np.unique(label)
    if len(unique) < 2:
        return None
    by_cluster = {key: value[label == key] for key in unique}
    rng = np.random.default_rng(seed)
    estimates = np.empty(resamples, float)
    for index in range(resamples):
        picked = rng.choice(len(unique), size=len(unique), replace=True)
        sample = np.concatenate([by_cluster[unique[order]] for order in picked])
        estimates[index] = statistic(sample)
    estimates.sort()
    tail = (1-confidence)/2
    return float(np.quantile(estimates, tail)), float(np.quantile(estimates, 1-tail))


def clustered_rate(events, clusters, resamples=2000, confidence=0.95, seed=0):
    """按工况聚类的二值比例（第 5 节第 3 条）：点估计 + 两种聚类区间。

    - 'cluster_wilson_ci'：按工况数算 Wilson——每个工况一票（该工况是否
      出现过事件），分母是工况数而不是断面数；0 事件时区间上界仍显著，
      不被断面数稀释。
    - 'cluster_bootstrap_ci'：以工况为单位重采样的 pooled 比例区间。
    """
    event = np.asarray(events, float)
    label = np.asarray(clusters)
    if event.shape != label.shape or event.ndim != 1:
        raise ValueError('events and clusters must be aligned 1-D arrays')
    if not np.isin(event, (0., 1.)).all():
        raise ValueError('events must be binary')
    unique = np.unique(label)
    cluster_hits = int(sum(event[label == key].any() for key in unique))
    hits, total = int(event.sum()), int(event.size)
    return {
        'rate': hits/total if total else None, 'hits': hits, 'n': total,
        'n_clusters': int(len(unique)), 'cluster_hits': cluster_hits,
        'cluster_wilson_ci': wilson_ci(cluster_hits, len(unique)) if len(unique) else None,
        'cluster_bootstrap_ci': cluster_bootstrap_ci(
            event, label, resamples=resamples, confidence=confidence, seed=seed),
    }


def confirmation_rate(verdicts, truths):
    """确认率（第 5 节第 4 条）：判 achieved 断面数 ÷ 真值达标断面数。

    verdicts/truths 为等长的状态名序列；真值达标断面数为 0 时 rate 为 None。
    """
    verdict = np.asarray(verdicts, object)
    truth = np.asarray(truths, object)
    if verdict.shape != truth.shape or verdict.ndim != 1:
        raise ValueError('verdicts and truths must be aligned 1-D arrays')
    denominator = int((truth == 'achieved').sum())
    hits = int(((truth == 'achieved') & (verdict == 'achieved')).sum())
    return {'rate': hits/denominator if denominator else None,
            'hits': hits, 'denominator': denominator}


def confusion_matrix_3class(truths, verdicts, clusters):
    """三分类混淆矩阵（真值 2 类 × 判决 3 类），每格给行数与按工况聚类的 Wilson 区间。

    聚类区间沿用 clustered_rate 的口径：每个工况一票（该工况是否有样本落入
    本格），分母是工况数而不是样本数。真值为 'unknown'（贯穿终止、真值缺失）
    的样本不进矩阵，调用方需先剔除并单独报数。

    Returns:
        字典：'rows' 样本数、'truth_classes'/'verdict_classes' 固定类别顺序、
        'matrix'：{真值: {判决: {rows, rate, n_clusters, cluster_wilson_ci}}}。
        'rate' 为该格占本组全部样本的比例；无样本时为 None。
    """
    truth = np.asarray(truths, object)
    verdict = np.asarray(verdicts, object)
    label = np.asarray(clusters)
    if truth.shape != verdict.shape or truth.shape != label.shape or truth.ndim != 1:
        raise ValueError('truths, verdicts and clusters must be aligned 1-D arrays')
    truth_classes = ('achieved', 'not_achieved')
    verdict_classes = ('achieved', 'not_achieved', 'insufficient_evidence')
    if not np.isin(truth, truth_classes).all():
        raise ValueError('truths must be achieved or not_achieved; drop unknown rows first')
    if not np.isin(verdict, verdict_classes).all():
        raise ValueError('unexpected verdict label')
    keys = np.unique(label) if label.size else np.array([])
    matrix = {}
    for name in truth_classes:
        matrix[name] = {}
        for status in verdict_classes:
            hit = (truth == name) & (verdict == status)
            cluster_hits = int(sum(hit[label == key].any() for key in keys))
            matrix[name][status] = {
                'rows': int(hit.sum()),
                'rate': float(hit.mean()) if truth.size else None,
                'n_clusters': int(len(keys)),
                'cluster_wilson_ci': wilson_ci(cluster_hits, len(keys)) if len(keys) else None,
            }
    return {'rows': int(truth.size), 'truth_classes': list(truth_classes),
            'verdict_classes': list(verdict_classes), 'matrix': matrix}


def mcnemar_test(left, right):
    """McNemar 精确检验（第 5 节第 5 条）：同一批样本的配对 0/1 结果。

    按工况配对时，每个工况一个 0/1 指示（如是否误达）。无不一致对时 p=1。
    """
    a = np.asarray(left, bool)
    b = np.asarray(right, bool)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError('paired samples must match')
    only_left = int(np.sum(a & ~b))
    only_right = int(np.sum(b & ~a))
    if only_left + only_right == 0:
        return {'b': only_left, 'c': only_right, 'p_value': 1., 'n_discordant': 0}
    result = binomtest(only_left, only_left + only_right, .5)
    return {'b': only_left, 'c': only_right, 'p_value': float(result.pvalue),
            'n_discordant': only_left + only_right}


def cluster_permutation_test(values_a, values_b, clusters, resamples=4000, seed=0):
    """聚类置换检验（第 5 节第 5 条）：按工况配对、以工况为置换单位。

    零假设：两变体在每个工况内可交换。每次置换对每个工况独立地以 1/2 概率
    整体交换该工况内的 (a, b) 配对，重算均值差；p 为双侧比例（+1 修正）。
    适用于连续量（如逐工况 P95）与 0/1 指示。
    """
    a = np.asarray(values_a, float)
    b = np.asarray(values_b, float)
    label = np.asarray(clusters)
    if a.shape != b.shape or a.shape != label.shape or a.ndim != 1:
        raise ValueError('values and clusters must be aligned 1-D arrays')
    finite = np.isfinite(a) & np.isfinite(b)
    a, b, label = a[finite], b[finite], label[finite]
    unique = np.unique(label)
    if len(unique) < 2 or a.size == 0:
        return None
    groups = [np.flatnonzero(label == key) for key in unique]
    difference = float(np.mean(a) - np.mean(b))
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(resamples):
        swap = rng.random(len(unique)) < .5
        pa, pb = a.copy(), b.copy()
        for index, positions in enumerate(groups):
            if swap[index]:
                pa[positions], pb[positions] = b[positions], a[positions]
        if abs(float(np.mean(pa) - np.mean(pb))) >= abs(difference):
            extreme += 1
    return {'diff': difference, 'p_value': (extreme + 1)/(resamples + 1),
            'n': int(a.size), 'n_clusters': int(len(unique)), 'resamples': resamples}


def conformal_margin(scores, alpha=0.05, required_fraction=0.9):
    """面积级保形校准（第 5 节第 7 条）：选面积裕量 c 控制工况级误达率。

    Args:
        scores: 每个工况一个"最不利分数"——该工况真值未达标断面中
            (fraction_lower − required_fraction) 的最大值（无未达标断面时
            传 −inf 或 −1）。判达标与误达的语义统一为**分数 > c**（D5）：
            分数恰等于 c 的断面（含最大验证分数本身）不判达标。
        alpha: 工况级误达率上限。
        required_fraction: 任务定义的达标面积比例（默认 0.90）。

    Returns:
        字典：'margin_c' 裕量（判 achieved 需 fraction_lower >
        required_fraction + c）、'effective_threshold' = required_fraction + margin_c
        （判达标用的 fraction_lower 门槛）、'k' 用第 k 小的分数、'n' 工况数、
        'feasible'：k = ceil((n+1)(1−α)) ≤ n 才可行（α=0.05 时需 n ≥ 19，与修订
        计划 3.5 节一致）；不可行时 margin_c 为 inf。ceil 里减 1e-9 抵消浮点误差，
        保证 (n+1)(1−α) 恰为整数时（如 n=19, α=0.05）不被抬高一档。
    """
    data = np.asarray(scores, float)
    if data.ndim != 1 or data.size == 0:
        raise ValueError('scores must be a non-empty 1-D array')
    if not 0 < alpha < 1:
        raise ValueError('invalid alpha')
    if not 0 < required_fraction <= 1:
        raise ValueError('invalid required fraction')
    n = int(data.size)
    k = int(np.ceil((n + 1)*(1 - alpha) - 1e-9))
    order = np.sort(data)
    feasible = k <= n
    margin_c = float(order[k-1]) if feasible else float('inf')
    return {'margin_c': margin_c,
            'effective_threshold': float(required_fraction + margin_c),
            'k': k, 'n': n, 'alpha': float(alpha), 'feasible': bool(feasible)}
