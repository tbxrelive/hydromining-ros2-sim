"""阶段 7 闭环的三组观测方法（fixed / volume IG / 判决导向 full）。

只依赖感知态与可见性；真值不进入任何评分。
"""
import numpy as np

from algorithms.planning import nbv


def _centers_world(state, frame, config):
    local = frame.grid(config.extent, config.resolution)
    local[..., 2] = np.asarray(state['height'], float)
    return frame.to_world(local)


def decision_view_scorer(state, change, frame, view_poses, visibility, config,
                         region_mask):
    """判决导向增益：在阈值附近的可疑格上按 σ 改善加权（阶段 4 同式）。"""
    delta = np.asarray(change['delta'], float)
    sigma = np.asarray(state['sigma'], float)
    coverage = np.asarray(state['coverage'])
    uncertain = (coverage < 2)
    if region_mask is not None:
        uncertain &= np.asarray(region_mask, bool)
    centers = _centers_world(state, frame, config)
    normal = frame.axes[:, 2]
    base = np.where(np.isfinite(sigma), sigma, 2 * config.maximum_sigma)
    z = (delta - config.required_depth) / np.maximum(base, 1e-6)
    boundary = np.exp(-.5 * np.clip(np.nan_to_num(z, nan=8.), -8, 8) ** 2)
    scores = {}
    for name, position in view_poses.items():
        mask = np.asarray(visibility.get(name,
                                         np.zeros_like(uncertain)), bool) & uncertain
        if not mask.any():
            scores[name] = {'gain': 0., 'cells': 0}
            continue
        sigma_v = nbv.expected_sigma(centers, np.asarray(position, float),
                                     normal, config.noise_scale)
        independent = np.maximum(base ** 2 - config.systematic_sigma ** 2, 1e-12)
        combined = np.sqrt(1. / (1. / independent +
                                 1. / np.maximum(sigma_v, 1e-9) ** 2) +
                           config.systematic_sigma ** 2)
        improvement = np.maximum(base - combined, 0.)
        gain = float(np.nansum(np.where(mask, improvement * boundary, 0.)))
        scores[name] = {'gain': gain, 'cells': int(mask.sum())}
    # RulePolicy 约定返回 (最佳视点, 评分表)。
    best = max(scores, key=lambda n: scores[n]['gain']) if scores else None
    if best is not None and scores[best]['gain'] <= 0:
        best = None
    return best, scores


def make_scorer(mode):
    """返回 RulePolicy 需要的 view_scorer；volume 用库函数。"""
    if mode == 'fixed':
        return None
    if mode == 'volume':
        return None  # RulePolicy 默认 choose_view
    if mode == 'full':
        return decision_view_scorer
    raise ValueError(mode)


def stop_rule(assessment, best_gain, observed_count, budget):
    """序贯停止：剩余视点的预期增益低于 2% 时不再补看。"""
    return bool(observed_gain_small(best_gain))


def observed_gain_small(best_gain):
    return best_gain < .02
