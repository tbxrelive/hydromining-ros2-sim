"""E3.2 消融离线分析（补正计划 5.B，代理 B）。

读取 E3.2 采集的逐格文件（cells/*.npz：delta/sigma/valid/truth/region/area），
对每个变体的 σ 乘以 E3.0 的校准系数（D7：校准缺组时回落到同
"等级|光照|噪声档"的 static 组，标注"近似校准"），离线复算三分类判决与
误差指标，并按 E3.2.yaml 的三条判据（主 / 融合 / 时序）逐条给出
"达成 / 未达成 / 无法判定"和原因。

判决口径（与 5.A 的三分类一致，D4/D5）：
    achieved       iff fraction_lower − 0.90 > c⁺，c⁺ = max(c, 0)
    not_achieved   iff fraction_upper < 0.90
    否则 insufficient_evidence
其中 c 是验证集面积级保形裕量（conformal_margin，α = 0.05），按工况取真值
未达标断面的最不利分数。原始 c 作敏感性结果一并报告。

离线变体 cellwise（逐格判决，无面积级校准）：用完整方法的 δ/σ 与校准后 σ，
c = 0，其余口径与完整方法相同；它与 full 的差别只在判决阈值。

统计检验（第 5.B 节第 4 条）：误达与确认用 McNemar（按工况配对，每工况一个
0/1 指示）；有效覆盖与 RMSE 用聚类置换检验（逐格单元为样本、工况为聚类）。
p < 0.05 记为显著。RMSE/P95 的公共格集口径用 stats.common_cell_metrics。

命令（第三批默认读 v2.1；冒烟用旧 v2 数据）：
    python experiments/ch3_perception/e3_v2_ablation_analysis.py
    python experiments/ch3_perception/e3_v2_ablation_analysis.py \
        --collect results/thesis/E3.2/v2/collect \
        --val results/thesis/E3.0/v2/collect \
        --calibration results/thesis/E3.0/v2/calibration.json \
        --output results/thesis/E3.2/v2.1_smoke
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'src/hydromining_sim/scripts'))

from algorithms.perception.assessment import assess  # noqa: E402
from experiments.common.stats import (  # noqa: E402
    cluster_permutation_test, clustered_rate, common_cell_metrics,
    confirmation_rate, conformal_margin, mcnemar_test, rmse)

REQUIRED_DEPTH = .05
REQUIRED_FRACTION = .9
CONFIDENCE_K = 1.645
ALPHA = .05
# 去 σ 变体只改阈值比较（assess 的 mode='fixed'），其余变体用置信下界。
MODE_BY_VARIANT = {'no_sigma': 'fixed'}
# 主判据对比的全部消融（E3.2.yaml variants 里除 full 外的所有项）。
ABLATIONS = ('camera_only', 'lidar_only', 'fixed_weight', 'no_sigma',
             'no_filter', 'single_frame', 'cellwise')
# 融合判据的比较对象：单相机 / 单 LiDAR / 固定权重（第 7 节要求含 fixed_weight）。
FUSION_TARGETS = ('camera_only', 'lidar_only', 'fixed_weight')
# 时序判据的比较对象（记录，不作关卡）。
TIMING_TARGETS = ('no_filter', 'single_frame')


# ---- 输入 ----

def read_rows(directory):
    """读取断面摘要 rows.jsonl。"""
    path = Path(directory)/'rows.jsonl'
    if not path.exists():
        raise SystemExit(f'缺少断面记录: {path}（先运行 e3_v2_collect.py / e3_v2_ablation.py）')
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def load_cells(directory, row):
    """读取一条断面的逐格数组（δ̂、σ、有效掩码、真值、任务区、面积权重）。"""
    path = Path(directory)/'cells'/row['cells_file']
    with np.load(path) as data:
        return {key: data[key] for key in ('delta', 'sigma', 'valid', 'truth',
                                           'region', 'area')}


def condition_key(row):
    """条件键 = 等级|光照|噪声档|动态阶段，与 E3.0 校准表同构。"""
    return f"{row['level']}|{row['lighting']}|{row['noise_gear']:g}|{row['fog_phase']}"


def sigma_scale_for(scales, key):
    """查 σ 校准系数（第 5.B 节第 1 条，D7 处理缺组）。

    精确命中 → ('exact')；缺组且动态阶段非 static 时回落到同
    "等级|光照|噪声档"的 static 组 → ('approx_static'，即"近似校准")；
    仍缺失 → (None, 'missing')，对应单元不参与判定。
    """
    if key in scales:
        return float(scales[key]), 'exact'
    parts = key.split('|')
    if len(parts) == 4 and parts[3] != 'static':
        fallback = '|'.join(parts[:3] + ['static'])
        if fallback in scales:
            return float(scales[fallback]), f'approx_static({fallback})'
    return None, 'missing'


# ---- 判决与指标 ----

def classify(fraction_lower, fraction_upper, margin_c):
    """三分类判决（5.A 第 1 条，D4/D5）：分数 > c 才判达标（严格大于）。"""
    if fraction_lower - REQUIRED_FRACTION > margin_c:
        return 'achieved'
    if fraction_upper < REQUIRED_FRACTION:
        return 'not_achieved'
    return 'insufficient_evidence'


def assess_arrays(arrays, scale, mode='sigma'):
    """校准后 σ（σ × scale）重算 assess 报告；mode='fixed' 为去 σ 消融。"""
    change = {'delta': arrays['delta'].astype(float),
              'sigma': arrays['sigma'].astype(float)*scale,
              'valid': arrays['valid'].astype(bool)}
    return assess(change, arrays['area'], REQUIRED_DEPTH, REQUIRED_FRACTION,
                  CONFIDENCE_K, mode=mode, calibrated=True)


def known_mask(arrays):
    """与 perception_eval.stage_arrays 同口径的有效格掩码。"""
    return (arrays['region'].astype(bool) & arrays['valid'].astype(bool) &
            np.isfinite(arrays['truth']) & np.isfinite(arrays['delta']))


def conformal_from_val(val_dir, calibration, limit=None):
    """面积级保形裕量 c（E3.3 同口径；E3.2 统计先于 E3.3，故本脚本自算）。

    验证集每个工况一个最不利分数——真值未达标断面中
    (fraction_lower − 0.90) 的最大值；无未达标断面的工况计 −inf
    （stats.conformal_margin 的文档口径）。返回裕量信息字典。
    """
    rows = read_rows(val_dir)
    if limit is not None:
        keep = sorted({row['scenario'] for row in rows})[:limit]
        rows = [row for row in rows if row['scenario'] in keep]
    if 'full' in {row['variant'] for row in rows}:
        rows = [row for row in rows if row['variant'] == 'full']
    worst = {}
    skipped = 0
    for row in rows:
        scale, _note = sigma_scale_for(calibration['scales'], condition_key(row))
        if scale is None or not row.get('cells_file'):
            skipped += 1
            continue
        report = assess_arrays(load_cells(val_dir, row), scale)
        score = (report['fraction_lower'] - REQUIRED_FRACTION
                 if row['truth'] == 'not_achieved' else -np.inf)
        worst[row['scenario']] = max(worst.get(row['scenario'], -np.inf), score)
    if not worst:
        raise SystemExit(f'验证集 {val_dir} 没有可用断面，无法做保形校准')
    margin = conformal_margin(list(worst.values()), alpha=ALPHA)
    margin_c = margin['margin_c']
    return {'margin_c': margin_c,
            'margin_c_plus': max(margin_c, 0.) if np.isfinite(margin_c) else margin_c,
            'alpha': ALPHA, 'n_scenarios': margin['n'], 'k': margin['k'],
            'feasible': margin['feasible'], 'skipped_rows': skipped,
            'source': f'val:{val_dir}'}


# ---- 单元复算 ----

def build_units(collect_dir, calibration, margin_info, limit=None):
    """逐（条件, 工况, 断面）复算各变体的判决与指标，返回单元记录列表。

    每个单元内：各变体的判决（c⁺ 口径 + 原始 c 敏感性）、有效覆盖、
    逐格误差与有效掩码（供公共格集与配对检验）；cellwise 变体由 full 的
    数组按 c = 0 判决派生。
    """
    rows = read_rows(collect_dir)
    if limit is not None:
        keep = sorted({row['scenario'] for row in rows})[:limit]
        rows = [row for row in rows if row['scenario'] in keep]
    units = {}
    for row in rows:
        key = (condition_key(row), row['scenario'], row['section'])
        units.setdefault(key, {})[row['variant']] = row
    margin_c = margin_info['margin_c']
    c_plus = margin_info['margin_c_plus']
    records, notes = [], {}
    for (ckey, scenario, section), by_variant in sorted(units.items()):
        scale, note = sigma_scale_for(calibration['scales'], ckey)
        if scale is None:
            notes[f'{ckey}: 缺校准组'] = notes.get(f'{ckey}: 缺校准组', 0) + 1
            continue
        if note != 'exact':
            notes[f'{ckey}: 近似校准（{note}）'] = notes.get(
                f'{ckey}: 近似校准（{note}）', 0) + 1
        variants = {}
        for variant, row in sorted(by_variant.items()):
            if not row.get('cells_file'):
                continue
            arrays = load_cells(collect_dir, row)
            report = assess_arrays(arrays, scale, MODE_BY_VARIANT.get(variant, 'sigma'))
            error = arrays['delta'].astype(float) - arrays['truth'].astype(float)
            known = known_mask(arrays)
            variants[variant] = {
                'report': report,
                'verdict': classify(report['fraction_lower'],
                                    report['fraction_upper'], c_plus),
                'verdict_raw_c': classify(report['fraction_lower'],
                                          report['fraction_upper'], margin_c),
                'error': error, 'known': known,
                'valid_fraction': float(known.sum()/max(int(arrays['region'].astype(
                    bool).sum()), 1)),
                'rmse_m': rmse(error[known]),
            }
        if 'full' in variants:
            full = variants['full']
            report = full['report']
            variants['cellwise'] = {
                'report': report,
                'verdict': classify(report['fraction_lower'],
                                    report['fraction_upper'], 0.),
                'verdict_raw_c': classify(report['fraction_lower'],
                                          report['fraction_upper'], 0.),
                'error': full['error'], 'known': full['known'],
                'valid_fraction': full['valid_fraction'],
                'rmse_m': full['rmse_m'],
            }
        level, lighting, gear, phase = ckey.split('|')
        records.append({'ckey': ckey, 'level': level, 'lighting': lighting,
                        'fog_phase': phase, 'scenario': scenario,
                        'section': section, 'truth': by_variant[
                            next(iter(by_variant))]['truth'],
                        'variants': variants})
    return records, notes


# ---- 汇总与公共格集 ----

def group_summary(records):
    """按 条件|变体 汇总误达（聚类区间）、确认率、有效覆盖、RMSE。"""
    groups = {}
    for record in records:
        for variant, item in record['variants'].items():
            groups.setdefault(f"{record['ckey']}|{variant}", []).append(
                (record, item))
    report = {}
    for key, items in sorted(groups.items()):
        verdicts = [item['verdict'] for _record, item in items]
        truths = [record['truth'] for record, _item in items]
        events = [bool(item['verdict'] == 'achieved' and
                       record['truth'] == 'not_achieved')
                  for record, item in items]
        clusters = [record['scenario'] for record, _item in items]
        events_raw = [bool(item['verdict_raw_c'] == 'achieved' and
                           record['truth'] == 'not_achieved')
                      for record, item in items]
        report[key] = {
            'rows': len(items),
            'verdicts': {name: verdicts.count(name)
                         for name in ('achieved', 'not_achieved',
                                      'insufficient_evidence')},
            'false_achieve': clustered_rate(events, clusters),
            'false_achieve_raw_c_sensitivity': clustered_rate(events_raw, clusters),
            'confirmation': confirmation_rate(verdicts, truths),
            'valid_fraction_mean': float(np.mean(
                [item['valid_fraction'] for _record, item in items])),
            'rmse_m_mean': float(np.mean(
                [item['rmse_m'] for _record, item in items
                 if item['rmse_m'] is not None] or [np.nan])),
        }
    return report


def common_cell_tables(records):
    """公共格集 RMSE/P95（stats.common_cell_metrics）：按条件与总体两层。

    每层给"所有变体公共格集"与"各变体 vs full 的成对公共格集"（全变体
    公共集可能因单 LiDAR 有效格过少而坍缩，成对口径用于配对检验）。
    """
    tables = {}
    for scope, selected in [('overall', records)] + [
            (ckey, [r for r in records if r['ckey'] == ckey])
            for ckey in sorted({r['ckey'] for r in records})]:
        names = sorted({variant for record in selected
                        for variant in record['variants']})
        # 全变体公共格集要求每个单元都有全部变体；缺失的变体剔除并注明。
        shared = [name for name in names
                  if all(name in record['variants'] for record in selected)]
        excluded = [name for name in names if name not in shared]
        pooled = {}
        pairwise = {}
        for record in selected:
            for variant in shared:
                item = record['variants'][variant]
                pooled.setdefault(variant, {'error': [], 'known': []})
                pooled[variant]['error'].append(item['error'])
                pooled[variant]['known'].append(item['known'])
                if variant != 'full' and 'full' in record['variants']:
                    pair = common_cell_metrics({
                        'full': (record['variants']['full']['error'],
                                 record['variants']['full']['known']),
                        variant: (item['error'], item['known'])})
                    entry = pairwise.setdefault(
                        variant, {'common_cells': 0, 'rmse_diff_sum': 0.,
                                  'n': 0})
                    entry['common_cells'] += pair['common_cells']
                    if pair['full']['rmse_m'] is not None and pair[variant]['rmse_m'] is not None:
                        entry['rmse_diff_sum'] += (
                            pair['full']['rmse_m'] - pair[variant]['rmse_m'])
                    entry['n'] += 1
        if len(pooled) < 2:
            continue
        metrics = common_cell_metrics({
            variant: (np.concatenate(block['error']),
                      np.concatenate(block['known']))
            for variant, block in pooled.items()})
        tables[scope] = {
            'common_cells': metrics['common_cells'],
            'excluded_variants': excluded,
            'cells': {variant: metrics[variant] for variant in pooled},
            'pairwise_vs_full': {
                variant: {'common_cells': entry['common_cells'],
                          'mean_rmse_full_minus_variant_m':
                              entry['rmse_diff_sum']/entry['n'] if entry['n'] else None}
                for variant, entry in pairwise.items()},
        }
    return tables


# ---- 配对检验 ----

SUBSETS = {
    'all': lambda record: True,
    # 融合判据的"昏暗 × 中/高干扰"。
    'dim_medium_high': lambda record: (record['lighting'] == 'dim' and
                                       record['level'] in ('medium', 'high')),
    # 融合判据的"动态喷射中"（水雾处于喷射阶段）。
    'dynamic_spray': lambda record: record['fog_phase'] == 'spray',
    # 时序判据的"动态条件"（非静止阶段，含停喷后）。
    'dynamic_all': lambda record: record['fog_phase'] != 'static',
}


def paired_block(records, other, subset_name):
    """full 与另一变体在指定子集上的配对检验块（5.B 第 4 条）。"""
    pairs = [(record['variants']['full'], record['variants'][other])
             for record in records
             if 'full' in record['variants'] and other in record['variants']
             and SUBSETS[subset_name](record)]
    if not pairs:
        return None
    scenarios = [record['scenario'] for record in records
                 if 'full' in record['variants'] and other in record['variants']
                 and SUBSETS[subset_name](record)]
    truths = [record['truth'] for record in records
              if 'full' in record['variants'] and other in record['variants']
              and SUBSETS[subset_name](record)]
    clusters = np.array(scenarios)
    full_items = [pair[0] for pair in pairs]
    other_items = [pair[1] for pair in pairs]

    def scenario_any(flags):
        """按工况聚合 0/1 指示：该工况是否出现过命中的单元。"""
        by_scenario = {}
        for scenario, flag in zip(scenarios, flags):
            by_scenario.setdefault(scenario, []).append(flag)
        labels = sorted(by_scenario)
        return labels, np.array([any(by_scenario[s]) for s in labels], bool)

    # McNemar：按工况配对，误达与确认各一个 0/1 指示。
    false_full = [item['verdict'] == 'achieved' and truth == 'not_achieved'
                  for item, truth in zip(full_items, truths)]
    false_other = [item['verdict'] == 'achieved' and truth == 'not_achieved'
                   for item, truth in zip(other_items, truths)]
    labels, full_ind = scenario_any(false_full)
    other_ind = scenario_any(false_other)[1]
    mcnemar_false = mcnemar_test(full_ind, other_ind)
    # 确认指示只在真值达标单元上统计（无真值达标单元则不可检验）。
    mcnemar_confirm = None
    if any(truth == 'achieved' for truth in truths):
        confirm_full = [item['verdict'] == 'achieved'
                        for item, truth in zip(full_items, truths)
                        if truth == 'achieved']
        confirm_other = [item['verdict'] == 'achieved'
                         for item, truth in zip(other_items, truths)
                         if truth == 'achieved']
        confirm_scenarios = [scenario for scenario, truth in zip(scenarios, truths)
                             if truth == 'achieved']
        by_full, by_other = {}, {}
        for scenario, flag in zip(confirm_scenarios, confirm_full):
            by_full.setdefault(scenario, []).append(flag)
        for scenario, flag in zip(confirm_scenarios, confirm_other):
            by_other.setdefault(scenario, []).append(flag)
        ordered = sorted(by_full)
        mcnemar_confirm = mcnemar_test(
            np.array([any(by_full[s]) for s in ordered], bool),
            np.array([any(by_other[s]) for s in ordered], bool))
    # 聚类置换：有效覆盖与 RMSE（成对公共格 RMSE），工况为聚类单位。
    perm_coverage = cluster_permutation_test(
        np.array([item['valid_fraction'] for item in full_items]),
        np.array([item['valid_fraction'] for item in other_items]), clusters)
    keep = np.array([f['rmse_m'] is not None and o['rmse_m'] is not None
                     for f, o in pairs])
    perm_rmse = None
    if keep.any():
        perm_rmse = cluster_permutation_test(
            np.array([item['rmse_m'] for item in full_items])[keep],
            np.array([item['rmse_m'] for item in other_items])[keep],
            clusters[keep])
    return {
        'subset': subset_name, 'other': other,
        'rows': len(pairs), 'n_scenarios': len(labels),
        'mcnemar_false': mcnemar_false, 'mcnemar_confirm': mcnemar_confirm,
        'perm_valid_fraction': perm_coverage, 'perm_rmse_pairwise': perm_rmse,
        'false_full': clustered_rate(false_full, clusters),
        'false_other': clustered_rate(false_other, clusters),
        'confirmation_full': confirmation_rate(
            [item['verdict'] for item in full_items], truths),
        'confirmation_other': confirmation_rate(
            [item['verdict'] for item in other_items], truths),
    }


# ---- 判据判定 ----

def _significant_low(block, test_key):
    """"full 显著低于 other"：p < 0.05 且方向为 full 更少。"""
    test = block[test_key]
    if test is None:
        return '无法判定', f'{test_key} 不可用'
    if test['p_value'] < .05 and test['b'] < test['c']:
        return '达成', f"{test_key} p={test['p_value']:.3f}，不一致对 b={test['b']} < c={test['c']}"
    if test['n_discordant'] == 0:
        return '未达成', f'{test_key} 无不一致对（两变体事件相同），无法证明显著更低'
    return '未达成', (f"{test_key} p={test['p_value']:.3f}，"
                     f"不一致对 b={test['b']} / c={test['c']}，未显著更低")


def _significant_high(block, test_key):
    """"full 显著高于 other"：p < 0.05 且方向为 full 更多。"""
    test = block[test_key]
    if test is None:
        return '无法判定', f'{test_key} 不可用'
    if test['p_value'] < .05 and test['b'] > test['c']:
        return '达成', f"{test_key} p={test['p_value']:.3f}，不一致对 b={test['b']} > c={test['c']}"
    return '未达成', (f"{test_key} p={test['p_value']:.3f}，"
                     f"不一致对 b={test['b']} / c={test['c']}，未显著更高")


def _coverage_high(block):
    """"full 有效覆盖显著高于 other"：聚类置换 p < 0.05 且均值差为正。"""
    test = block['perm_valid_fraction']
    if test is None:
        return '无法判定', 'perm_valid_fraction 不可用（工况 < 2）'
    if test['p_value'] < .05 and test['diff'] > 0:
        return '达成', f"perm_valid_fraction p={test['p_value']:.3f}，diff={test['diff']:.4f}"
    return '未达成', (f"perm_valid_fraction p={test['p_value']:.3f}，"
                     f"diff={test['diff']:.4f}，未显著更高")


def _false_not_higher(block):
    """"误达率不更高"：点估计比较（不显著性检验，属非劣口径）。"""
    rate_full = block['false_full']['rate']
    rate_other = block['false_other']['rate']
    if rate_full is None or rate_other is None:
        return '无法判定', '误达率为空'
    if rate_full <= rate_other:
        return '达成', f'误达率 full={rate_full:.4f} ≤ {rate_other:.4f}'
    return '未达成', f'误达率 full={rate_full:.4f} > other={rate_other:.4f}'


def _overall(items):
    """逐条判定汇总：全部达成→达成；有未达成→未达成；否则无法判定。"""
    verdicts = [verdict for verdict, _reason in items]
    if all(verdict == '达成' for verdict in verdicts):
        return '达成'
    if any(verdict == '未达成' for verdict in verdicts):
        return '未达成'
    return '无法判定'


def _missing_reason(other, present):
    """区分"变体未采集"与"子集无配对样本"两种缺数据情形。"""
    return ('变体缺失（该批数据未采集）' if other not in present
            else '无配对样本（该子集无数据）')


def judge_main(paired, present):
    """主判据：完整方法的误达率显著低于各消融（全部条件）。"""
    items, details = [], {}
    for other in ABLATIONS:
        block = paired.get(('all', other))
        if block is None:
            reason = _missing_reason(other, present)
            items.append(('无法判定', f'{other}：{reason}'))
            details[other] = {'verdict': '无法判定', 'reason': reason}
            continue
        verdict, reason = _significant_low(block, 'mcnemar_false')
        items.append((verdict, f'{other}：{reason}'))
        details[other] = {'verdict': verdict, 'reason': reason}
    return {'criterion': '完整方法的误达率显著低于各消融',
            'verdict': _overall(items), 'comparisons': details,
            'reasons': [f'{other}：{detail["reason"]}'
                        for other, detail in details.items()]}


def judge_fusion(paired, present):
    """融合判据：昏暗×中/高干扰 与 动态喷射中，确认率与有效覆盖显著更高、
    误达率不更高（比较对象含 fixed_weight）。"""
    items, details = [], {}
    for other in FUSION_TARGETS:
        for subset in ('dim_medium_high', 'dynamic_spray'):
            label = f'{other}@{subset}'
            block = paired.get((subset, other))
            if block is None:
                reason = _missing_reason(other, present)
                items.append(('无法判定', f'{label}：{reason}'))
                details[label] = {'verdict': '无法判定', 'reason': reason}
                continue
            sub = {'confirm': _significant_high(block, 'mcnemar_confirm'),
                   'coverage': _coverage_high(block),
                   'false_not_higher': _false_not_higher(block)}
            verdict = _overall(list(sub.values()))
            reason = '；'.join(f'{name}={v}（{r}）'
                              for name, (v, r) in sub.items())
            items.append((verdict, f'{label}：{reason}'))
            details[label] = {'verdict': verdict, 'reason': reason, **sub}
    return {'criterion': ('在"昏暗 × 中/高干扰"和"动态喷射中"条件下，完整方法的'
                          '确认率与有效覆盖都显著高于单相机和单 LiDAR（比较对象含 '
                          'fixed_weight），且误达率不更高'),
            'verdict': _overall(items), 'comparisons': details,
            'reasons': [f'{label}：{details[label]["reason"]}' for label in details]}


def judge_timing(paired, present):
    """时序判据（记录，不作关卡）：动态条件下 full 对比去时序滤波/单帧滤波。"""
    items, details = [], {}
    for other in TIMING_TARGETS:
        label = f'{other}@dynamic_all'
        block = paired.get(('dynamic_all', other))
        if block is None:
            reason = _missing_reason(other, present)
            items.append(('无法判定', f'{label}：{reason}'))
            details[label] = {'verdict': '无法判定', 'reason': reason}
            continue
        sub = {'confirm': _significant_high(block, 'mcnemar_confirm'),
               'coverage': _coverage_high(block),
               'false_not_higher': _false_not_higher(block)}
        verdict = _overall(list(sub.values()))
        reason = '；'.join(f'{name}={v}（{r}）'
                          for name, (v, r) in sub.items())
        items.append((verdict, f'{label}：{reason}'))
        details[label] = {'verdict': verdict, 'reason': reason, **sub}
    return {'criterion': '动态条件下完整方法对比去时序滤波/单帧滤波',
            'note': '记录，不作关卡',
            'verdict': _overall(items), 'comparisons': details,
            'reasons': [f'{label}：{details[label]["reason"]}' for label in details]}


# ---- 主流程 ----

def analyze(collect, calibration_path, val, output, margin_c=None, limit=None):
    """离线复算并写出 summary.json；返回摘要字典。"""
    calibration = json.loads(Path(calibration_path).read_text())
    if margin_c is not None:
        margin_info = {'margin_c': float(margin_c),
                       'margin_c_plus': max(float(margin_c), 0.),
                       'alpha': ALPHA, 'source': 'manual',
                       'feasible': None, 'n_scenarios': None, 'k': None,
                       'skipped_rows': 0}
    else:
        margin_info = conformal_from_val(val, calibration, limit=limit)
    if not margin_info['feasible'] and margin_info['source'] != 'manual':
        print('警告：保形校准不可行（验证工况 < 19），margin_c=inf，'
              '判决将无法输出 achieved', flush=True)
    records, notes = build_units(collect, calibration, margin_info, limit=limit)
    if not records:
        raise SystemExit('没有可分析的单元（检查校准组与 cells 文件）')
    present = sorted({variant for record in records
                      for variant in record['variants']})
    paired = {}
    for other in [v for v in ABLATIONS if v in present]:
        for subset in SUBSETS:
            block = paired_block(records, other, subset)
            if block is not None:
                paired[(subset, other)] = block
    summary = {
        'experiment': 'E3.2 消融离线分析（补正计划 5.B）',
        'inputs': {'collect': str(collect), 'calibration': str(calibration_path),
                   'val': str(val), 'limit': limit},
        'rule': {'achieved': 'fraction_lower − 0.90 > c⁺（严格大于，D4/D5）',
                 'not_achieved': 'fraction_upper < 0.90',
                 'c_plus': 'max(c, 0)', 'cellwise': 'c = 0，其余同完整方法',
                 'no_sigma': "assess mode='fixed'，其余同完整方法"},
        'conformal': margin_info,
        'variants_present': present,
        'units': len(records),
        'groups': group_summary(records),
        'common_cells': common_cell_tables(records),
        'paired_tests': {f'{subset}|{other}': block
                         for (subset, other), block in sorted(paired.items())},
        'criteria': {'main': judge_main(paired, present),
                     'fusion': judge_fusion(paired, present),
                     'timing': judge_timing(paired, present)},
        'notes': sorted(notes.items()),
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output/'summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--collect',
                        default=str(ROOT/'results/thesis/E3.2/v2.1/collect'))
    parser.add_argument('--val',
                        default=str(ROOT/'results/thesis/E3.0/v2.1/collect'))
    parser.add_argument('--calibration',
                        default=str(ROOT/'results/thesis/E3.0/v2.1/calibration.json'))
    parser.add_argument('--output',
                        default=str(ROOT/'results/thesis/E3.2/v2.1/analysis'))
    parser.add_argument('--margin-c', type=float, default=None,
                        help='手动指定保形裕量 c（跳过验证集复算）')
    parser.add_argument('--limit', type=int, default=None,
                        help='只分析前 N 个工况（冒烟用）')
    args = parser.parse_args()
    summary = analyze(args.collect, args.calibration, args.val, args.output,
                      margin_c=args.margin_c, limit=args.limit)
    print(json.dumps({
        'conformal': summary['conformal'],
        'variants_present': summary['variants_present'],
        'units': summary['units'],
        'criteria': {name: {'verdict': block['verdict'],
                            'reasons': block['reasons'][:6]}
                     for name, block in summary['criteria'].items()},
    }, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
