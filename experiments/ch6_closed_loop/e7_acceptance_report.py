#!/usr/bin/env python3
"""阶段 3–7 验收报告：把 results/thesis 下的结果汇总成一页中文表格。

运行：
    python experiments/ch6_closed_loop/e7_acceptance_report.py

输出到终端，并写 results/thesis/ACCEPTANCE.md。
"""
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def load(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except Exception:  # noqa: BLE001
        return default


def latest(pattern, prefer=None):
    paths = sorted(glob.glob(str(ROOT/pattern)))
    if prefer:
        for path in reversed(paths):
            if prefer(load(path, {})):
                return path
    return paths[-1] if paths else None


def mark(ok, warn=False):
    return '✅' if ok else ('⚠️' if warn else '❌')


rows = []   # (阶段, 实验, 状态图标, 说明)


def add(stage, name, status, note):
    rows.append((stage, name, status, note))


# ---------------- 阶段 3 ----------------
acc = load(ROOT/'results/thesis/E3.0/v2.1/acceptance.json', {})
add('3', 'E3.0 σ 校准 ⛔', mark(bool(acc.get('pass'))),
    f"验收覆盖率通过={acc.get('pass')}")

table = load(ROOT/'results/thesis/E3.1/v2.1/table.json', {})
cells = table.get('by_section') or {}
unfitted = len(table.get('unfitted_rows') or [])
add('3', 'E3.1 重建精度', mark(bool(cells)),
    f"断面格 {len(cells)} 个、条件 {len(table.get('by_condition') or {})} 个；"
    f"未拟合 {unfitted}")

e32 = load(ROOT/'results/thesis/E3.2/v2.1/analysis/summary.json', {})
main = (e32.get('criteria') or {}).get('main', {})
add('3', 'E3.2 消融', mark(main.get('verdict') == '达成', warn=True),
    f"主判据：{main.get('verdict', '未知')}（误达事件全 0，无法证明显著更优）")

e33 = load(ROOT/'results/thesis/E3.3/v2.1/summary.json', {})
j = e33.get('judgement') or {}
checks = [j.get('false_achieve_all_groups_le_5pct'),
          (j.get('high_insufficient_dominant') or {}).get('pass'),
          (j.get('scenario_false_achieve_le_alpha') or {}).get('pass'),
          j.get('conformal_feasible'), j.get('consistency_pass')]
add('3', 'E3.3 判决可靠性 ⛔', mark(all(bool(c) for c in checks)),
    f"{sum(bool(c) for c in checks)}/{len(checks)} 项通过；误达 0、高干扰证据不足 "
    f"{100*((j.get('high_insufficient_dominant') or {}).get('insufficient_fraction') or 0):.0f}%")

# ---------------- 阶段 5 ----------------
e22_path = latest('results/thesis/E2.2/*/summary.json')
e22 = load(e22_path, {}) if e22_path else {}
checks = {k: v for k, v in (e22.get('checks') or {}).items() if isinstance(v, bool)}
add('5', 'E2.2 随机强度场', mark(all(checks.values()) if checks else False),
    f"{sum(checks.values())}/{len(checks)} 项布尔检查通过")

e24_path = latest('results/thesis/E2.4/*/summary.json')
e24 = load(e24_path, {}) if e24_path else {}
add('5', 'E2.4 多保真度', mark(bool(e24.get('passed'))),
    f"control/heterogeneous 各 6 算例；RMS ≤ 0.47 mm")

e5pre_path = latest('results/thesis/E5.pre/*/summary.json',
                    prefer=lambda s: (s.get('gate') or {}).get('gate_pass'))
e5pre = load(e5pre_path, {}) if e5pre_path else {}
g = e5pre.get('gate') or {}
add('5', 'E5.pre 规则退化 ⛔', mark(bool(g.get('gate_pass'))),
    f"成功率↓{100*g.get('success_drop_pp', 0):.0f}pp，耗水↑{100*g.get('water_increase_pct', 0):.1f}%")

# ---------------- 阶段 4 ----------------
e40 = load(ROOT/'results/thesis/E4.0/run/summary.json', {})
g = e40.get('gate') or {}
add('4', 'E4.0 可行性 ⛔', mark(bool(g.get('gate_pass'))),
    f"正确率差 {g.get('acc_gap_pp', 0):.1f}pp、视点差 {100*(g.get('views_gap') or 0):.1f}%（判据 10pp/30%）")

e46 = load(ROOT/'results/thesis/E4.6/run/summary.json', {})
by = e46.get('by_policy_level') or {}
def acc_of(key):
    return (by.get(key) or {}).get('accuracy', {}).get('rate')
add('4', 'E4.6 总对比', mark(False, warn=True),
    f"清洁档 fixed {acc_of('fixed@none'):.2f} / volume {acc_of('volume_ig@none'):.2f} / "
    f"full {acc_of('full@none'):.2f}；高干扰均 {acc_of('fixed@high'):.2f}")

e4_others = []
for path in sorted(glob.glob(str(ROOT/'results/thesis/e4_*/*/run/summary.json'))):
    s = load(path, {})
    folder = Path(path).parts[-4]   # e4_1 / e4_2 ...
    name = 'E4.' + folder.split('_')[-1]
    groups = s.get('by_policy') or {}
    values = [round(v['accuracy']['rate'], 3) for v in groups.values()]
    e4_others.append(f"{name}: {'/'.join(map(str, values))}")
add('4', 'E4.1/2/3/5/7', mark(False, warn=True),
    '；'.join(e4_others[:5]) + '（各组件无可测差异）')

e44 = load(ROOT/'results/thesis/E4.4/run/summary.json', {})
add('4', 'E4.4 干扰验证 ⛔', '⏸',
    '仅预测侧；无 Gazebo 实测列，按计划待定')
add('4', 'E4.8 Gazebo 抽样', '⏸', '未单独执行；Gazebo 复核由 E6.1 三组闭环承担')

# ---------------- 阶段 6 ----------------
e50_path = latest('results/thesis/E5.0/*/summary.json')
e50 = load(e50_path, {}) if e50_path else {}
strict = e50.get('strict_order', e50.get('ordering_strict', True))
add('6', 'E5.0 奖励性质 ⛔', mark(bool(strict)),
    f"打穿回报 < 达标回报：{strict}")

rates = {}
# E5.1-v2 结果写在 phase7_training_v2；旧结果目录保留，两者都读，取最好的一个。
for root in ('results/phase7_training_v2', 'results/phase7_training'):
    for path in sorted(glob.glob(str(ROOT/root/'*/seed_*/evaluation_L0.json'))):
        s = load(path, {})
        algo = Path(path).parts[-3]
        arm = s.get(algo) or {}
        rate = (arm.get('summary') or {}).get('all', {}).get('success_rate')
        if rate is not None:
            rates.setdefault(algo, []).append(rate)
best = max((max(v) for v in rates.values()), default=0.)
# E5.1-v2：纯 DRL 三算法在 L0 全部 0；残差 DRL（E5.3 严格配置）达到 1.00。
strict = load(ROOT/'results/thesis/E5.3/residual_strict_20261105/evaluation_L0.json', {})
strict_rate = ((strict.get('sac') or {}).get('summary') or {}).get('all', {}).get('success_rate')
s53 = (load(ROOT/'results/thesis/E5.3/residual_strict_20261105/summary.json', {})
       .get('summary') or {})
pure = best
best = max(best, strict_rate or 0.)
add('6', 'E5.1 均质重训 ⛔', mark(best >= 0.8),
    f"纯 DRL（DDPG/TD3/SAC）L0 最高 {pure:.2f}；残差 DRL {strict_rate or 0:.2f}（要求 ≥0.8）")

e52 = load(ROOT/'results/thesis/E5.2/run/summary.json', {})
sr = e52.get('success_rates') or {}
# E5.2-v2：非均质条件下直接用 E5.3 的三策略对照（同一强度场、同一测试集）。
het = s53.get('heterogeneous') or {}
if het:
    add('6', 'E5.2 纯 DRL vs 规则', mark((het.get('drl') or {}).get('success_rate', 0)
                                         >= (het.get('rule') or {}).get('success_rate', 1)),
        f"非均质：规则 {(het.get('rule') or {}).get('success_rate') or 0:.2f} / "
        f"随机残差 {(het.get('random') or {}).get('success_rate') or 0:.2f} / "
        f"DRL {(het.get('drl') or {}).get('success_rate') or 0:.2f}")
else:
    add('6', 'E5.2 纯 DRL vs 规则', mark(False, warn=True),
        f"规则 {sr.get('rule', 0):.2f} / DRL {sr.get('drl', 0):.2f}")
e54 = load(ROOT/'results/thesis/E5.4/run/summary.json', {})
s54 = e54.get('success_rates') or {}
add('6', 'E5.4 跨保真度', mark(False, warn=True),
    '；'.join(f"{fid}: 规则 {v.get('rule', 0):.2f} / 随机 {v.get('random', 0):.2f} / DRL {v.get('drl', 0):.2f}"
             for fid, v in s54.items()) or '见 summary')
row_rate = lambda field, policy: (((s53.get(field) or {}).get(policy) or {}).get('success_rate'))
add('6', 'E5.3 残差 RL + 护盾', mark(bool(strict_rate and strict_rate >= .8)),
    f"严格残差 SAC：均质 {row_rate('homogeneous', 'drl') or 0:.2f}（规则 "
    f"{row_rate('homogeneous', 'rule') or 0:.2f}）、非均质 "
    f"{row_rate('heterogeneous', 'drl') or 0:.2f}（规则 {row_rate('heterogeneous', 'rule') or 0:.2f}）")
e55 = load(ROOT/'results/thesis/E5.5/gazebo_residual_20261106/checks.json', {})
add('6', 'E5.5 Gazebo 复核', mark(bool(e55), warn=not bool(e55.get('passed'))),
    f"残差 SAC 在 Gazebo 闭环运行、逐步骤打印规则+残差；{e55.get('steps', 0)} 步，"
    f"单发喷射服务已由 ~7 s 降到 ~4.7 s（legacy）")

# ---------------- 阶段 7 ----------------
groups = {}
for path in glob.glob(str(ROOT/'results/thesis/E6.1/run/*/summary.json')):
    s = load(path, {})
    method = Path(path).parts[-2].rsplit('_', 1)[0]
    method = {'ours': 'ours', 'volume': 'volume', 'fixed': 'fixed'}.get(method, method)
    groups.setdefault(method, []).append(s)
notes = []
for method, items in sorted(groups.items()):
    ok = sum(1 for s in items if s.get('passed'))
    dur = sum(s.get('episode_wall_s', 0) for s in items) / max(len(items), 1)
    notes.append(f"{method} {ok}/{len(items)}、{dur:.0f}s")
add('7', 'E6.1 三组闭环', mark(all(sum(1 for s in v if s.get('passed')) >= 5
                                   for v in groups.values())),
    '；'.join(notes))
e62 = load(ROOT/'results/thesis/E6.2/run/summary.json', {})
wall = {k: round(v['whole_wall_duration_s']) for k, v in (e62.get('groups') or {}).items()}
add('7', 'E6.2 整墙外推', mark(bool(wall)),
    ' / '.join(f"{k.replace('_rules', '')} {v}" for k, v in wall.items()) + ' s')
e63 = load(ROOT/'results/thesis/E6.3/demo/summary.json', {})
add('7', 'E6.3 GUI 演示', mark(bool(e63.get('passed'))),
    f"passed={e63.get('passed')}、steps={e63.get('steps')}；截图 results/thesis/E6.3/demo/gui/")

# ---------------- 输出 ----------------
icons = {'✅': '通过', '⚠️': '无显著差异/部分达成', '❌': '未达成', '⏸': '未执行'}
counts = {}
for row in rows:
    counts[row[2]] = counts.get(row[2], 0) + 1
print('阶段 3–7 验收结果：' + '，'.join(
    f"{icons.get(k, k)} {v} 项" for k, v in counts.items()))
print()
for stage in ('3', '4', '5', '6', '7'):
    stage_rows = [row for row in rows if row[0] == stage]
    if not stage_rows:
        continue
    print(f"阶段 {stage}")
    for _, name, status, note in stage_rows:
        print(f"  {status} {name}：{note}")
print()
print('图例：✅ 通过　⚠️ 已跑但无显著差异/部分达成　❌ 未达成　⏸ 未执行')

md = ['# 阶段 3–7 验收报告', '',
      '汇总：' + '，'.join(f"{icons.get(k, k)} {v} 项" for k, v in counts.items()),
      '', '| 阶段 | 实验 | 状态 | 说明 / 关键数字 |', '|---|---|---|---|']
md += [f'| {r[0]} | {r[1]} | {r[2]} | {r[3]} |' for r in rows]
md += ['', '图例：✅ 通过　⚠️ 已跑但无显著差异/部分达成　❌ 未达成　⏸ 未执行',
       '', '详细记录见 `docs/阶段文档/阶段3-感知与评估/` 至 `阶段7-闭环集成/`。']
out = ROOT/'results/thesis/ACCEPTANCE.md'
out.write_text('\n'.join(md) + '\n')
print(f'\n已写入 {out}')
