"""阶段 3 论文图：覆盖率柱状图、RMSE 折线图、三分类混淆矩阵热图。

统一样式（与论文图一致）
- 表面 #fcfcfb，文字 #0b0b0b / 次要文字 #52514e，网格线极淡；
- 分类色只取校验过的前两槽（蓝 #2a78d6、橙 #eb6834），固定顺序、不循环；
- 混淆矩阵为单一蓝色顺序色阶（#cde2fb → #0d366b），格子内标计数与行内比例；
- 2× 噪声档与 1× 档同图对比时用直接数值标签，不靠颜色单独区分。
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

SURFACE = '#fcfcfb'
TEXT = '#0b0b0b'
TEXT_SECONDARY = '#52514e'
GRID = '#d9d8d4'
SERIES = ('#2a78d6', '#eb6834')
BLUE_STEPS = ('#cde2fb', '#b7d3f6', '#9ec5f4', '#86b6ef', '#6da7ec',
              '#5598e7', '#3987e5', '#2a78d6', '#256abf', '#1c5cab',
              '#184f95', '#104281', '#0d366b')
SEQUENTIAL = LinearSegmentedColormap.from_list('thesis_blue', BLUE_STEPS)
LEVEL_ORDER = ('none', 'low', 'medium', 'high')
LEVEL_LABELS = {'none': 'none', 'low': 'low\n(120 m)', 'medium': 'medium\n(30 m)',
                'high': 'high\n(8 m)'}
COLOVERAGE_BAND = (.90, .98)


def _style(axis, title=None, xlabel=None, ylabel=None):
    axis.set_facecolor(SURFACE)
    axis.figure.patch.set_facecolor(SURFACE)
    axis.grid(True, axis='y', color=GRID, linewidth=.6, alpha=.7)
    axis.set_axisbelow(True)
    for side in ('top', 'right'):
        axis.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        axis.spines[side].set_color(GRID)
    axis.tick_params(colors=TEXT_SECONDARY, labelsize=8)
    if title:
        axis.set_title(title, color=TEXT, fontsize=10, loc='left')
    if xlabel:
        axis.set_xlabel(xlabel, color=TEXT_SECONDARY, fontsize=8)
    if ylabel:
        axis.set_ylabel(ylabel, color=TEXT_SECONDARY, fontsize=8)


def _lookup(summary, level, gear):
    """容忍 1 / 1.0 两种键写法。"""
    for key in (f'{level}|{gear:g}', f'{level}|{gear}', f'{level}|{gear:.1f}'):
        if key in summary:
            return summary[key]
    raise KeyError(f'missing summary key for {level}@{gear}')


def coverage_bar(summary, path, metric='coverage_raw_mean'):
    """干扰等级 × 噪声档的区间覆盖率；灰色带为 0.90–0.98 验收区。"""
    gears = sorted(_gears(summary))
    levels = [name for name in LEVEL_ORDER if name in _levels(summary)]
    figure, axis = plt.subplots(figsize=(5.2, 3.2))
    width = .34
    positions = np.arange(len(levels))
    axis.axhspan(*COLOVERAGE_BAND, color='#e8e7e2', zorder=0)
    for index, gear in enumerate(gears):
        values = [_lookup(summary, level, gear)[metric] for level in levels]
        offset = (index - (len(gears)-1)/2)*width
        bars = axis.bar(positions + offset, values, width=width*.94,
                        color=SERIES[index], label=f'{gear:g}× noise',
                        edgecolor=SURFACE, linewidth=1.2, zorder=3)
        for bar, value in zip(bars, values):
            axis.annotate(f'{value:.2f}', (bar.get_x()+bar.get_width()/2, value),
                          ha='center', va='bottom', fontsize=7, color=TEXT_SECONDARY,
                          xytext=(0, 2), textcoords='offset points')
    axis.axhline(.95, color=TEXT_SECONDARY, linewidth=.8, linestyle='--', zorder=2)
    axis.set_xticks(positions, [LEVEL_LABELS.get(level, level) for level in levels])
    axis.set_ylim(0., 1.02)
    _style(axis, 'interval coverage under interference',
           'interference level (visibility)', 'coverage |error| ≤ 1.96σ')
    axis.legend(frameon=False, fontsize=7, loc='lower left')
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def rmse_line(summary, path, metric='rmse_m_mean'):
    """干扰等级 × 噪声档的重建 RMSE（mm）。"""
    gears = sorted(_gears(summary))
    levels = [name for name in LEVEL_ORDER if name in _levels(summary)]
    positions = np.arange(len(levels))
    figure, axis = plt.subplots(figsize=(5.2, 3.0))
    for index, gear in enumerate(gears):
        values = [_lookup(summary, level, gear)[metric]*1000 for level in levels]
        axis.plot(positions, values, '-o', color=SERIES[index], linewidth=2,
                  markersize=8, markeredgecolor=SURFACE, markeredgewidth=1.2,
                  label=f'{gear:g}× noise')
        for x, value in zip(positions, values):
            axis.annotate(f'{value:.1f}', (x, value), fontsize=7,
                          color=TEXT_SECONDARY, xytext=(0, 7),
                          textcoords='offset points', ha='center')
    axis.set_xticks(positions, [LEVEL_LABELS.get(level, level) for level in levels])
    axis.set_ylim(bottom=0.)
    _style(axis, 'retreat reconstruction error',
           'interference level (visibility)', 'RMSE [mm]')
    axis.legend(frameon=False, fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def confusion_heat(block, path, title='verdict confusion'):
    """三分类混淆矩阵：行=判决，列=真值；格子标计数与行内比例。"""
    statuses = ('achieved', 'not_achieved', 'insufficient_evidence')
    truths = ('achieved', 'not_achieved')
    matrix = np.array([[block['matrix'][status][truth] for truth in truths]
                       for status in statuses], float)
    figure, axis = plt.subplots(figsize=(4.4, 3.4))
    image = axis.imshow(matrix, cmap=SEQUENTIAL, aspect='auto',
                        vmin=0., vmax=max(matrix.max(), 1.))
    row_totals = matrix.sum(axis=1, keepdims=True)
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            count = int(matrix[row, col])
            share = count/row_totals[row, 0] if row_totals[row, 0] else 0.
            color = '#ffffff' if matrix[row, col] > .55*max(matrix.max(), 1.) else TEXT
            axis.text(col, row, f'{count}\n{share:.0%}', ha='center', va='center',
                      fontsize=8, color=color)
    axis.set_xticks(range(len(truths)), ['achieved', 'not achieved'])
    axis.set_yticks(range(len(statuses)),
                    ['achieved', 'not achieved', 'insufficient'])
    axis.set_xlabel('truth', color=TEXT_SECONDARY, fontsize=8)
    axis.set_ylabel('verdict', color=TEXT_SECONDARY, fontsize=8)
    axis.tick_params(colors=TEXT_SECONDARY, labelsize=8)
    axis.set_title(title, color=TEXT, fontsize=10, loc='left')
    figure.colorbar(image, ax=axis, label='stage count', shrink=.85)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def level_variant_bar(summary, path, metric, title, ylabel, reference=None,
                      value_format='{:.3f}'):
    """横轴变体、按等级分组的柱状图（每个等级一个系列）。

    summary 的键为 `等级|变体`；等级顺序取首次出现顺序。
    """
    levels, variants = [], []
    for key in summary:
        level, variant = key.split('|')
        if level not in levels:
            levels.append(level)
        if variant not in variants:
            variants.append(variant)
    levels.sort(key=lambda name: LEVEL_ORDER.index(name) if name in LEVEL_ORDER
                else len(LEVEL_ORDER))
    variants.sort(key=lambda name: (name != 'full', name))
    positions = np.arange(len(variants))
    width = .34
    figure, axis = plt.subplots(figsize=(5.6, 3.2))
    for index, level in enumerate(levels):
        values = [summary.get(f'{level}|{variant}', {}).get(metric) for variant in variants]
        values = [0. if value is None else value for value in values]
        offset = (index - (len(levels)-1)/2)*width
        bars = axis.bar(positions + offset, values, width=width*.94,
                        color=SERIES[index], label=level,
                        edgecolor=SURFACE, linewidth=1.2, zorder=3)
        for bar, value in zip(bars, values):
            axis.annotate(value_format.format(value),
                          (bar.get_x()+bar.get_width()/2, value),
                          ha='center', va='bottom', fontsize=7, color=TEXT_SECONDARY,
                          xytext=(0, 2), textcoords='offset points')
    if reference is not None:
        axis.axhline(reference, color=TEXT_SECONDARY, linewidth=.8,
                     linestyle='--', zorder=2)
    axis.set_xticks(positions, variants, rotation=20, ha='right')
    _style(axis, title, None, ylabel)
    axis.legend(frameon=False, fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def _gears(summary):
    """从 `level|gear` 键中取出噪声档。"""
    return {float(key.split('|')[1]) for key in summary}


def _levels(summary):
    """从 `level|gear` 键中取出等级名。"""
    return {key.split('|')[0] for key in summary}
