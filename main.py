"""Run the entire study end to end.

Executes the four stages in order and then gathers the report figures into `report/figures/`
so the LaTeX report is self-contained:

    1. Strategy backtest              -> results/
    2. Volatility predictability      -> results/vol_forecast/
    3. Directional-skill evaluation   -> results/phase2/
    4. Robustness / selection bias    -> results/phase3/

Each stage is the same self-contained script you can run on its own (`python run_*.py`); it
re-runs the shared walk-forward internally, so this convenience wrapper is a few minutes of
compute in exchange for one command. Run:  python main.py
"""

import importlib
import os
import shutil
import time

STAGES = [
    ('1/4  Strategy backtest',            'run_strategy'),
    ('2/4  Volatility predictability',    'run_vol_analysis'),
    ('3/4  Directional-skill evaluation', 'run_evaluation'),
    ('4/4  Robustness / selection bias',  'run_robustness'),
]

# Curated figures embedded in README / report, copied into report/figures/.
REPORT_FIGURES = [
    'results/equity_regime.png',
    'results/vol_forecast/vol_forecast_skill.png',
    'results/vol_forecast/regime_separation.png',
    'results/phase2/skill_comparison.png',
    'results/phase2/baseline_equity.png',
    'results/phase2/sharpe_bootstrap.png',
    'results/phase3/threshold_heatmap.png',
    'results/phase3/deflated_sharpe.png',
    'results/phase3/nested_equity.png',
    'results/phase3/cost_sweep.png',
]


def _banner(text):
    print('\n' + '#' * 72)
    print(f'#  {text}')
    print('#' * 72)


def collect_report_figures(dest='report/figures'):
    os.makedirs(dest, exist_ok=True)
    copied = 0
    for src in REPORT_FIGURES:
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(dest, os.path.basename(src)))
            copied += 1
        else:
            print(f'  [warn] missing figure: {src}')
    print(f'  copied {copied}/{len(REPORT_FIGURES)} figures -> {dest}/')


def main():
    t0 = time.time()
    for label, module_name in STAGES:
        _banner(label)
        importlib.import_module(module_name).main()
    _banner('Collecting report figures')
    collect_report_figures()
    print(f'\nAll stages complete in {time.time() - t0:.0f}s. '
          f'Results in results/**, figures in report/figures/.')


if __name__ == '__main__':
    main()
