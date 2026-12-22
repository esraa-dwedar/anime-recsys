#!/usr/bin/env python3
"""Run extracted AnimeSpark V2 phase scripts in original notebook order."""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PHASES = ['src/pipeline/p00_environment.py', 'src/pipeline/p01_ingestion.py', 'src/pipeline/p02_preprocessing.py', 'src/pipeline/p03_parquet.py', 'src/pipeline/p04_eda.py', 'src/pipeline/p05_split.py', 'src/pipeline/p05b_visualization.py', 'src/models/p06_popularity.py', 'src/models/p07_collaborative_filtering.py', 'src/models/p08_als.py', 'src/models/p09_content.py', 'src/evaluation/p10_metrics.py', 'src/experiments/p11_tuning.py', 'src/evaluation/p12_final_comparison.py', 'src/experiments/p13_scalability.py', 'src/experiments/p14_cold_start.py', 'src/experiments/p15_quality.py', 'src/experiments/p15b_learning_curves.py', 'src/evaluation/p15c_extended_comparison.py', 'src/evaluation/p16_verification.py', 'src/serving/p17_streamlit.py', 'src/serving/p17b_nextjs.py', 'src/reporting/p18_documentation.py', 'src/reporting/p19_report.py', 'src/reporting/p20_export_pipeline.py', 'src/reporting/p21_submission_archive.py']

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, help='Directory containing anime.csv and rating.csv')
    parser.add_argument('--profile', choices=('smoke','development','full'), default=os.getenv('ANIMESPARK_PROFILE','full'))
    parser.add_argument('--work', type=Path, help='Output base directory')
    parser.add_argument('--no-tuning', action='store_true')
    parser.add_argument('--no-scalability', action='store_true')
    parser.add_argument('--no-advanced', action='store_true')
    parser.add_argument('--no-learning-curves', action='store_true')
    parser.add_argument('--dashboard-test', action='store_true')
    parser.add_argument('--check', action='store_true', help='Compile each script without importing Spark or executing training')
    args = parser.parse_args()
    if args.check:
        for rel in PHASES:
            compile((ROOT / rel).read_text(encoding='utf-8'), str(ROOT / rel), 'exec')
        print(f'{len(PHASES)} phase scripts compiled successfully.')
        return
    os.environ['ANIMESPARK_PROFILE'] = args.profile
    if args.dataset: os.environ['ANIMESPARK_DATASET'] = str(args.dataset.resolve())
    if args.work: os.environ['ANIMESPARK_WORK'] = str(args.work.resolve())
    for arg, env in [(args.no_tuning,'RUN_TUNING'), (args.no_scalability,'RUN_SCALABILITY'), (args.no_advanced,'RUN_ADVANCED'), (args.no_learning_curves,'RUN_LEARNING_CURVES')]:
        if arg: os.environ['ANIMESPARK_'+env] = '0'
    if args.dashboard_test: os.environ['ANIMESPARK_RUN_DASHBOARD_TEST']='1'
    os.environ.setdefault('MPLBACKEND','Agg')
    # The original notebook shares variables and functions between cells.
    # Use the main module namespace so Spark can serialize the original UDFs.
    ns = globals()
    for rel in PHASES:
        path = ROOT / rel
        print(f'\n=== {rel} ===', flush=True)
        exec(compile(path.read_text(encoding='utf-8'), str(path), 'exec'), ns, ns)

if __name__ == '__main__':
    main()
