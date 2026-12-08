"""Export per-run and aggregate metrics from experiment output directories."""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, stdev
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation import metrics_from_counts

SCORES = ['precision', 'recall', 'f1', 'accuracy', 'specificity',
          'false_positive_rate', 'balanced_accuracy', 'mcc']
COUNTS = ['tp', 'fp', 'fn', 'tn']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dirs', type=Path, nargs='+')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if len(args.run_dirs) > 1 and args.output is None:
        parser.error('--output is required when combining directories')
    output = args.output or args.run_dirs[0]
    records = [json.loads(path.read_text(encoding='utf-8'))
               for folder in args.run_dirs for path in sorted(folder.glob('*.json'))]
    if not records:
        parser.error('no run JSON files found')
    if len({(record.get('model'), record.get('label_source'), record.get('evaluation_split'),
             record.get('prompt_version'), record.get('api_base_url')) for record in records}) != 1:
        parser.error('run directories use different labeling settings or evaluation splits')
    keys = [(record['dataset'], record['method'], record['budget'], record['seed'])
            for record in records]
    if len(set(keys)) != len(keys):
        parser.error('duplicate dataset, method, budget and seed')
    output.mkdir(parents=True, exist_ok=True)

    fields = ['dataset', 'method', 'seed', 'budget', 'label_source', 'evaluation_split',
              'status', 'positives_found', 'budget_used', 'errors', 'api_requests',
              'cache_hits', 'api_tokens_reported', 'sampling_seconds',
              'labeling_seconds', 'train_seconds', 'inference_seconds']
    for record in records:
        counts = record.get('metrics')
        if counts is not None:
            record['metrics'] = metrics_from_counts(**{key: counts[key] for key in COUNTS})
    with (output / 'summary.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields + SCORES + COUNTS)
        writer.writeheader()
        for record in records:
            row = {key: record.get(key) for key in fields}
            writer.writerow({**row, **(record.get('metrics') or {})})

    groups = defaultdict(list)
    for record in records:
        key = (record['dataset'], record['method'], record['budget'])
        groups[key].append(record)
    f1_groups = {}
    with (output / 'aggregate.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['dataset', 'method', 'budget', 'runs', 'scored_runs',
                         'mean_positive_labels', *[f'mean_{key}' for key in SCORES + COUNTS],
                         'sample_sd_f1'])
        for (dataset, method, budget), runs in sorted(groups.items()):
            metrics = [run['metrics'] for run in runs if run.get('metrics') is not None]
            means = [mean(score[key] for score in metrics) if metrics else None
                     for key in SCORES + COUNTS]
            values = [score['f1'] for score in metrics]
            deviation = stdev(values) if len(values) > 1 else None
            writer.writerow([dataset, method, budget, len(runs), len(metrics),
                             mean(run['positives_found'] for run in runs), *means, deviation])
            if metrics:
                f1_groups[dataset, method, budget] = (mean(values), deviation or 0)
    if not f1_groups:
        return

    import matplotlib.pyplot as plt

    datasets = sorted({dataset for dataset, _, _ in f1_groups})
    figure, axes = plt.subplots(1, len(datasets), squeeze=False,
                               figsize=(5 * len(datasets), 4), layout='constrained')
    for dataset, axis in zip(datasets, axes[0], strict=True):
        methods = sorted({method for name, method, _ in f1_groups if name == dataset})
        for method in methods:
            points = sorted((budget, *values)
                            for (name, choice, budget), values in f1_groups.items()
                            if (name, choice) == (dataset, method))
            budgets, averages, deviations = zip(*points)
            axis.errorbar(budgets, averages, yerr=deviations, capsize=3, marker='o', label=method)
        axis.set(title=dataset, xlabel='Label budget', ylabel='Mean F1', ylim=(0, 1.02))
        axis.legend()
    figure.suptitle('Mean F1 across scored runs (bars show one sample standard deviation)')
    figure.savefig(output / 'f1.png', dpi=160)


if __name__ == '__main__':
    main()
