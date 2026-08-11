"""Select on development collections, then evaluate ONE candidate on holdout."""
import argparse
import itertools
import json
from pathlib import Path

import accuracy_evaluation as evaluation
import folder_embedding
import folder_grouping
import playground


def candidates():
    for backend in ('mobilenet', 'clip'):
        yield {'backend': backend, 'grouping': dict(folder_grouping.BASELINE)}
        for method, size, samples, strength, consistency in itertools.product(
                ('eom', 'leaf'), (3, 5), (2, 3), (.5, .75), (False, True)):
            yield {'backend': backend, 'grouping': folder_grouping.validate(
                {'method': method, 'min_size': size, 'min_samples': samples,
                 'strength': strength, 'consistency': consistency})}


def improves(baseline, candidate, objective='balanced'):
    # Better purity alone can be achieved by rejecting everything. Require both
    # higher total success and no loss of coverage, while reducing wrong grouping.
    if objective == 'precision':
        return (candidate['assigned_accuracy'] > baseline['assigned_accuracy']
                and candidate['incorrectly_grouped'] < baseline['incorrectly_grouped']
                and candidate['coverage'] >= baseline['coverage'] - .05
                and candidate['success_rate'] >= baseline['success_rate'] - .02)
    return (candidate['success_rate'] > baseline['success_rate']
            and candidate['assigned_accuracy'] > baseline['assigned_accuracy']
            and candidate['coverage'] >= baseline['coverage']
            and candidate['incorrectly_grouped'] <= baseline['incorrectly_grouped'])


def no_regression(baseline, candidate, objective='balanced'):
    if objective == 'precision':
        return (candidate['assigned_accuracy'] >= baseline['assigned_accuracy']
                and candidate['incorrectly_grouped'] <= baseline['incorrectly_grouped']
                and candidate['coverage'] >= baseline['coverage'] - .05
                and candidate['success_rate'] >= baseline['success_rate'] - .02)
    return (candidate['success_rate'] >= baseline['success_rate']
            and candidate['assigned_accuracy'] >= baseline['assigned_accuracy']
            and candidate['coverage'] >= baseline['coverage']
            and candidate['incorrectly_grouped'] <= baseline['incorrectly_grouped'])


def select_on_development(trials, baseline, objective='balanced'):
    baseline_total = evaluation.totals(list(baseline.values()))
    eligible = [trial for trial in trials
                if improves(baseline_total, trial['summary'], objective)
                and all(no_regression(baseline[name], trial['collections'][name], objective) for name in baseline)]
    pool = eligible or trials
    # The test labels/results are not available to this selection function.
    order = ('assigned_accuracy', 'success_rate', 'coverage') if objective == 'precision' else ('success_rate', 'assigned_accuracy', 'coverage')
    return max(pool, key=lambda trial: tuple(trial['summary'][name] for name in order)), bool(eligible)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2), encoding='utf-8')
    temporary.replace(path)


def run(suite_path, output, activate=False, objective='balanced'):
    collections = evaluation.load_suite(suite_path)
    active = folder_embedding.selected_settings()
    cache = playground.ROOT / 'test_collections/embedding_cache'
    matrices = {}

    def assess(collection, settings):
        key = (collection['name'], settings['backend'])
        if key not in matrices:
            print(f"Preparing {collection['name']}/{settings['backend']}", flush=True)
            matrices[key] = evaluation.embeddings(collection['items'], settings['backend'], cache)
        return evaluation.evaluate(collection['items'], matrices[key], settings['grouping'])

    development = [c for c in collections if c['split'] == 'development']
    holdout = [c for c in collections if c['split'] == 'holdout']
    baseline_dev = {c['name']: assess(c, active) for c in development}
    trials = []
    for settings in candidates():
        results = {c['name']: assess(c, settings) for c in development}
        trials.append({'settings': settings, 'collections': results,
                       'summary': evaluation.totals(list(results.values()))})
    selected, dev_passed = select_on_development(trials, baseline_dev, objective)
    # Write the fixed choice before computing any holdout embeddings or scores.
    selection_path = output.with_name(output.stem + '-selection.json')
    write_json(selection_path, {'suite': str(Path(suite_path).resolve()), 'baseline': active,
                               'selected': selected['settings'], 'development_passed': dev_passed, 'objective': objective})
    baseline_test = {c['name']: assess(c, active) for c in holdout}
    candidate_test = {c['name']: assess(c, selected['settings']) for c in holdout}
    baseline_total = evaluation.totals(list(baseline_test.values()))
    candidate_total = evaluation.totals(list(candidate_test.values()))
    passed = (dev_passed and improves(baseline_total, candidate_total, objective)
              and all(no_regression(baseline_test[name], candidate_test[name], objective) for name in baseline_test))
    report = {'suite': str(Path(suite_path).resolve()), 'baseline_settings': active,
              'selected_settings': selected['settings'], 'candidate_count': len(trials), 'objective': objective,
              'development': {'baseline': baseline_dev, 'selected': selected,
                              'trials': [{'settings': t['settings'], 'summary': t['summary']} for t in trials]},
              'holdout': {'baseline': baseline_test, 'candidate': candidate_test,
                          'baseline_summary': baseline_total, 'candidate_summary': candidate_total},
              'passed': passed, 'activated': False,
              'limitation': 'Same-dataset held-out images; not a guarantee for personal photo collections. '
                            'Do not repeatedly tune against these holdout results.'}
    write_json(output, report)
    if activate and passed:
        write_json(folder_embedding.CONFIG, {**selected['settings'], 'benchmark': str(output.resolve())})
        report['activated'] = True
        write_json(output, report)
    for name, values in [('Baseline', baseline_total), ('Candidate', candidate_total)]:
        print(f"{name} holdout: {values['success_rate']:.1%} successful placements; "
              f"{values['assigned_accuracy']:.1%} assigned accuracy; {values['coverage']:.1%} coverage; "
              f"{values['incorrectly_grouped']} wrong assignments")
    print(f"Comparison passed: {passed}. Activated: {report['activated']}. Report: {output}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', type=Path, default=playground.ROOT / 'test_collections/caltech_accuracy/suite.json')
    parser.add_argument('--output', type=Path, default=playground.ROOT / 'test_collections/accuracy-report.json')
    parser.add_argument('--activate', action='store_true')
    parser.add_argument('--objective', choices=['balanced', 'precision'], default='balanced')
    args = parser.parse_args()
    if not args.suite.exists():
        parser.error('Run python app/prepare_accuracy_data.py after downloading caltech-101.zip.')
    if args.output.exists():
        parser.error('This report already exists. Preserve it and use a new --output path for another experiment.')
    run(args.suite, args.output, args.activate, args.objective)


if __name__ == '__main__':
    main()
