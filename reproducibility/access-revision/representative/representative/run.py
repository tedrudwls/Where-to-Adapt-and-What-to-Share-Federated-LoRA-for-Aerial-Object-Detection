"""Plan, check and reproduce the frozen Primary group-random AB cell in a fresh workspace."""
import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys


HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
RECIPE = HERE / 'recipe.json'
RECIPE_SHA256 = '662d00a324255f938f668da72e4dcfe9601029591e8f121848969ee5516e92d2'


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def layout(args, recipe):
    work, raw, weights = args.work.resolve(), args.raw_root.resolve(), args.weights.resolve()
    for source in (PACKAGE, raw):
        ensure(work != source and work not in source.parents and source not in work.parents,
               'Choose a work directory disjoint from the package and raw image tree')
    ensure(work != weights and work not in weights.parents, 'Supply pretrained weights outside the new work directory')
    paths = {'raw': raw, 'weights': weights, 'results': work / 'results', 'logs': work / 'logs',
             'split': work / 'data_check/dataset/cells/group_random_reference_s42/manifest.json'}
    paths.update(experiment=paths['results'] / recipe['id'], logfile=paths['logs'] / (recipe['id'] + '.log'))
    return {key: str(value) for key, value in paths.items()}


def command(recipe, paths):
    args = [word.format_map(paths) for word in recipe['flags']]
    return [sys.executable, '-u', str(PACKAGE / 'scripts/run_video_portable.py'), '--project',
            str(PACKAGE / 'core'), '--launch-training', '--'] + args


def core_pins(recipe):
    result = {}
    for rel, digest in recipe['core_source_sha256'].items():
        observed = sha(PACKAGE / 'core' / rel)
        allowed = {digest}
        if rel == 'configs/config.py':
            allowed.add(recipe['portable_config_sha256'])
        ensure(observed in allowed, 'Training source differs: ' + rel)
        result[rel] = observed
    return result


def split_digest(manifest):
    # These three fields name the same local files in different installations.
    content = {k: v for k, v in manifest.items() if k not in ('dataset_root', 'client_yamls', 'full_yaml')}
    return hashlib.sha256(json.dumps(content, sort_keys=True, separators=(',', ':'), allow_nan=False,
                                     ensure_ascii=True).encode('utf-8')).hexdigest()


def check_inputs(work, recipe, paths):
    ensure(sha(paths['weights']) == recipe['base_sha256'], 'Pretrained RT-DETR-L checksum differs')
    check = work / 'data_check'
    dataset = check / 'dataset'
    receipt = read(check / 'acceptance_receipt.json')
    ensure(receipt['status'] == 'pass' and receipt['training_performed'] is False,
           'Run scripts/prepare_aod4.py build to complete data acceptance first')
    ensure((check / 'READY').read_text().strip() == sha(dataset / 'metadata_sha256.json')
           == receipt['dataset_metadata_sha256'], 'Rebuilt data acceptance digest differs')
    ensure(sha(PACKAGE / 'video_loader/loader.py') == receipt['package_loader_sha256'],
           'Installed video loader differs from acceptance')
    source = read(dataset / 'source_binding.json')
    ensure(Path(source['raw_root']).resolve() == Path(paths['raw']), 'Raw directory differs from acceptance')
    manifest = read(paths['split'])
    ensure(Path(manifest['dataset_root']).resolve() == dataset and
           split_digest(manifest) == recipe['split_semantic_sha256'], 'Scientific partition differs from frozen partition')
    ensure((PACKAGE / 'scripts/run_video_portable.py').is_file(), 'Missing training wrapper')
    return {'split_file_sha256': sha(paths['split']), 'split_scientific_fields_sha256': split_digest(manifest),
            'published_recipe_sha256': sha(RECIPE), 'pretrained_sha256': recipe['base_sha256'],
            'core_source_sha256': core_pins(recipe), 'data_acceptance_sha256': sha(check / 'acceptance_receipt.json')}


def verify_result(recipe, paths):
    cell = Path(paths['experiment'])
    manifest_file = cell / 'run_manifest.json'
    result_file = cell / 'fl_validation_results.json'
    manifest, result = read(manifest_file), read(result_file)
    expected = {key: value.format_map(paths) if isinstance(value, str) else value
                for key, value in recipe['manifest_arguments'].items()}
    ensure(manifest['status'] == 'complete' and manifest['arguments'] == expected,
           'Completed run manifest and normalized training recipe differ')
    ensure(manifest['model_weight_sha256'] == recipe['base_sha256'] and
           manifest['split_file_sha256'] == result['split_manifest_sha256'] == sha(paths['split']),
           'Completed training points to different base weights or split')
    ensure(result['status'] == 'complete' and result['test_evaluation_performed'] is False
           and result['result_kind'] == 'federated_validation_only', 'Expected a completed validation-only training result')
    history = result['round_metrics']
    ensure(result['rounds_planned'] == result['rounds_executed'] == 20 and result['local_epochs'] == 5
           and [r['round'] for r in history] == list(range(1, 21)), 'Twenty complete rounds required')
    values = [float(r['client_summary']['AP']['macro_mean']) for r in history]
    ensure(all(map(math.isfinite, values)), 'Validation history contains a non-finite AP')
    selected = result['selection']
    ensure(selected['criterion'] == 'best_macro_client_local_val_AP' and
           selected['round'] == 1 + values.index(max(values)), 'Earliest maximum validation round differs')
    ensure(selected['checkpoint'] == 'weights/best_federated.pt', 'Selected checkpoint path differs')
    best = cell / selected['checkpoint']
    ensure(sha(best) == selected['checkpoint_sha256'], 'Selected checkpoint has a different checksum')
    return {'status': 'fresh_training_and_validation_verified', 'cell': recipe['id'],
            'rounds': 20, 'selected_round': selected['round'], 'selected_checkpoint_sha256': selected['checkpoint_sha256'],
            'best_validation_macro_AP': max(values), 'test_evaluation_performed': False,
            'validation_result_sha256': sha(result_file), 'run_manifest_sha256': sha(manifest_file),
            'observed_runtime': {k: manifest[k] for k in recipe['accepted_env']}}


def execute(args):
    ensure(sha(RECIPE) == RECIPE_SHA256, 'Representative recipe checksum differs')
    recipe = read(RECIPE)
    work = args.work.resolve()
    paths = layout(args, recipe)
    argv = command(recipe, paths)
    if args.action == 'plan':
        print(shlex.join(argv))
        return
    pins = check_inputs(work, recipe, paths)
    if args.action == 'check':
        print(json.dumps(pins, indent=2))
        return
    if args.action == 'verify':
        print(json.dumps(verify_result(recipe, paths), indent=2))
        return
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').strip()
    ensure(visible and ',' not in visible and visible != '-1', 'Set CUDA_VISIBLE_DEVICES to one GPU index or UUID')
    ensure(not Path(paths['experiment']).exists() and not Path(paths['logfile']).exists(),
           'This cell already has training outputs; choose a fresh work directory')
    # Atomic creation prevents duplicate launches while retaining an interrupted run for inspection.
    attempt = work / 'training_attempt'
    attempt.mkdir(exist_ok=False)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='1042', PYTHONUNBUFFERED='1',
               CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', YOLO_CONFIG_DIR=str(work / 'ultralytics_settings'),
               MPLCONFIGDIR=str(work / 'matplotlib_cache'), YOLO_AUTOINSTALL='False')
    env.pop('PYTHONPATH', None)
    write(attempt / 'request.json', {'argv': argv, 'inputs': pins, 'started_utc': utc(), 'physical_gpu_mask': visible,
                                    'package_ledger_sha256': sha(PACKAGE / 'SHA256SUMS'),
                                    'python': platform.python_version()})
    completed = subprocess.run(argv, cwd=work, env=env)
    if completed.returncode:
        write(attempt / 'exit.json', {'exit_code': completed.returncode, 'finished_utc': utc()})
        raise SystemExit(completed.returncode)
    outcome = verify_result(recipe, paths)
    write(attempt / 'training_receipt.json', dict(outcome, finished_utc=utc()))
    print(json.dumps(outcome, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'check', 'train', 'verify'])
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--raw-root', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    execute(parser.parse_args())
