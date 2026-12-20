"""Restore one frozen selected-best FL checkpoint on CPU without evaluation.

Run each record in a new child process so original/FAIR module namespaces and
random initialization cannot leak between records. Checkpoint restoration is
evaluation-only; no optimizer, training continuation, .val(), or test scoring is
performed here.
"""
import argparse
from collections import Counter
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from types import SimpleNamespace


REFERENCE_SHA = 'f1dc8b97e970ea9d4e4e3b54148ba45c2fb1eee1fe1e45bf2fa381a79d745a9c'
EXPECTED_TORCH = '2.5.1+cu124'
EXPECTED_CUDA = '12.4'
EXPECTED_ULTRALYTICS = '8.4.126'
KNOWN_METHODS = {'full_ft': (None, None), 'lora': ('A+B', None),
                 'fedsa_lora': ('A', 'B'), 'fixed_share_b_lora': ('B', 'A')}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    def invalid(value):
        raise ValueError('Non-finite JSON constant: ' + value)
    value = json.loads(Path(path).read_text(encoding='utf-8'), parse_constant=invalid)
    require(isinstance(value, dict), 'Expected a JSON object')
    return value


def save_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # The controller gives each child its own new receipt path. Never replace a
    # previous attempt or a training result.
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def check_reference_record(record):
    require(record.get('study') in ('primary', 'backbone', 'decoder', 'fair'), 'Unknown study')
    args = record['arguments']
    method = args.get('fl_method')
    require(method in KNOWN_METHODS and record['row']['method'] == method, 'Method identity differs')
    require(args.get('num_clients') == 3 and args.get('fl_rounds') == 20 and args.get('local_epochs') == 5,
            'Frozen client/round/local epoch budget differs')
    path = Path(record['selected_checkpoint'])
    expected = Path(args['exp_dir']) / 'weights/best_federated.pt'
    require(path.is_absolute() and path == expected, 'Only the exact selected best path is accepted; no fallback')
    digest = record.get('selected_checkpoint_sha256')
    require(isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest) is not None,
            'Invalid selected checkpoint SHA')
    selected = record.get('selected_round')
    require(type(selected) is int and 1 <= selected <= 20, 'Selected round must be an integer in1..20')
    gate = record['completion_gate']
    require(gate.get('status') == 'pass' and gate.get('selected_round') == selected
            and gate.get('rounds_executed') == 20 and gate.get('test_evaluation_performed') is False,
            'The final validation gate does not establish a full20-round selected checkpoint')
    require(gate['checkpoint_sha256']['best_federated.pt'] == digest,
            'Selected SHA differs from the strict completion receipt')
    require(record['evaluation_manifest'] == record['row']['manifest'] == args['split_file']
            and record['evaluation_manifest_sha256'] == record['row']['manifest_sha256']
            == gate['split_manifest_sha256'], 'Original accepted manifest identity differs')
    require(record['scientific_contract']['arguments'] == args,
            'Argument dictionary differs from its frozen scientific contract')
    return path


def load_selected_payload(record, torch):
    path = check_reference_record(record)
    require(path.is_file() and not path.is_symlink(), 'Selected checkpoint is missing or unsafe')
    before = path.stat()
    require(sha(path) == record['selected_checkpoint_sha256'], 'Selected checkpoint SHA changed')
    # No weights_only=False, safe-globals expansion, last-checkpoint fallback,
    # or checkpoint rewrite is allowed if this restricted load fails.
    payload = torch.load(str(path), map_location='cpu', weights_only=True)
    after = path.stat()
    require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
            == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
            and sha(path) == record['selected_checkpoint_sha256'], 'Checkpoint changed during restricted load')
    require(isinstance(payload, dict), 'Federated checkpoint must be a dictionary')
    return payload


def state_inventory(state, torch, label):
    require(isinstance(state, dict) and bool(state), label + ' must be a nonempty tensor dictionary')
    specs, dtypes = {}, Counter()
    parameters, byte_count = 0, 0
    for name, tensor in state.items():
        require(isinstance(name, str) and isinstance(tensor, torch.Tensor), label + ': invalid state entry')
        require(tensor.device.type == 'cpu' and tensor.layout == torch.strided and not tensor.is_quantized,
                label + '/' + name + ': only dense CPU tensors are accepted')
        if tensor.is_floating_point() or tensor.is_complex():
            require(bool(torch.isfinite(tensor).all().item()), label + '/' + name + ': non-finite tensor')
        specs[name] = {'shape': list(tensor.shape), 'dtype': str(tensor.dtype), 'elements': int(tensor.numel())}
        dtypes[str(tensor.dtype)] += int(tensor.numel())
        parameters += int(tensor.numel())
        byte_count += int(tensor.numel() * tensor.element_size())
    return {'tensor_count': len(state), 'elements': parameters, 'bytes': byte_count,
            'dtype_elements': dict(dtypes), 'tensors': specs, 'finite': True}


def match_state(provided, expected, torch, label, compare_values=False):
    require(set(provided) == set(expected), label + ': tensor key set differs')
    for key in expected:
        left, right = provided[key], expected[key]
        require(isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor), label + ': non-tensor entry')
        require(left.shape == right.shape and left.dtype == right.dtype and left.layout == right.layout,
                label + '/' + key + ': tensor shape/dtype/layout differs')
        if compare_values:
            require(torch.equal(left, right), label + '/' + key + ': restored tensor value differs')


def check_payload_metadata(payload, record, data_info):
    args = record['arguments']
    require(type(payload.get('schema_version')) is int and payload['schema_version'] == 5,
            'Expected schema5 checkpoints from the frozen new-video protocol')
    require(payload.get('checkpoint_kind') == 'federated_personalized'
            and payload.get('resume_capability') == 'evaluation_only_no_optimizer_scheduler_or_rng_state',
            'Not an evaluation-only personalized checkpoint')
    require(payload.get('selection') == 'best_macro_client_local_val_AP'
            and payload.get('round') == record['selected_round'], 'Checkpoint is not the frozen selected round')
    # A best bundle was written when it became best, often before round20.
    # The separate complete result/gate proves the final full20-round budget.
    executed = payload.get('training_rounds_executed')
    require(type(executed) is int and record['selected_round'] <= executed <= 20,
            'Selected checkpoint execution counter is inconsistent')
    require(payload.get('dataset', 'aod4') == args.get('dataset', 'aod4')
            and payload.get('fl_method') == args['fl_method'] and payload.get('num_clients') == 3,
            'Checkpoint dataset/method/client count differs')
    require(payload.get('class_names') == data_info['class_names']
            and payload.get('client_sample_counts') == data_info['client_sizes']
            and payload.get('split_manifest_sha256') == data_info['split_manifest_sha256']
            == record['evaluation_manifest_sha256'], 'Checkpoint class/client/manifest binding differs')
    require(payload.get('nonfloating_state_policy') == 'retain_previous_server_value', 'Nonfloating policy differs')
    expected_shared, expected_local = KNOWN_METHODS[args['fl_method']]
    require(payload.get('shared_lora_factor_role') == expected_shared
            and payload.get('local_lora_factor_role') == expected_local, 'Checkpoint factor-sharing roles differ')
    if record['study'] == 'fair':
        science = record['scientific_contract']['science']
        algorithm = science['aggregation_id']
        require(payload.get('aggregation_algorithm') == algorithm == record['completion_gate']['algorithm'],
                'FAIR aggregation metadata differs')
        runtime = payload.get('fair_runtime')
        require(isinstance(runtime, dict) and runtime == {
            'algorithm': algorithm, 'settings': science['refinement_settings'],
            'contract_sha256': record['completion_gate']['fair_runtime_contract_sha256']},
            'FAIR runtime/refinement contract metadata differs')
    metrics = payload.get('local_val_summary')
    require(isinstance(metrics, dict), 'Selected validation summary is missing')
    for metric in ('AP', 'AP50', 'AP75'):
        value = metrics.get(metric, {}).get('macro_mean')
        target = record['completion_gate']['validation_metrics'][metric]
        require(type(value) in (int, float) and math.isfinite(value) and
                math.isclose(value, target, rel_tol=0, abs_tol=1e-12), 'Selected validation ' + metric + ' differs')


def inspect_payload(payload, record, data_info, torch):
    check_payload_metadata(payload, record, data_info)
    shared = state_inventory(payload.get('shared_state'), torch, 'shared_state')
    role = KNOWN_METHODS[record['arguments']['fl_method']][1]
    states = payload.get('local_personalized_states')
    local = []
    if role is None:
        require(states is None, 'A shared method unexpectedly contains local factor states')
    else:
        require(isinstance(states, list) and len(states) == 3, 'One client-local factor state per client is required')
        keys = None
        for client, state in enumerate(states):
            local.append(state_inventory(state, torch, 'client%d_local_%s' % (client, role)))
            require(not (set(state) & set(payload['shared_state'])), 'Shared/local tensor sets overlap')
            require(keys is None or keys == set(state), 'Client-local factor key sets differ')
            keys = set(state)
    return {'shared_state': shared, 'local_factor_role': role, 'client_local_states': local}


def reset_seed(seed, torch):
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def restore_payload(payload, record, data_info, core, torch):
    inventory = inspect_payload(payload, record, data_info, torch)
    values = dict(record['arguments'])
    values['device'] = 'cpu'  # This field is not in the strict checkpoint compatibility manifest.
    args = SimpleNamespace(**values)
    require(core._checkpoint_compatibility_manifest(args) == payload.get('compatibility'),
            'Frozen argument/checkpoint compatibility manifest differs')
    reset_seed(int(args.seed), torch)
    models = core._new_client_models(args, data_info)
    require(len(models) == 3, 'Expected three client models')
    role = inventory['local_factor_role']
    for client, model in enumerate(models):
        require(model.local_personalized_factor_role() == role, 'Constructed client factor role differs')
        require(model.architecture_manifest() == payload.get('architecture'),
                'Constructed architecture/initialization/pretrained metadata differs')
        match_state(payload['shared_state'], model.get_aggregation_state(), torch, 'client%d/shared' % client)
        if role is not None:
            match_state(payload['local_personalized_states'][client], model.get_local_personalized_state(),
                        torch, 'client%d/local_%s' % (client, role))
    core._apply_checkpoint(payload, models, args, data_info)
    restored = []
    for client, model in enumerate(models):
        match_state(payload['shared_state'], model.get_aggregation_state(), torch,
                    'client%d/restored_shared' % client, compare_values=True)
        if role is not None:
            match_state(payload['local_personalized_states'][client], model.get_local_personalized_state(), torch,
                        'client%d/restored_local_%s' % (client, role), compare_values=True)
        require(core._frozen_base_sha256(model, refresh=True) == payload.get('frozen_base_sha256'),
                'Restored client frozen base differs')
        require(all(tensor.device.type == 'cpu' for tensor in model.model.state_dict().values()),
                'CPU preflight unexpectedly created a non-CPU model tensor')
        model.model.eval()
        restored.append({'client_id': client, 'shared_exact_match': True,
                         'local_factor_role': role, 'local_exact_match': True if role else None,
                         'frozen_base_exact_match': True})
    return {'inventory': inventory, 'clients': restored, 'model_count': 3,
            'all_restored_tensors_exactly_match_checkpoint': True}


def import_isolated_core(record, project_copy):
    project = Path(project_copy).resolve()
    require(project.is_dir() and project != Path(record['source_project']).resolve(),
            'Model imports must use a separate copied code project')
    science = record['scientific_contract']['science']
    source_key = 'source_sha256' if record['study'] == 'fair' else 'core_sha256'
    for name, digest in science[source_key].items():
        path = project / name
        require(path.is_file() and not path.is_symlink() and sha(path) == digest,
                'Copied scientific source differs: ' + name)
    for name, module in list(sys.modules.items()):
        if name.split('.')[0] in ('models', 'trainers', 'data', 'utils'):
            file = getattr(module, '__file__', None)
            require(file is not None and project in Path(file).resolve().parents,
                    'A prior process/module namespace would contaminate isolated restoration')
    sys.path.insert(0, str(project))
    importlib.invalidate_caches()
    core = importlib.import_module('trainers.fl_server')
    require(Path(core.__file__).resolve() == project / 'trainers/fl_server.py', 'Unexpected FL core import')
    wrapper = importlib.import_module('models.rtdetr_lora')
    require(Path(wrapper.__file__).resolve() == project / 'models/rtdetr_lora.py', 'Unexpected detector wrapper import')
    return core


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', required=True)
    parser.add_argument('--reference-sha256', default=REFERENCE_SHA)
    parser.add_argument('--run-index', type=int, required=True, help='ZERO-BASED index in reference.runs')
    parser.add_argument('--project-copy', required=True)
    parser.add_argument('--data-info', required=True)
    parser.add_argument('--output', required=True)
    options = parser.parse_args(argv)
    started = time.monotonic()
    report = {'status': 'fail', 'run_index': options.run_index,
              'run_index_zero_based': options.run_index, 'cpu_only': True,
              'gpu_used': False, 'training_performed': False, 'test_inference_performed': False,
              'test_metrics_computed': False, 'existing_results_written': False,
              'test_evaluation_performed': False, 'tensor_restore_verified': False,
              'checkpoint_load_weights_only': True, 'checkpoint_choice_fallback': False}
    try:
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU preflight requires CUDA_VISIBLE_DEVICES empty')
        reference = Path(options.reference)
        require(reference.is_file() and not reference.is_symlink() and sha(reference) == options.reference_sha256,
                'Frozen84 reference SHA differs')
        data = read_json(reference)
        require(data.get('run_count') == 84 and len(data.get('runs', [])) == 84,
                'Expected the entire frozen84 reference')
        require(0 <= options.run_index < 84, 'Run index out of range')
        record = data['runs'][options.run_index]
        check_reference_record(record)
        report.update(study=record['study'], exp_name=record['row']['exp_name'],
                      selected_round=record['selected_round'], selected_checkpoint_sha256=record['selected_checkpoint_sha256'],
                      reference_sha256=options.reference_sha256)
        model_weights = Path(record['arguments']['model_weights'])
        expected_weight = record['scientific_contract']['science']['pretrained_weight_sha256']
        require(model_weights.is_file() and not model_weights.is_symlink() and sha(model_weights) == expected_weight,
                'Pinned original pretrained source differs')
        data_info = read_json(options.data_info)
        require(data_info.get('split_manifest_sha256') == record['evaluation_manifest_sha256'],
                'CPU restoration data_info is not bound to the original accepted manifest')
        import torch
        require(str(torch.__version__) == EXPECTED_TORCH and torch.version.cuda == EXPECTED_CUDA,
                'Imported Torch runtime or compiled CUDA differs from the accepted server build')
        require(not torch.cuda.is_initialized(), 'CPU preflight must not initialize a CUDA context')
        torch.set_num_threads(1)
        import ultralytics
        require(ultralytics.__version__ == EXPECTED_ULTRALYTICS, 'Ultralytics version differs')
        core = import_isolated_core(record, options.project_copy)
        payload = load_selected_payload(record, torch)
        report.update(restore_payload(payload, record, data_info, core, torch))
        require(not torch.cuda.is_initialized(), 'CPU restoration initialized a CUDA context')
        require(sha(record['selected_checkpoint']) == record['selected_checkpoint_sha256'],
                'Selected checkpoint changed after CPU restoration')
        report.update(status='pass', imported_torch_version=str(torch.__version__),
                      compiled_cuda_version=torch.version.cuda, ultralytics_version=ultralytics.__version__,
                      tensor_restoration_compatibility_verified=True, tensor_restore_verified=True)
        code = 0
    except Exception as error:
        import traceback
        traceback.print_exc()
        report.update(error_type=type(error).__name__, error=str(error))
        code = 2
    report['wall_seconds'] = time.monotonic() - started
    save_new(options.output, report)
    print(json.dumps({key: value for key, value in report.items() if key != 'inventory'},
                     ensure_ascii=False, indent=2), flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
