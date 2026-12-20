"""Evaluate one exact selected checkpoint using isolated views and GPU0 logical.

The accepted CPU restore helpers are reused without editing the original model
or FL core. Smoke mode evaluates only a fixed held validation view. Test mode
uses the original client folds and common pooled test, preserving personalized
model averaging rather than ensembling detections. No training, MIA, checkpoint
fallback, reselection, or original fl_results.json write is performed.
"""
import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace
import uuid

import restore_one as cpu
import finite_warmup

REFERENCE_SHA = cpu.REFERENCE_SHA
REPORT_METRICS = ('AP', 'AP50', 'AP75')
SCOPES = {'smoke': 'isolated_validation_smoke', 'test': 'isolated_test_copy'}


def require(value, message):
    if not value:
        raise ValueError(message)


def within(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    return path == root or root in path.parents


def normalize_cuda_uuid(value):
    if isinstance(value, (bytes, bytearray)):
        if len(value) == 16:
            return str(uuid.UUID(bytes=bytes(value)))
        try:
            value = bytes(value).decode('ascii')
        except UnicodeDecodeError:
            return None
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, str):
        normalized = value.strip().lower().removeprefix('gpu-')
        if re.fullmatch(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}', normalized):
            return normalized
    return None


def validate_private_info(record, info, mode):
    require(mode in SCOPES and info.get('evaluation_mode') == mode
            and info.get('evaluation_scope') == SCOPES[mode], 'Private evaluation view mode/scope differs')
    root = Path(info['private_dataset_root'])
    require(root.is_absolute() and root.is_dir() and not root.is_symlink(), 'Unsafe private dataset root')
    require(str(root) == info['private_view_root'], 'Private view root aliases differ')
    original_roots = [Path(record['evaluation_manifest']).parent.parent.parent]
    if record['arguments'].get('data_root'):
        original_roots.append(Path(record['arguments']['data_root']))
    require(not any(within(root, original) for original in original_roots),
            'Private views must not reuse an original dataset directory or cache namespace')
    require(info.get('split_manifest_sha256') == record['evaluation_manifest_sha256'],
            'Private views are not bound to the selected original split')
    require(info.get('class_names') and len(info['class_names']) == record['arguments']['num_classes']
            and len(info.get('client_sizes', [])) == 3 and len(info.get('client_yamls', [])) == 3
            and len(info.get('client_eval_sizes', [])) == 3, 'Private data_info class/client structure differs')
    for yaml_path in info['client_yamls'] + [info['full_yaml']]:
        path = Path(yaml_path)
        require(path.is_file() and not path.is_symlink() and within(path, root),
                'Dataset YAML escapes the private dataset root')
    if mode == 'smoke':
        require(info.get('private_pool_image_count') == 8 and
                all(row.get('val') == 8 for row in info['client_eval_sizes']),
                'Smoke must use exactly eight held validation images for each model')
    else:
        counts = [row.get('test') for row in info['client_eval_sizes']]
        require(counts == [679, 669, 675] and sum(counts) == 2023
                and info.get('private_pool_image_count') == 2023,
                'Frozen client test folds or pooled2023 test count differs')
    return root


def assert_private_output(output, reference, project_copy):
    output = Path(output).resolve()
    for record in reference['runs']:
        args = record['arguments']
        roots = [Path(args['exp_dir']).parent]
        if args.get('log_file'):
            roots.append(Path(args['log_file']).parent)
        if args.get('data_root'):
            roots.append(Path(args['data_root']))
        require(not any(within(output, root) for root in roots),
                'Evaluation output must not belong to original results, logs or dataset roots')
    require(not within(output, project_copy), 'Evaluation output must not modify the copied source project')
    require(not output.exists() and not output.is_symlink(), 'A previous evaluation receipt must remain unchanged')
    return output


def validation_communication(record):
    path = Path(record['arguments']['exp_dir']) / 'fl_validation_results.json'
    require(path.is_file() and not path.is_symlink() and cpu.sha(path) == record['completion_gate']['result_sha256'],
            'Frozen validation result/communication ledger changed')
    result = cpu.read_json(path)
    require(result.get('test_evaluation_performed') is False and result.get('rounds_executed') == 20
            and len(result.get('round_metrics', [])) == 20, 'Original validation-only budget differs')
    selection = result['selection']
    require(selection['round'] == record['selected_round']
            and selection['checkpoint_sha256'] == record['selected_checkpoint_sha256'],
            'Original validation selection differs')
    communication = result['round_metrics'][-1]['communication']
    one_way = communication['one_client_one_way']
    require(communication.get('num_clients') == 3 and communication.get('rounds_executed') == 20
            and communication['cumulative_total']['bytes'] == one_way['bytes'] * 6 * 20,
            'Full-budget analytical communication ledger differs')
    return {'accounting': 'analytical_tensor_model_state_exchange_not_measured_network_traffic',
            'source_validation_result_sha256': record['completion_gate']['result_sha256'],
            'parameter_counts': copy.deepcopy(result['parameter_counts']),
            'full_twenty_round_communication': copy.deepcopy(communication),
            'cumulative_model_state_bytes': communication['cumulative_total']['bytes'],
            'one_client_one_way_bytes': one_way['bytes'],
            'training_rounds': 20, 'selected_round_used_to_charge_communication': False}


def capture_cpu_restoration(payload, record, data_info, core, torch):
    """Use the accepted CPU restorer, capturing its models without core mutation."""
    captured = {}
    def factory(args, info):
        models = core._new_client_models(args, info)
        captured.update(models=models, args=args)
        return models
    adapter = SimpleNamespace(_new_client_models=factory,
                              _checkpoint_compatibility_manifest=core._checkpoint_compatibility_manifest,
                              _apply_checkpoint=core._apply_checkpoint,
                              _frozen_base_sha256=core._frozen_base_sha256)
    report = cpu.restore_payload(payload, record, data_info, adapter, torch)
    require(len(captured.get('models', [])) == 3, 'CPU restoration did not provide three models')
    summary = {key: value for key, value in report.items() if key != 'inventory'}
    inventory = report['inventory']
    summary['shared_tensor_count'] = inventory['shared_state']['tensor_count']
    summary['shared_tensor_bytes'] = inventory['shared_state']['bytes']
    summary['local_factor_role'] = inventory['local_factor_role']
    return captured['models'], captured['args'], summary


def model_snapshot(models, torch):
    snapshots = []
    for client, wrapper in enumerate(models):
        digest = hashlib.sha256()
        states = wrapper.model.state_dict()
        for key, value in sorted(states.items()):
            tensor = value.detach().cpu().contiguous()
            if tensor.is_floating_point() or tensor.is_complex():
                require(bool(torch.isfinite(tensor).all().item()), 'Non-finite restored/evaluated model tensor: ' + key)
            digest.update(key.encode('utf-8') + b'\0')
            digest.update(str(tensor.dtype).encode('ascii') + b'\0')
            digest.update(str(tuple(tensor.shape)).encode('ascii') + b'\0')
            if tensor.numel():
                digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
            digest.update(b'\0')
        snapshots.append({'client_id': client, 'tensor_count': len(states), 'state_sha256': digest.hexdigest(),
                          'requires_grad': {key: bool(value.requires_grad)
                                            for key, value in wrapper.model.named_parameters()},
                          'training': bool(wrapper.model.training)})
    return snapshots


@contextlib.contextmanager
def finite_prediction_hooks(models, torch, num_classes, expected_device='cuda:0', warmup_registry=None):
    """Check the pinned8.4.126 RT-DETR postprocessed BxQx6 prediction tensor.

    The final six fields are cx,cy,w,h,confidence,class_index. The RT-DETR
    head already applies its own postprocess before returning this tensor;
    it is not the older dense per-class BxQx(4+nc) representation. Observing
    this output never transforms predictions or changes evaluator behavior.
    """
    expected = torch.device(expected_device)
    reports = [{'client_id': client, 'predictive_forwards': 0, 'decoded_image_count': 0,
                'warmup_predictive_forwards': 0, 'warmup_decoded_image_count': 0,
                'image_predictive_forwards': 0, 'actual_image_count': 0,
                'decoded_predictions_finite': None, 'prediction_contract_validated': False,
                'expected_device': str(expected), 'expected_decoded_channels': 6,
                'expected_class_count': int(num_classes),
                'decoded_format': 'cx_cy_w_h_confidence_class_index',
                'contract_source': 'ultralytics8.4.126_RTDETRDecoder.postprocess'} for client in range(len(models))]

    def describe(value, depth=0):
        if isinstance(value, torch.Tensor):
            return {'type': 'Tensor', 'shape': list(value.shape), 'dtype': str(value.dtype),
                    'device': str(value.device)}
        if isinstance(value, (tuple, list)):
            return {'type': type(value).__name__, 'length': len(value),
                    'items': [describe(item, depth + 1) for item in value[:3]] if depth < 2 else []}
        if isinstance(value, dict):
            return {'type': 'dict', 'keys': [str(key) for key in list(value)[:3]]}
        return {'type': type(value).__name__}

    handles = []
    try:
        for client, wrapper in enumerate(models):
            def pre_hook(module, inputs, client=client):
                warmup = warmup_registry is not None and warmup_registry.is_warmup(module)
                phase = 'warmup' if warmup else 'actual_images'
                require(inputs and isinstance(inputs[0], torch.Tensor),
                        'Client%d predictive input is not an image tensor' % client)
                image = inputs[0]
                stats = finite_warmup.tensor_input_stats(image, torch)
                reports[client]['last_observed_input'] = {'phase': phase, **stats}
                reports[client].setdefault('first_observed_input', {'phase': phase, **stats})
                detail = '; observed_input=' + json.dumps(stats, sort_keys=True)
                require(image.ndim == 4 and image.shape[0] > 0 and image.shape[1] == 3
                        and image.device == expected and image.dtype == torch.float32,
                        'Client%d %s input shape/dtype/device differs' % (client, phase) + detail)
                require(stats['finite'] and stats['minimum'] is not None
                        and stats['minimum'] >= 0 and stats['maximum'] <= 1,
                        'Client%d %s input is not finite normalized image data' % (client, phase) + detail)
            def hook(_module, _inputs, output, client=client):
                warmup = warmup_registry is not None and warmup_registry.is_warmup(_module)
                observation = describe(output)
                reports[client]['last_observed_output'] = observation
                reports[client].setdefault('first_observed_output', observation)
                reports[client]['prediction_contract_validated'] = False
                detail = '; observed=' + json.dumps(observation, sort_keys=True)
                decoded = output[0] if isinstance(output, (tuple, list)) and output else output
                require(isinstance(decoded, torch.Tensor) and decoded.ndim == 3
                        and decoded.shape[0] > 0 and decoded.shape[1] > 0
                        and decoded.shape[2] == 6,
                        'Client%d predictive forward did not return pinned8.4.126 decodedBxQx6' % client + detail)
                if _inputs and isinstance(_inputs[0], torch.Tensor) and _inputs[0].ndim == 4:
                    require(decoded.shape[0] == _inputs[0].shape[0],
                            'Client%d decoded/input batch sizes differ' % client + detail)
                require(decoded.device == expected and decoded.dtype == torch.float32,
                        'Client%d decoded predictions are not FP32 on %s' % (client, expected) + detail)
                finite = bool(torch.isfinite(decoded).all().item())
                reports[client]['decoded_predictions_finite'] = finite
                require(finite, 'Client%d decoded prediction tensor contains non-finite values' % client + detail)
                confidence, class_index = decoded[..., 4], decoded[..., 5]
                require(bool(((confidence >= 0) & (confidence <= 1)).all().item()),
                        'Client%d decoded confidence is outside0..1' % client + detail)
                require(bool(((class_index >= 0) & (class_index < int(num_classes))
                              & (class_index == class_index.floor())).all().item()),
                        'Client%d decoded class_index is not an integer in0..nc-1' % client + detail)
                reports[client]['prediction_contract_validated'] = True
                reports[client]['predictive_forwards'] += 1
                reports[client]['decoded_image_count'] += int(decoded.shape[0])
                if warmup:
                    reports[client]['warmup_predictive_forwards'] += 1
                    reports[client]['warmup_decoded_image_count'] += int(decoded.shape[0])
                else:
                    reports[client]['image_predictive_forwards'] += 1
                    reports[client]['actual_image_count'] += int(decoded.shape[0])
            handles.append(wrapper.model.register_forward_pre_hook(pre_hook))
            handles.append(wrapper.model.register_forward_hook(hook))
        yield reports
        require(all(row['image_predictive_forwards'] >= 1 for row in reports),
                'Every selected client model must execute a decoded actual-image predictive forward')
    finally:
        for handle in handles:
            handle.remove()


def prepare_runtime(models, args, root):
    root = Path(root).resolve()
    for name in ('experiment', 'logs', 'ultralytics'):
        (root / name).mkdir(parents=True, exist_ok=True)
    args.device = 'cuda:0'
    args.exp_dir = str(root / 'experiment')
    args.log_dir = str(root / 'logs')
    args.output_dir = str(root / 'experiment')
    args.run_mia = False
    for client, model in enumerate(models):
        model.args = args
        model.ultralytics_model.overrides.update({
            'project': str(root / 'ultralytics'), 'name': 'client_%d' % client,
            'exist_ok': True, 'save': False, 'save_txt': False, 'save_conf': False,
            'save_crop': False, 'save_json': False, 'plots': False})
    return {'device': args.device, 'exp_dir': args.exp_dir, 'log_dir': args.log_dir,
            'output_dir': args.output_dir, 'run_mia': False,
            'ultralytics_project': str(root / 'ultralytics'), 'scientific_checkpoint_compatibility_unchanged': True}


def validate_metric(metric, class_names):
    require(isinstance(metric, dict), 'Expected an evaluator metric dictionary')
    for key in REPORT_METRICS:
        value = metric.get(key)
        require(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1,
                'Invalid raw0–1 evaluator metric: ' + key)
    require(set(metric.get('class_support', {})) == set(class_names), 'Class-support dictionary differs')
    for key, count in metric['class_support'].items():
        require(type(count) is int and count >= 0, 'Invalid ground-truth support: ' + key)
    require(isinstance(metric.get('per_class'), dict) and set(metric['per_class']) <= set(class_names),
            'Per-class metric names differ')
    for name, values in metric['per_class'].items():
        for key in REPORT_METRICS:
            value = values.get(key)
            require(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1,
                    'Invalid per-class raw0–1 metric: ' + name + '/' + key)
        require(values.get('support') == metric['class_support'][name], 'Per-class support disagrees')
    return metric


def common_per_class(entries, class_names):
    metrics = [entry['metrics'] for entry in entries]
    require(len(metrics) == 3, 'Common evaluation needs three selected models')
    require(all(metric['class_support'] == metrics[0]['class_support'] for metric in metrics),
            'Common-test target support differs between personalized models')
    result = {}
    for name in class_names:
        support = metrics[0]['class_support'][name]
        if support == 0:
            result[name] = {'support': 0, 'AP': None, 'AP50': None, 'AP75': None,
                            'status': 'absent_in_common_ground_truth'}
            continue
        require(all(name in metric['per_class'] for metric in metrics), 'Supported common class metrics missing: ' + name)
        result[name] = {'support': support, **{
            key: sum(metric['per_class'][name][key] for metric in metrics) / 3 for key in REPORT_METRICS}}
    return result


def perform_evaluation(models, args, data_info, core, mode):
    """Call only declared scoring functions; smoke never calls a test helper."""
    require(mode in SCOPES, 'Unknown evaluation mode')
    split = 'val' if mode == 'smoke' else 'test'
    local, summary = core._evaluate_client_local(models, data_info, args, split=split)
    require(len(local) == 3 and [row.get('client_id') for row in local] == [0, 1, 2],
            'Expected three ordered local evaluator records')
    for row in local:
        require(row.get('num_images') == data_info['client_eval_sizes'][row['client_id']][split],
                'Local evaluator sample count differs from the frozen private view')
        validate_metric(row['metrics'], data_info['class_names'])
    for metric in REPORT_METRICS:
        values = [row['metrics'][metric] for row in local]
        require(math.isclose(summary[metric]['macro_mean'], sum(values) / 3, rel_tol=0, abs_tol=1e-12)
                and math.isclose(summary[metric]['worst_client'], min(values), rel_tol=0, abs_tol=1e-12),
                'Equal-client macro/worst summary differs from local metrics')
    if mode == 'smoke':
        common = []
        for client, model in enumerate(models):
            metric = core.evaluate_model(model, data_info['full_yaml'], args, split='val')
            validate_metric(metric, data_info['class_names'])
            common.append({'client_id': client, 'metrics': metric})
        return {'smoke_validation_local': {'per_client': local, 'summary': summary},
                'smoke_validation_common': {'per_client_model': common,
                                            'scope': 'same fixed8 held validation images for every model'},
                'smoke_metrics_used_for_checkpoint_selection': False,
                'test_metrics_computed': False}
    common = core._evaluate_common_test(models, data_info, args)
    require(len(common.get('per_client_model', [])) == 3 and
            [row.get('client_id') for row in common['per_client_model']] == [0, 1, 2],
            'Expected three ordered personalized-model common-test records')
    for row in common['per_client_model']:
        validate_metric(row['metrics'], data_info['class_names'])
    for metric in REPORT_METRICS:
        average = sum(row['metrics'][metric] for row in common['per_client_model']) / 3
        require(math.isclose(common[metric], average, rel_tol=0, abs_tol=1e-12),
                'Common AP must be the per-personalized-model metric mean, not an ensemble')
    matrix = None
    if bool(args.cross_client_eval):
        matrix = core._evaluate_cross_client_matrix(models, data_info, args, local)
        require(matrix.get('enabled') is True and len(matrix['metrics']) == 3
                and all(len(row) == 3 for row in matrix['metrics']), 'Cross-client matrix must be3x3')
        for row in matrix['metrics']:
            for metric in row:
                validate_metric(metric, data_info['class_names'])
        require(all(matrix['metrics'][i][i] == local[i]['metrics'] for i in range(3)),
                'Cross-client matrix diagonal differs from local test records')
    summary_fields = {'local_AP': summary['AP']['macro_mean'], 'local_AP50': summary['AP50']['macro_mean'],
                      'local_AP75': summary['AP75']['macro_mean'], 'worst_client_AP': summary['AP']['worst_client'],
                      'common_AP': common['AP'], 'common_AP50': common['AP50'], 'common_AP75': common['AP75']}
    return {'local_test': {'per_client': local, 'summary': summary}, 'common_test': common,
            'cross_client_test': matrix, 'common_per_class_macro': common_per_class(common['per_client_model'], data_info['class_names']),
            'summary_fields': summary_fields, 'metric_scale': 'raw_fraction_0_to_1',
            'test_metrics_computed': True,
            'common_metric_semantics': 'unweighted mean of three personalized-model AP values on the identical pooled2023 test; no prediction ensemble'}


def evaluate_with_state_guard(models, args, data_info, core, mode, torch, synchronize=None):
    before = model_snapshot(models, torch)
    result = perform_evaluation(models, args, data_info, core, mode)
    if synchronize is not None:
        synchronize()
    after = model_snapshot(models, torch)
    require(before == after, 'Evaluation changed a selected model tensor, grad flag, or train/eval mode')
    return result, before, after


def validate_forward_counts(checks, args, data_info, mode):
    batch = int(args.batch_size)
    require(batch > 0 and len(checks) == 3, 'Forward-count audit requires three models and a valid batch size')
    result = []
    for client, row in enumerate(checks):
        if mode == 'smoke':
            counts = [8, 8]
        else:
            local_counts = [int(entry['test']) for entry in data_info['client_eval_sizes']]
            counts = [local_counts[client], 2023]
            if bool(args.cross_client_eval):
                counts.extend(count for i, count in enumerate(local_counts) if i != client)
        actual_images = sum(counts)
        actual_forwards = sum(math.ceil(count / batch) for count in counts)
        warmup_forwards = len(counts)
        require(row['actual_image_count'] == actual_images and row['image_predictive_forwards'] == actual_forwards
                and row['warmup_predictive_forwards'] == warmup_forwards
                and row['warmup_decoded_image_count'] == warmup_forwards
                and row['predictive_forwards'] == actual_forwards + warmup_forwards
                and row['decoded_image_count'] == actual_images + warmup_forwards,
                'Client%d decoded actual-image/warmup counts differ from the fixed evaluation plan' % client)
        result.append({'client_id': client, 'actual_images_expected_and_seen': actual_images,
                       'actual_forwards_expected_and_seen': actual_forwards,
                       'warmup_forwards_expected_and_seen': warmup_forwards})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', required=True)
    parser.add_argument('--reference-sha256', default=REFERENCE_SHA)
    parser.add_argument('--run-index', type=int, required=True, help='ZERO-BASED frozen reference index')
    parser.add_argument('--project-copy', required=True)
    parser.add_argument('--data-info', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--mode', choices=('smoke', 'test'), required=True)
    parser.add_argument('--gpu-uuid', required=True)
    options = parser.parse_args(argv)
    started = time.monotonic()
    report = {'status': 'fail', 'mode': options.mode, 'scope': SCOPES[options.mode],
              'run_index': options.run_index, 'run_index_zero_based': options.run_index,
              'gpu_uuid': options.gpu_uuid, 'logical_device': 'cuda:0',
              'gpu_used': False,
              'training_performed': False, 'checkpoint_selection_changed': False,
              'checkpoint_reselection_performed': False,
              'checkpoint_choice_fallback': False, 'test_evaluation_performed': False,
              'test_evaluation_complete': False, 'test_metrics_computed': False,
              'mia_performed': False, 'existing_results_written': False, 'checkpoint_load_weights_only': True}
    output = None
    try:
        require(re.fullmatch(r'GPU-[0-9a-fA-F-]{36}', options.gpu_uuid) is not None
                and os.environ.get('CUDA_VISIBLE_DEVICES') == options.gpu_uuid,
                'Child CUDA visibility must equal the selected physical GPU UUID')
        reference_path = Path(options.reference)
        require(reference_path.is_file() and not reference_path.is_symlink()
                and cpu.sha(reference_path) == options.reference_sha256, 'Frozen84 reference changed')
        reference = cpu.read_json(reference_path)
        require(reference.get('run_count') == 84 and len(reference.get('runs', [])) == 84
                and 0 <= options.run_index < 84, 'Frozen84 reference/index differs')
        record = reference['runs'][options.run_index]
        cpu.check_reference_record(record)
        output = assert_private_output(options.output, reference, options.project_copy)
        output.parent.mkdir(parents=True, exist_ok=True)
        info = cpu.read_json(options.data_info)
        validate_private_info(record, info, options.mode)
        report.update(study=record['study'], exp_name=record['row']['exp_name'],
                      row=copy.deepcopy(record['row']),
                      selected_checkpoint_sha256=record['selected_checkpoint_sha256'],
                      selected_round=record['selected_round'], reference_sha256=options.reference_sha256)
        communication = validation_communication(record)
        weights = Path(record['arguments']['model_weights'])
        expected_weight = record['scientific_contract']['science']['pretrained_weight_sha256']
        require(weights.is_file() and not weights.is_symlink() and cpu.sha(weights) == expected_weight,
                'Original pretrained source changed')
        import torch
        import ultralytics
        require(str(torch.__version__) == cpu.EXPECTED_TORCH and torch.version.cuda == cpu.EXPECTED_CUDA
                and ultralytics.__version__ == cpu.EXPECTED_ULTRALYTICS, 'Accepted runtime versions differ')
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Expected exactly one visible CUDA device')
        torch.set_num_threads(1)
        torch.cuda.set_device(0)
        report['gpu_used'] = True
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.cuda.manual_seed_all(int(record['arguments']['seed']))
        report['numeric_runtime'] = {
            'cudnn_deterministic': bool(torch.backends.cudnn.deterministic),
            'cudnn_benchmark': bool(torch.backends.cudnn.benchmark),
            'cuda_matmul_allow_tf32': bool(torch.backends.cuda.matmul.allow_tf32),
            'cudnn_allow_tf32': bool(torch.backends.cudnn.allow_tf32),
            'CUBLAS_WORKSPACE_CONFIG': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
            'evaluation_half': False, 'quantize': None}
        properties = torch.cuda.get_device_properties(0)
        observed_uuid = getattr(properties, 'uuid', None)
        normalized = normalize_cuda_uuid(observed_uuid)
        if normalized is not None:
            require(normalized == options.gpu_uuid.lower().removeprefix('gpu-'), 'Actual logical CUDA device UUID differs')
        core = cpu.import_isolated_core(record, options.project_copy)
        payload = cpu.load_selected_payload(record, torch)
        cpu_started = time.monotonic()
        models, args, restoration = capture_cpu_restoration(payload, record, info, core, torch)
        report['cpu_restore_wall_seconds'] = time.monotonic() - cpu_started
        report['post_restoration_deterministic_diagnostic'] = finite_warmup.deterministic_empty_diagnostic(torch)
        report['runtime_output_overrides'] = prepare_runtime(models, args, output.parent / 'runtime')
        report['test_evaluation_performed'] = options.mode == 'test'
        evaluation_started = time.monotonic()
        with finite_warmup.finite_warmup_inputs(models, torch, expected_device='cuda:0') as warmup_registry:
            report['warmup_input_policy'] = warmup_registry.report
            with finite_prediction_hooks(models, torch, args.num_classes, expected_device='cuda:0',
                                         warmup_registry=warmup_registry) as decoded_checks:
                report['decoded_prediction_checks'] = decoded_checks
                evaluation, before, after = evaluate_with_state_guard(
                    models, args, info, core, options.mode, torch, synchronize=torch.cuda.synchronize)
        report['forward_image_count_audit'] = validate_forward_counts(decoded_checks, args, info, options.mode)
        report['evaluation_wall_seconds_shared_gpu_not_a_dedicated_latency_benchmark'] = time.monotonic() - evaluation_started
        require(cpu.sha(record['selected_checkpoint']) == record['selected_checkpoint_sha256']
                and cpu.sha(weights) == expected_weight, 'Read-only checkpoint/pretrained source changed')
        report.update(evaluation)
        report.update(status='pass', gpu_used=True, model_state_unchanged=True,
                      decoded_predictions_finite=True,
                      cpu_restore_verified_before_scoring=True, restoration=restoration,
                      model_states_before=before, model_states_after=after,
                      communication=communication, checkpoint_source_unchanged=True,
                      imported_torch_version=str(torch.__version__), compiled_cuda_version=torch.version.cuda,
                      ultralytics_version=ultralytics.__version__, gpu_name=properties.name,
                      observed_cuda_uuid=str(observed_uuid) if observed_uuid is not None else None,
                      cuda_uuid_verification=('cuda_property_and_exact_visibility' if normalized is not None else
                                              'exact_visibility_and_parent_physical_binding_property_not_available'),
                      test_evaluation_complete=options.mode == 'test')
        code = 0
    except Exception as error:
        import traceback
        traceback.print_exc()
        report.update(error_type=type(error).__name__, error=str(error))
        code = 2
    report['wall_seconds'] = time.monotonic() - started
    # Refuse an output guard failure rather than writing even a failure marker
    # into a forbidden original namespace.
    if output is not None:
        cpu.save_new(output, report)
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ('restoration', 'model_states_before', 'model_states_after',
                                     'local_test', 'common_test', 'cross_client_test', 'communication',
                                     'smoke_validation_local', 'smoke_validation_common')},
                     ensure_ascii=False, indent=2), flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
