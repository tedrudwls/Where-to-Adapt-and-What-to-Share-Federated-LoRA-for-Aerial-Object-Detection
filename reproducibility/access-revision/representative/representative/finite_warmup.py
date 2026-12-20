"""Supply finite owned-model warmup inputs through the existing pinned API.

Only AutoBackend.warmup's absent dummy input is initialized. The original method
still performs its native forward and random-box NMS warmup. Neither the real
image path, model outputs, random generators, nor deterministic policies are
changed. The class binding is restored even when evaluation raises.
"""
import contextlib
import hashlib
import importlib
import inspect
from pathlib import Path


UPSTREAM_SOURCE_SHA256 = {
    'ultralytics.nn.autobackend': '08b52c6d3f851c81583ab01298b2be71511eea446cda57262eb7f8aa2850e1ec',
    'ultralytics.engine.validator': 'b0d3c7496b38df086ecb0e829fe7946a3f9b82079045914808abf71a824bce6f',
    'ultralytics.nn.backends.pytorch': '11beb7860b159fcbfa309621184846f494e4e2baed5b3b1ff4670b49f724abe6',
    'ultralytics.nn.modules.head': '3804bd60246e78c61f34e7e8372c24e013f730b845647c94373c91932c2190b3',
}


def require(value, message):
    if not value:
        raise ValueError(message)


def tensor_input_stats(tensor, torch):
    require(isinstance(tensor, torch.Tensor), 'Predictive input must be a tensor')
    finite = bool(torch.isfinite(tensor).all().item())
    result = {'shape': list(tensor.shape), 'dtype': str(tensor.dtype), 'device': str(tensor.device),
              'elements': int(tensor.numel()), 'finite': finite,
              'nan_count': 0, 'positive_inf_count': 0, 'negative_inf_count': 0,
              'minimum': None, 'maximum': None}
    if finite and tensor.numel():
        result['minimum'] = float(tensor.min().item())
        result['maximum'] = float(tensor.max().item())
    elif not finite:
        result.update(nan_count=int(torch.isnan(tensor).sum().item()),
                      positive_inf_count=int(torch.isposinf(tensor).sum().item()),
                      negative_inf_count=int(torch.isneginf(tensor).sum().item()))
    return result


def deterministic_empty_diagnostic(torch):
    """Observe current flags and four CPU elements without changing RNG/flags."""
    before = torch.random.get_rng_state()
    empty = torch.empty(4, dtype=torch.float32, device='cpu')
    zeros = torch.zeros(4, dtype=torch.float32, device='cpu')
    after = torch.random.get_rng_state()
    require(torch.equal(before, after), 'An empty/zeros diagnostic unexpectedly changed the CPU RNG')
    return {'deterministic_algorithms_enabled': bool(torch.are_deterministic_algorithms_enabled()),
            'deterministic_warn_only': bool(torch.is_deterministic_algorithms_warn_only_enabled()),
            'fill_uninitialized_memory': bool(torch.utils.deterministic.fill_uninitialized_memory),
            'cpu_empty_four': tensor_input_stats(empty, torch),
            'cpu_zeros_four': tensor_input_stats(zeros, torch), 'cpu_rng_unchanged': True,
            'scope': 'current-process mechanism diagnostic; the v2 server dummy input was not directly captured'}


def verified_backend_class():
    sources = {}
    modules = {}
    for name, expected in UPSTREAM_SOURCE_SHA256.items():
        module = importlib.import_module(name)
        path = Path(module.__file__)
        require(path.is_file() and not path.is_symlink(), 'Unsafe installed upstream source: ' + name)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        require(digest == expected, 'Installed pinned upstream source differs: ' + name + ' sha256=' + digest)
        sources[name] = {'path': str(path), 'sha256': digest}
        modules[name] = module
    backend = modules['ultralytics.nn.autobackend'].AutoBackend
    original = backend.warmup
    require(original.__module__ == 'ultralytics.nn.autobackend' and original.__name__ == 'warmup'
            and list(inspect.signature(original).parameters) == ['self', 'imgsz', 'im'],
            'AutoBackend.warmup was replaced or its pinned API changed')
    return backend, sources


class WarmupRegistry:
    def __init__(self, models, sources):
        self.owned = {id(wrapper.model): client for client, wrapper in enumerate(models)}
        require(len(self.owned) == len(models), 'Selected client models unexpectedly alias one another')
        self.depth = {}
        self.report = {'policy': 'zeros only when native owned-model warmup im is absent',
                       'native_warmup_forward_and_random_NMS_preserved': True,
                       'real_image_inputs_changed': False, 'deterministic_settings_changed': False,
                       'rng_state_reset_or_restored': False, 'upstream_sources': sources, 'calls': []}

    def is_warmup(self, module):
        return self.depth.get(id(module), 0) > 0


@contextlib.contextmanager
def finite_warmup_inputs(models, torch, expected_device='cuda:0', backend_class=None):
    if backend_class is None:
        backend_class, sources = verified_backend_class()
    else:
        # Dependency injection is used only by local CPU tests. The production
        # CLI never supplies this argument and always verifies installed bytes.
        sources = {'scope': 'injected test backend; no installed-source attestation'}
    original = backend_class.warmup
    registry = WarmupRegistry(models, sources)
    device = torch.device(expected_device)

    def wrapped(backend, imgsz=(1, 3, 640, 640), im=None):
        inner = getattr(backend, 'backend', None)
        candidates = (getattr(inner, 'model', None), getattr(backend, 'model', None))
        matches = {id(model): model for model in candidates if id(model) in registry.owned}
        if not matches:
            # Other processes are unaffected; even foreign models in this one
            # process retain their original method and input object unchanged.
            return original(backend, imgsz=imgsz, im=im)
        require(len(matches) == 1, 'Ambiguous owned model identity in AutoBackend')
        model_id, model = next(iter(matches.items()))
        client = registry.owned[model_id]
        require(getattr(backend, 'format', None) == 'pt' and getattr(backend, 'fp16', None) is False,
                'Owned-model warmup must use the pinned FP32 PyTorch backend')
        require(torch.device(backend.device) == device and not model.training,
                'Owned-model warmup device/mode differs')
        shape = tuple(imgsz)
        require(len(shape) == 4 and all(type(size) is int and size > 0 for size in shape) and shape[1] == 3,
                'Owned-model warmup image shape differs')
        supplied = im is not None
        image = im if supplied else torch.zeros(shape, dtype=torch.float32, device=backend.device)
        stats = tensor_input_stats(image, torch)
        require(tuple(image.shape) == shape and image.dtype == torch.float32 and image.device == device,
                'Owned-model warmup input shape/dtype/device differs')
        require(stats['finite'] and stats['minimum'] is not None
                and stats['minimum'] >= 0 and stats['maximum'] <= 1,
                'Owned-model warmup input is not finite normalized image data')
        row = {'client_id': client, 'input_origin': 'caller_im_unmodified' if supplied else 'new_zeros_dummy',
               'input_stats': stats, 'native_warmup_delegated': True, 'native_warmup_completed': False}
        registry.report['calls'].append(row)
        registry.depth[model_id] = registry.depth.get(model_id, 0) + 1
        try:
            result = original(backend, imgsz=imgsz, im=image)
            row['native_warmup_completed'] = True
            return result
        finally:
            registry.depth[model_id] -= 1
            if registry.depth[model_id] == 0:
                del registry.depth[model_id]
    backend_class.warmup = wrapped
    try:
        yield registry
    finally:
        # Remove only this adapter. Unexpected competing replacement is a
        # compatibility error rather than permission to overwrite foreign code.
        require(backend_class.warmup is wrapped, 'Own scoped warmup adapter was replaced')
        backend_class.warmup = original
