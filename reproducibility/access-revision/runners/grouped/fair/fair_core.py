"""CPU-only, sample-weighted RT-DETR adaptation of official LoRA-FAIR.

The official implementation uses mean column cosine *distance* plus squared
Frobenius regularization, although Eq.(8) prints an unsquared norm. We reproduce
the code objective explicitly. The original repository averages clients
uniformly; this adaptation uses the fixed RT-DETR image-count weights.

Reference: jmbian/LoRA-FAIR, commit
6afb36c4d8ff9f7b5dce5fd4be7728d4f9467d5a, server.py.
No dense/SVD replacement, best-iterate selection, retries, or CUDA are used.
"""
from __future__ import annotations

import math

import numpy as np


DEFAULT_SETTINGS = {
    "iterations": 1000,
    "learning_rate": 0.01,
    "lambda_reg": 1.0,
    "epsilon": 1e-8,
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate_settings(settings=None):
    supplied = {} if settings is None else dict(settings)
    require(not (set(supplied) - set(DEFAULT_SETTINGS)), "Unknown FAIR setting")
    result = dict(DEFAULT_SETTINGS, **supplied)
    require(isinstance(result["iterations"], int) and not isinstance(result["iterations"], bool)
            and result["iterations"] > 0, "FAIR iterations must be a positive integer")
    for key in ("learning_rate", "lambda_reg", "epsilon"):
        value = result[key]
        require(not isinstance(value, bool) and isinstance(value, (int, float))
                and math.isfinite(value), "Non-finite/invalid FAIR setting: " + key)
    require(result["learning_rate"] > 0 and result["epsilon"] > 0
            and result["lambda_reg"] >= 0, "Invalid FAIR optimization settings")
    return result


def normalized_weights(weights, expected_clients=None):
    values = np.asarray(weights, dtype=np.float64)
    require(values.ndim == 1 and values.size > 0, "Client weights must be nonempty and one-dimensional")
    if expected_clients is not None:
        require(values.size == expected_clients, "Client/weight count mismatch")
    require(np.all(np.isfinite(values)) and np.all(values > 0), "Client weights must be finite and positive")
    total = values.sum()
    require(np.isfinite(total) and total > 0, "Invalid total client weight")
    return values / total


def numpy_objective_gradient(target, a, b, delta, lambda_reg=1.0, epsilon=1e-8):
    """Independent float64 oracle for official 2-D column-cosine objective.

    Returns (objective, d_objective/d_delta). The derivative of a clamped norm
    is zero below epsilon; exact clamp boundaries are not used for finite-
    difference assertions. Zero target columns have finite zero cosine gradient.
    """
    target, a, b, delta = [np.asarray(x, dtype=np.float64) for x in (target, a, b, delta)]
    require(all(x.ndim == 2 and np.all(np.isfinite(x)) for x in (target, a, b, delta)), "Oracle expects finite matrices")
    require(b.shape == delta.shape and b.shape[1] == a.shape[0]
            and target.shape == (b.shape[0], a.shape[1]), "Oracle factor shape mismatch")
    require(math.isfinite(float(lambda_reg)) and lambda_reg >= 0
            and math.isfinite(float(epsilon)) and epsilon > 0, "Invalid oracle regularization/epsilon")
    predicted = (b + delta) @ a
    norm_target = np.linalg.norm(target, axis=0)
    norm_predicted = np.linalg.norm(predicted, axis=0)
    safe_target, safe_predicted = np.maximum(norm_target, epsilon), np.maximum(norm_predicted, epsilon)
    dot = np.sum(target * predicted, axis=0)
    cosine = dot / (safe_target * safe_predicted)
    objective = 1.0 - float(np.mean(cosine)) + float(lambda_reg) * float(np.sum(delta * delta))
    gradient_predicted = -target / (safe_target * safe_predicted)
    normalizing = dot / (safe_target * safe_predicted ** 3)
    gradient_predicted += predicted * normalizing * (norm_predicted > epsilon)
    gradient_predicted /= a.shape[1]
    gradient = gradient_predicted @ a.T + 2 * lambda_reg * delta
    require(np.isfinite(objective) and np.all(np.isfinite(gradient)), "Oracle objective/gradient became non-finite")
    return objective, gradient


def refine_numpy(target, a, b, settings=None, seed=0, initial_delta=None):
    """Small-matrix independent SGD oracle, never used by detector training."""
    config = validate_settings(settings)
    target, a, b = [np.array(x, dtype=np.float64, copy=True) for x in (target, a, b)]
    if initial_delta is None:
        bound = math.sqrt(6.0 / (b.shape[0] + b.shape[1]))
        delta = np.random.default_rng(seed).uniform(-bound, bound, size=b.shape)
    else:
        delta = np.array(initial_delta, dtype=np.float64, copy=True)
        require(delta.shape == b.shape, "Initial correction shape differs")
    initial, _ = numpy_objective_gradient(target, a, b, delta, config["lambda_reg"], config["epsilon"])
    for _ in range(config["iterations"]):
        _, gradient = numpy_objective_gradient(target, a, b, delta, config["lambda_reg"], config["epsilon"])
        delta -= config["learning_rate"] * gradient
    final, _ = numpy_objective_gradient(target, a, b, delta, config["lambda_reg"], config["epsilon"])
    return b + delta, {"initial_objective": initial, "final_objective": final,
                       "iterations": config["iterations"], "delta_norm": float(np.linalg.norm(delta))}


def _torch():
    import torch
    return torch


def _check_tensor(value, label):
    torch = _torch()
    require(isinstance(value, torch.Tensor), "Not a tensor: " + label)
    require(value.device.type == "cpu", "FAIR CPU preparation refuses non-CPU tensors: " + label)
    require(value.layout == torch.strided, "Sparse/non-strided tensors are unsupported")
    if value.is_floating_point() or value.is_complex():
        require(bool(torch.isfinite(value).all()), "Non-finite tensor: " + label)


def _averaged_state(client_states, weights, previous_state):
    """Same ordered dtype-aware accumulation as the immutable original server."""
    torch = _torch()
    require(isinstance(previous_state, dict) and previous_state, "Previous shared state is empty")
    require(isinstance(client_states, (tuple, list)) and len(client_states) > 0, "Client states are empty")
    normalized = normalized_weights(weights, len(client_states))
    keys = set(previous_state)
    for key in sorted(keys):
        require(isinstance(key, str), "Shared state keys must be strings")
        _check_tensor(previous_state[key], "previous/" + key)
    for index, state in enumerate(client_states):
        require(isinstance(state, dict) and set(state) == keys, "Client state keys differ")
        for key in sorted(keys):
            _check_tensor(state[key], str(index) + "/" + key)
            require(state[key].shape == previous_state[key].shape and state[key].dtype == previous_state[key].dtype,
                    "Client tensor shape/dtype differs: " + key)
    result = {}
    for key in sorted(keys):
        reference = previous_state[key]
        if not (reference.is_floating_point() or reference.is_complex()):
            result[key] = reference.detach().clone()
            continue
        if reference.is_complex():
            dtype = torch.complex128 if reference.dtype == torch.complex128 else torch.complex64
        else:
            dtype = torch.float64 if reference.dtype == torch.float64 else torch.float32
        accumulated = torch.zeros(reference.shape, dtype=dtype, device="cpu")
        for weight, state in zip(normalized, client_states):
            accumulated.add_(state[key].detach().to(dtype=dtype), alpha=float(weight))
        require(bool(torch.isfinite(accumulated).all()), "Weighted mean is non-finite: " + key)
        result[key] = accumulated.to(dtype=reference.dtype)
    return result, normalized


def _factor_blocks(a, b, kind):
    """Return 2-D views and block identities; MHA's Q/K/V never mix."""
    if kind == "linear":
        require(a.ndim == b.ndim == 2, "Linear factors must be matrices")
        return [("linear", a, b)]
    if kind == "conv2d":
        require(a.ndim == b.ndim == 4 and tuple(b.shape[2:]) == (1, 1), "Conv factors must use kernel A and 1x1 B")
        return [("conv2d_flattened_kernel", a.reshape(a.shape[0], -1), b.reshape(b.shape[0], b.shape[1]))]
    if kind in ("mha_qkv", "mha"):
        require(a.ndim == b.ndim == 3 and a.shape[0] == b.shape[0] == 3, "MHA requires three independent Q/K/V blocks")
        return [(label, a[index], b[index]) for index, label in enumerate(("q", "k", "v"))]
    raise ValueError("Unknown adapter kind: " + str(kind))


def _refine_torch(target, a, b, settings, generator):
    torch = _torch()
    with torch.enable_grad():
        return _refine_torch_enabled(target, a, b, settings, generator)


def _refine_torch_enabled(target, a, b, settings, generator):
    torch = _torch()
    require(a.ndim == b.ndim == target.ndim == 2 and b.shape[1] == a.shape[0]
            and target.shape == (b.shape[0], a.shape[1]), "Refinement factor shape mismatch")
    require(a.dtype in (torch.float32, torch.float64) and b.dtype == a.dtype == target.dtype,
            "Refinement requires homogeneous float32/float64 factors")
    a, b, target = [value.detach() for value in (a, b, target)]
    delta = torch.empty_like(b)
    torch.nn.init.xavier_uniform_(delta, generator=generator)
    delta.requires_grad_(True)
    optimizer = torch.optim.SGD([delta], lr=float(settings["learning_rate"]))

    def objective():
        predicted = (b + delta) @ a
        correction = 1 - torch.nn.functional.cosine_similarity(
            target, predicted, dim=0, eps=float(settings["epsilon"])).mean()
        return correction + float(settings["lambda_reg"]) * delta.square().sum()

    initial = float(objective().detach())
    for _ in range(settings["iterations"]):
        optimizer.zero_grad(set_to_none=True)
        value = objective()
        require(bool(torch.isfinite(value)), "FAIR objective became non-finite")
        value.backward()
        require(delta.grad is not None and bool(torch.isfinite(delta.grad).all()), "FAIR correction gradient became non-finite")
        optimizer.step()
        require(bool(torch.isfinite(delta).all()), "FAIR correction became non-finite")
    corrected = (b + delta.detach()).contiguous()
    final = float(objective().detach())
    baseline_objective = 1 - torch.nn.functional.cosine_similarity(
        target, b @ a, dim=0, eps=float(settings["epsilon"])).mean()
    require(math.isfinite(initial) and math.isfinite(final), "Non-finite FAIR diagnostics")
    diagnostics = {
        "initial_objective": initial, "final_objective": final,
        "unrefined_objective": float(baseline_objective),
        "frobenius_error_before": float(torch.linalg.vector_norm(target - b @ a)),
        "frobenius_error_after": float(torch.linalg.vector_norm(target - corrected @ a)),
        "delta_norm": float(torch.linalg.vector_norm(delta.detach())),
        "iterations": settings["iterations"],
    }
    return corrected, diagnostics


def aggregate_fair(client_states, weights, previous_state, factor_specs, settings=None, seed=0):
    """Refine B only; sample-average A/head and retain previous integer buffers.

    factor_specs contains dicts with a_key, b_key, kind and scaling. All LoRA
    factors in the transmitted state must be covered exactly once. The seed
    controls a local CPU generator and never advances global training RNGs.
    """
    torch = _torch()
    config = validate_settings(settings)
    require(isinstance(seed, int) and not isinstance(seed, bool) and 0 <= seed < 2 ** 63,
            "FAIR seed must be a nonnegative signed63-bit integer")
    result, normalized = _averaged_state(client_states, weights, previous_state)
    require(isinstance(factor_specs, (list, tuple)) and len(factor_specs) > 0, "No FAIR factor specifications")
    specs = [dict(spec) for spec in factor_specs]
    covered = set()
    for spec in specs:
        require(all(key in spec for key in ("a_key", "b_key", "kind", "scaling")), "Incomplete factor specification")
        a_key, b_key = spec["a_key"], spec["b_key"]
        require(isinstance(a_key, str) and isinstance(b_key, str) and a_key.endswith("lora_A")
                and b_key == a_key[:-1] + "B", "Invalid factor pair identity")
        require(a_key in result and b_key in result and a_key not in covered and b_key not in covered, "Duplicate/missing factor specification")
        scale = spec["scaling"]
        require(isinstance(scale, (int, float)) and not isinstance(scale, bool) and math.isfinite(scale)
                and scale > 0, "Invalid LoRA scaling")
        require(result[a_key].is_floating_point() and result[b_key].is_floating_point(), "LoRA factors must be real floating tensors")
        covered.update((a_key, b_key))
    expected = {key for key in result if key.endswith("lora_A") or key.endswith("lora_B")}
    require(covered == expected, "Uncovered/misidentified transmitted LoRA factors")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    diagnostics = []
    for spec in sorted(specs, key=lambda item: item["a_key"]):
        a_key, b_key, kind = spec["a_key"], spec["b_key"], spec["kind"]
        a_blocks = _factor_blocks(result[a_key], result[b_key], kind)
        client_blocks = [_factor_blocks(state[a_key], state[b_key], kind) for state in client_states]
        corrected_blocks = []
        for index, (label, a, b) in enumerate(a_blocks):
            require(b.shape[1] == a.shape[0], "LoRA rank dimensions differ")
            target = torch.zeros((b.shape[0], a.shape[1]), dtype=a.dtype, device="cpu")
            for weight, blocks in zip(normalized, client_blocks):
                client_a, client_b = blocks[index][1:]
                target.add_(client_b.detach() @ client_a.detach(), alpha=float(weight))
            require(bool(torch.isfinite(target).all()), "Non-finite ideal factor product")
            corrected, detail = _refine_torch(target, a, b, config, generator)
            detail.update(a_key=a_key, b_key=b_key, block=label, kind=kind,
                          scaling=float(spec["scaling"]),
                          effective_frobenius_error_before=detail["frobenius_error_before"] * float(spec["scaling"]),
                          effective_frobenius_error_after=detail["frobenius_error_after"] * float(spec["scaling"]))
            diagnostics.append(detail)
            corrected_blocks.append(corrected)
        corrected_b = torch.stack(corrected_blocks, dim=0) if kind in ("mha", "mha_qkv") else corrected_blocks[0]
        result[b_key] = corrected_b.reshape(result[b_key].shape).to(dtype=result[b_key].dtype).contiguous()
    return result, {
        "method": "sample_weighted_lora_fair_rtdetr_adaptation_v1",
        "objective": "sum_of_mean_column_cosine_distance_plus_lambda_squared_frobenius_delta_B",
        "official_code_norm_convention": "squared_frobenius",
        "paper_eq8_norm_convention": "printed_unsquared_norm",
        "client_weighting_adaptation": "positive_sample_count_weights",
        "normalized_weights": [float(value) for value in normalized],
        "settings": config, "seed": seed, "adapter_count": len(specs),
        "factor_block_count": len(diagnostics), "factor_diagnostics": diagnostics,
        "global_rng_modified": False, "device": "cpu", "fallback_performed": False,
    }
