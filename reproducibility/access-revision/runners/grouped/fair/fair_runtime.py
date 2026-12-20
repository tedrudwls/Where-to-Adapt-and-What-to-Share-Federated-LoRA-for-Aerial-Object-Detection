"""Opt-in runtime adapters for isolated RT-DETR LoRA-FAIR validation.

Importing this module neither imports Torch nor changes the existing trainer.
The only monkeypatch is explicit, reversible and in the calling process.
"""
import copy
import importlib
import json
import os
from pathlib import Path
import sys
import time


MODULE_KINDS = {
    "LoRALinear": "linear", "LoRAConv2d": "conv2d",
    "LoRAMultiheadAttention": "mha_qkv",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def factor_specs_from_wrapper(wrapper):
    """Map the actual wrapper's state keys to its mathematical factor shapes."""
    require(wrapper.ft_mode == "lora", "LoRA-FAIR control requires Joint AB sharing")
    require(wrapper.shared_lora_factor_role() == "A+B"
            and wrapper.local_personalized_factor_role() is None,
            "LoRA-FAIR control cannot silently change a personalized sharing policy")
    state = wrapper.get_aggregation_state()
    specs = []
    for name, module in wrapper.model.named_modules():
        kind = MODULE_KINDS.get(type(module).__name__)
        if kind is None:
            continue
        prefix = name + "." if name else ""
        a_key, b_key = prefix + "lora_A", prefix + "lora_B"
        require(a_key in state and b_key in state, "Adapter factors are not both shared: " + name)
        ashape, bshape = tuple(state[a_key].shape), tuple(state[b_key].shape)
        rank = int(module.rank)
        scaling = float(module.scaling)
        require(rank > 0 and scaling == 2.0, "Expected alpha/rank=2 in matched Joint control")
        if kind == "linear":
            require(len(ashape) == len(bshape) == 2 and ashape[0] == bshape[1] == rank,
                    "Linear factor geometry differs: " + name)
        elif kind == "conv2d":
            require(len(ashape) == len(bshape) == 4 and ashape[0] == bshape[1] == rank
                    and bshape[2:] == (1, 1) and int(module.groups) == 1,
                    "Conv factor geometry differs: " + name)
        else:
            require(len(ashape) == len(bshape) == 3 and ashape[0] == bshape[0] == 3
                    and ashape[1] == bshape[2] == rank and ashape[2] == bshape[1],
                    "Independent fused Q/K/V factor geometry differs: " + name)
        specs.append({"a_key": a_key, "b_key": b_key, "kind": kind, "scaling": scaling})
    require(specs, "No supported LoRA factors discovered")
    discovered = [s[k] for s in specs for k in ("a_key", "b_key")]
    require(len(discovered) == len(set(discovered)), "Duplicate adapter factor keys")
    expected = {key for key in state if key.endswith("lora_A") or key.endswith("lora_B")}
    require(set(discovered) == expected, "Discovered adapter factors do not cover shared LoRA state")
    return specs


def install_fair_aggregation(server_class, factor_specs, settings=None, seed=0,
                             diagnostics_path=None):
    """Use the original strict FedAvg for validation, then replace only LoRA B.

    Refinement occurs on CPU from the collected CPU payload. Non-B tensors are
    required to match the exact original FedAvg result. No class/file outside
    the caller's process is modified. The returned function restores the class.
    """
    torch = importlib.import_module("torch")
    from fair_core import aggregate_fair
    require(not getattr(server_class, "_isolated_lora_fair_installed", False),
            "LoRA-FAIR aggregation is already installed")
    specs = copy.deepcopy(factor_specs)
    settings = copy.deepcopy(settings)
    original = server_class.aggregate
    b_keys = {s["b_key"] for s in specs}
    require(len(b_keys) == len(specs) and b_keys, "Invalid factor specs")

    def aggregate(self, client_states, client_sample_counts):
        require(self.fl_method == "lora", "LoRA-FAIR hook accepts Joint AB only")
        require(self.global_state is not None, "Server global state is not initialized")
        previous = {k: v.detach().cpu().clone() for k, v in self.global_state.items()}
        old_weights = copy.deepcopy(getattr(self, "last_normalized_weights", None))
        round_number = int(getattr(self, "_isolated_fair_round", 0)) + 1
        try:
            baseline = original(self, client_states, client_sample_counts)
            started = time.perf_counter()
            corrected, diagnostic = aggregate_fair(
                client_states, client_sample_counts, previous, specs,
                settings=settings, seed=int(seed) + round_number,
            )
            require(set(corrected) == set(baseline), "FAIR changed payload keys")
            for key in baseline:
                require(corrected[key].shape == baseline[key].shape
                        and corrected[key].dtype == baseline[key].dtype
                        and corrected[key].device.type == "cpu",
                        "FAIR changed payload geometry/dtype/device: " + key)
                if key not in b_keys:
                    require(torch.equal(corrected[key], baseline[key]),
                            "FAIR changed an A/head/buffer FedAvg value: " + key)
                require(not corrected[key].is_floating_point() or torch.isfinite(corrected[key]).all(),
                        "FAIR produced non-finite output: " + key)
            result_bytes = sum(t.numel() * t.element_size() for t in corrected.values())
            baseline_bytes = sum(t.numel() * t.element_size() for t in baseline.values())
            require(result_bytes == baseline_bytes, "FAIR changed communicated tensor bytes")
            record = {
                "aggregation_method": "lora_fair_rtdetr_sample_weighted",
                "round": round_number,
                "refinement_device": "cpu",
                "refinement_elapsed_seconds": time.perf_counter() - started,
                "normalized_client_weights": list(self.last_normalized_weights),
                "one_client_one_way_bytes": int(result_bytes),
                "original_non_B_FedAvg_exact": True,
                "diagnostics": diagnostic,
            }
            if diagnostics_path is not None:
                target = Path(diagnostics_path)
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, allow_nan=False) + "\n")
            self.global_state = {k: v.detach().cpu().clone() for k, v in corrected.items()}
            self._isolated_fair_round = round_number
            self.last_fair_diagnostics = record
            return self.get_global_state()
        except BaseException:
            self.global_state = previous
            self.last_normalized_weights = old_weights
            raise

    server_class.aggregate = aggregate
    server_class._isolated_lora_fair_installed = True

    def restore():
        require(server_class.aggregate is aggregate, "Another patch replaced this hook")
        server_class.aggregate = original
        delattr(server_class, "_isolated_lora_fair_installed")

    return restore
