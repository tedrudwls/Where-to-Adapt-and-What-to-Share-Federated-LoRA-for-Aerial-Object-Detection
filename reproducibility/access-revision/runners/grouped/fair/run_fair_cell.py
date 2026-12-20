"""Train one isolated RT-DETR FAIR cell through the unchanged federated loop.

The detector CLI remains fl_method=lora. The explicit, reversible process-local
hook below is what makes aggregation FAIR; result/checkpoint metadata records it.
"""
import argparse
import copy
from datetime import datetime, timezone
import functools
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import resource
import sys
import threading
import time
import traceback


SETTINGS = {"iterations": 1000, "learning_rate": 0.01, "lambda_reg": 1.0, "epsilon": 1e-8}
ALGORITHM = "lora_fair_rtdetr_v1"
AGGREGATION_METHOD = "lora_fair_rtdetr_sample_weighted"
METHOD_LABEL = "LoRA-FAIR adapted to RT-DETR"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            value.update(block)
    return value.hexdigest()


def save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def state_hash(state):
    import torch
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(key.encode() + b"\0" + str(tensor.dtype).encode() + b"\0")
        digest.update(str(tuple(tensor.shape)).encode() + b"\0")
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _rng_snapshot():
    import numpy as np
    import torch
    return {"python": random.getstate(), "numpy": copy.deepcopy(np.random.get_state()),
            "torch": torch.get_rng_state().clone(),
            "cuda": [x.clone() for x in torch.cuda.get_rng_state_all()] if torch.cuda.is_initialized() else None}


def _rng_equal(before, after):
    import numpy as np
    import torch
    return (before["python"] == after["python"]
            and before["numpy"][0] == after["numpy"][0]
            and np.array_equal(before["numpy"][1], after["numpy"][1])
            and before["numpy"][2:] == after["numpy"][2:]
            and torch.equal(before["torch"], after["torch"])
            and ((before["cuda"] is None and after["cuda"] is None)
                 or (before["cuda"] is not None and after["cuda"] is not None
                     and len(before["cuda"]) == len(after["cuda"])
                     and all(torch.equal(a, b) for a, b in zip(before["cuda"], after["cuda"])))))


def _rss_bytes():
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(raw if sys.platform == "darwin" else raw * 1024)


def _check_imports(project):
    for name, module in list(sys.modules.items()):
        if name.split(".")[0] in {"models", "trainers", "data", "configs", "utils"} and getattr(module, "__file__", None):
            require(project in Path(module.__file__).resolve().parents,
                    "Imported active-project code instead of isolated copy: " + name)


class FairTrainingHooks:
    """Install accepted CPU FAIR aggregation without editing any source file."""
    def __init__(self, server_module, main_module, project, output, metadata, seed):
        self.server = server_module
        self.main = main_module
        self.project = Path(project).resolve()
        self.output = Path(output)
        self.metadata = copy.deepcopy(metadata)
        self.seed = int(seed)
        self.records = []
        self.originals = {}
        self.restore_aggregate = None
        self.accepted_aggregate = None

    def _rounds(self, status):
        return {"schema_version": 1, "status": status, "aggregation_method": AGGREGATION_METHOD,
                "algorithm": ALGORITHM, "settings": copy.deepcopy(SETTINGS),
                "refinement_seed_base": self.seed, "seed_policy": "training_seed_plus_round_number",
                "round_records": copy.deepcopy(self.records),
                "test_evaluation_performed": False}

    def _install_after_models(self, models):
        from fair_runtime import factor_specs_from_wrapper, install_fair_aggregation
        require(self.restore_aggregate is None, "Client-model factory was unexpectedly called twice")
        require(len(models) == 3, "FAIR requires all three client models")
        specs = factor_specs_from_wrapper(models[0])
        kinds = {kind: sum(row["kind"] == kind for row in specs) for kind in ("linear", "conv2d", "mha_qkv")}
        require(kinds == {"linear": 6, "conv2d": 42, "mha_qkv": 6}, "FAIR target coverage differs from accepted detector")
        require(models[0].count_params()["trainable_params"] == 443292
                and models[0].count_params()["communication_bytes"] == 1773168,
                "FAIR detector parameter/payload counts differ")
        self.restore_aggregate = install_fair_aggregation(self.server.FLServer, specs, SETTINGS, seed=self.seed)
        self.accepted_aggregate = self.server.FLServer.aggregate
        accepted = self.accepted_aggregate
        hooks = self

        def aggregate(instance, client_states, sample_counts):
            input_hashes = [state_hash(state) for state in client_states]
            previous_hash = state_hash(instance.global_state)
            rng = _rng_snapshot()
            process_started, wall_started = time.process_time(), time.perf_counter()
            stopped = threading.Event()
            def heartbeat():
                while not stopped.wait(30):
                    print("[FAIR CPU] fixed1000step refinement running %.0fs; no fallback" %
                          (time.perf_counter() - wall_started), flush=True)
            thread = threading.Thread(target=heartbeat, daemon=True)
            thread.start()
            try:
                result = accepted(instance, client_states, sample_counts)
            finally:
                stopped.set()
                thread.join(timeout=2)
            require(input_hashes == [state_hash(state) for state in client_states], "FAIR changed a client upload")
            require(_rng_equal(rng, _rng_snapshot()), "FAIR changed a global training RNG")
            record = copy.deepcopy(instance.last_fair_diagnostics)
            require(record["round"] == len(hooks.records) + 1, "FAIR aggregation rounds are not sequential")
            record.update(status="pass", algorithm=ALGORITHM, settings=copy.deepcopy(SETTINGS),
                seed=hooks.seed + record["round"], client_uploads_unchanged=True,
                CPU_Python_NumPy_RNG_preserved=True, CUDA_RNG_preserved=True,
                process_CPU_seconds=time.process_time() - process_started,
                total_aggregation_wall_seconds=time.perf_counter() - wall_started,
                process_peak_RSS_bytes=_rss_bytes(),
                input_state_sha256=hashlib.sha256(json.dumps(input_hashes).encode()).hexdigest(),
                individual_client_upload_sha256=input_hashes,
                previous_shared_state_sha256=previous_hash, corrected_state_sha256=state_hash(result),
                cost_scope="shared_host_process_CPU_and_wall;peak_RSS_is_whole_process_high_water")
            hooks.records.append(record)
            save(hooks.output / "fair_rounds.json", hooks._rounds("running"))
            print("[FAIR] round=%d blocks=%d steps=1000 CPUwall=%.3fs payload=%d bytes" %
                  (record["round"], len(record["diagnostics"]["factor_diagnostics"]),
                   record["refinement_elapsed_seconds"], record["one_client_one_way_bytes"]), flush=True)
            return result
        self.server.FLServer.aggregate = aggregate

    def __enter__(self):
        server, main = self.server, self.main
        self.originals = {"new_models": server._new_client_models, "checkpoint": server._make_checkpoint,
                          "result": server._build_validation_only_results,
                          "final": server._build_final_results, "manifest": main._runtime_manifest}
        hooks = self
        def new_models(*args, **kwargs):
            result = hooks.originals["new_models"](*args, **kwargs)
            hooks._install_after_models(result)
            return result
        def checkpoint(*args, **kwargs):
            result = hooks.originals["checkpoint"](*args, **kwargs)
            result["aggregation_algorithm"] = ALGORITHM
            result["fair_runtime"] = copy.deepcopy(hooks.metadata)
            return result
        def result(*args, **kwargs):
            value = hooks.originals["result"](*args, **kwargs)
            value.update(method=METHOD_LABEL, aggregation_algorithm=ALGORITHM,
                         fair_runtime=copy.deepcopy(hooks.metadata))
            return value
        def manifest(*args, **kwargs):
            value = hooks.originals["manifest"](*args, **kwargs)
            value.update(aggregation_algorithm=ALGORITHM, fair_runtime=copy.deepcopy(hooks.metadata))
            return value
        def forbidden_test(*args, **kwargs):
            raise RuntimeError("FAIR training is validation-only; final test evaluation is forbidden")
        server._new_client_models = new_models
        server._make_checkpoint = checkpoint
        server._build_validation_only_results = result
        server._build_final_results = forbidden_test
        main._runtime_manifest = manifest
        return self

    def __exit__(self, kind, error, tb):
        if self.restore_aggregate is not None:
            self.server.FLServer.aggregate = self.accepted_aggregate
            self.restore_aggregate()
        server = self.server
        server._new_client_models = self.originals["new_models"]
        server._make_checkpoint = self.originals["checkpoint"]
        server._build_validation_only_results = self.originals["result"]
        server._build_final_results = self.originals["final"]
        self.main._runtime_manifest = self.originals["manifest"]
        return False
