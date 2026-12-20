"""Replay both common-test views of one historical, validation-selected model."""
from pathlib import Path
import tempfile


def evaluate(opts, row, catalog, public_split):
    import torch
    from run import HERE, digest, dump, load, lock, require
    from scripts import evaluate_aod4_source_filtered as original

    pin = row["checkpoint"]
    require(
        opts.checkpoint is not None,
        f"Pass --checkpoint pointing to {pin['public_file_name']} or the historical serialization",
    )
    actual = digest(opts.checkpoint)
    require(
        actual in (pin["public_sha256"], pin["historical_sha256"]),
        "Unknown checkpoint identity",
    )
    manifest = load(public_split)
    split_sha = catalog["splits"][row["split"]]["historical_sha256"]
    key = row["id"].split("/", 1)[1]
    refs = load(HERE / "filtered_reference.json")[key]
    output = opts.work / "results" / "source-filtered" / key / "replay.json"
    with lock(
        opts.work / "locks" / ("source-filtered--" + key.replace("/", "--") + ".lock")
    ):
        require(not output.exists(), f"Output already exists: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
            tmp = Path(scratch)
            with original._isolated_runtime(tmp / "runtime"):
                from trainers.fl_server import (
                    _apply_checkpoint,
                    _evaluate_common_test,
                    _new_client_models,
                )

                selected, selection, _ = original._load_source_catalog(
                    manifest, opts.data_root
                )
                require(
                    selection["selection_sha256"] == catalog["filter_selection_sha256"],
                    "Filtered test identity changed",
                )
                spec = next(m for m in original.METHODS if m.key == row["method"])
                payload = torch.load(
                    str(opts.checkpoint), map_location="cpu", weights_only=True
                )
                require(
                    payload.get("round") == pin["selected_round"]
                    and payload.get("selection") == "best_macro_client_local_val_AP",
                    "Selected checkpoint identity changed",
                )
                require(
                    payload.get("split_manifest_sha256") == split_sha,
                    "Checkpoint names another split",
                )
                compatibility = payload["compatibility"]
                for name, val in original._expected_compatibility(
                    row["seed"], spec
                ).items():
                    require(
                        compatibility.get(name) == val,
                        f"Checkpoint config differs for {name}",
                    )
                args = original._args_from_checkpoint(
                    compatibility,
                    data_root=opts.data_root,
                    split_file=public_split,
                    model_weights=opts.weights,
                    device=opts.device,
                )
                data_info = {
                    "class_names": list(original.CLASS_NAMES),
                    "client_sizes": [
                        int(c["splits"]["train"]["num_images"])
                        for c in sorted(
                            manifest["clients"], key=lambda c: int(c["client_id"])
                        )
                    ],
                    "split_manifest_sha256": split_sha,
                    "split_metadata": manifest["metadata"],
                }
                original._set_seed(row["seed"])
                models = _new_client_models(args, data_info)
                _apply_checkpoint(payload, models, args, data_info)
                require(
                    all(
                        m.local_personalized_factor_role() == spec.local_factor_role
                        for m in models
                    ),
                    "Wrong endpoint role",
                )
                retained = {int(r["image_id"]) for r in selection["retained"]}
                views = {
                    "raw": selected["test"],
                    "filtered": original._filtered_coco(selected["test"], retained),
                }
                metrics, errors = {}, {}
                for label, view in views.items():
                    yaml = original._write_test_view(
                        view, opts.data_root / "test", tmp / label
                    )
                    data_info["full_yaml"] = str(yaml)
                    current = original._normalize_common(
                        _evaluate_common_test(models, data_info, args), label
                    )
                    original._require_class_support(
                        current, refs[label]["class_support"], label
                    )
                    errors[label] = original._max_common_difference(
                        current, refs[label]
                    )
                    metrics[label] = current
            record = {
                "id": row["id"],
                "checkpoint_sha256": actual,
                "filter_selection_sha256": selection["selection_sha256"],
                "historical_split_sha256": split_sha,
                "public_split_sha256": digest(public_split),
                "metrics": metrics,
                "maximum_absolute_error": errors,
                "metric_scale": "0_to_1",
                "tolerance": 1e-6,
                "status": "pass" if max(errors.values()) <= 1e-6 else "mismatch",
            }
            staged = tmp / "replay.json"
            dump(staged, record)
            staged.replace(output)
        require(
            record["status"] == "pass",
            f"Replay disagrees with archived raw or filtered metrics: {output}",
        )
        print(output)
