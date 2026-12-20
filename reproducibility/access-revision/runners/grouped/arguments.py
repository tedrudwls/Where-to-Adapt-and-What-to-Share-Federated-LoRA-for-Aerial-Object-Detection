"""Encode the frozen AOD-4 training options for the original argparse interface."""
import math


OPTIONAL_BOOLEANS = {"apply_lora_backbone", "apply_lora_decoder", "reset_optimizer_each_round", "amp", "cross_client_eval"}
STORE_TRUE = {"rehash_source_images", "run_mia", "fl_validation_only"}
DERIVED = {"exp_dir", "log_file_dir", "log_file"}
SCALARS = {
    "dataset", "data_root", "split_file", "output_dir", "log_dir", "exp_name",
    "num_classes", "min_bbox_area", "min_bbox_side", "img_size", "num_clients",
    "partition", "dirichlet_alpha", "model_name", "model_weights", "lora_rank",
    "lora_alpha", "lora_dropout", "backbone_min_channels", "mode", "fl_method",
    "client_id", "fl_rounds", "local_epochs", "centralized_epochs", "solo_epochs",
    "batch_size", "lr", "head_lr", "backbone_lr_ratio", "weight_decay",
    "warmup_epochs", "min_lr_ratio", "grad_clip_norm", "close_mosaic_epochs",
    "patience", "val_interval", "fedprox_mu", "mia_max_samples", "mia_calibration_fraction",
    "visualize_interval", "vis_samples", "seed", "partition_seed", "num_workers",
    "device", "resume",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def training_argv(args):
    """Convert existing get_args inputs with explicit paired boolean options."""
    argv = []
    for name in sorted(args):
        value = args[name]
        if name in DERIVED:
            continue
        if name in OPTIONAL_BOOLEANS:
            require(type(value) is bool, "Non-boolean paired CLI argument: " + name)
            argv.append(("--" if value else "--no-") + name)
        elif name in STORE_TRUE:
            require(type(value) is bool, "Non-boolean store-true CLI argument: " + name)
            if value:
                argv.append("--" + name)
        elif name not in SCALARS:
            raise ValueError("Unknown " + ("boolean " if type(value) is bool else "") + "CLI argument: " + name)
        elif value is not None:
            require(type(value) in (str, int, float), "Invalid scalar CLI type: " + name)
            if type(value) is float:
                require(math.isfinite(value), "Non-finite scalar CLI argument: " + name)
            argv.extend(("--" + name, str(value)))
    for name in ("seed", "partition_seed", "split_file", "output_dir", "log_dir", "exp_name"):
        require(argv.count("--" + name) == 1, "Exactly one CLI value required: " + name)
    return argv
