"""Selected-checkpoint restoration and export rules used in the 24-run replay."""
import math
from types import SimpleNamespace


def require(condition, message):
    if not condition:
        raise ValueError(message)


def selected_round(result):
    records = result["round_metrics"]
    require([r["round"] for r in records] == list(range(1,21)), "Historical round history incomplete")
    require(all(math.isfinite(float(r["avg_AP"])) for r in records), "Nonfinite validation history")
    # Python max returns the first maximum in this already chronological list.
    return max(records, key=lambda r: r["avg_AP"])["round"]


def checkpoint_metadata(payload, run, ref):
    require(isinstance(payload, dict), "Checkpoint is not a mapping")
    expected = {
        "schema_version": run["checkpoint_schema_version"],
        "checkpoint_kind": "federated_personalized",
        "dataset": "visdrone2019-det", "fl_method": run["method"], "num_clients": 3,
        "class_names": ref["class_names"], "split_manifest_sha256": run["split_sha256"],
        "client_sample_counts": run["train_image_counts"], "round": run["selected_round"],
        "training_rounds_executed": 20, "selection": "best_macro_client_local_val_AP",
    }
    for key, value in expected.items():
        require(payload.get(key) == value, f"Checkpoint {key} differs: {payload.get(key)!r} != {value!r}")
    role = {"full_ft":None, "lora":None, "fedsa_lora":"B", "fixed_share_b_lora":"A"}[run["method"]]
    require(payload.get("local_lora_factor_role") == role, "Personalized factor role differs")
    states = payload.get("local_personalized_states")
    require((states is None) if role is None else (isinstance(states,list) and len(states)==3),
            "Aligned client-local factor states missing/unexpected")
    require(isinstance(payload.get("shared_state"),dict) and payload["shared_state"], "Shared state missing")
    require(isinstance(payload.get("compatibility"),dict) and
            {"fl_method","model_name","num_classes","num_clients","seed","partition_seed"}
            <= set(payload["compatibility"]), "Strict compatibility metadata missing")
    expected_compatibility=dict(run["experiment"])
    expected_compatibility["num_classes"]=10
    if run["method"]=="full_ft":
        for key in ("lora_rank","lora_alpha","lora_dropout","apply_lora_backbone",
                    "apply_lora_decoder","backbone_min_channels"):
            expected_compatibility[key]=None
    for key,value in payload["compatibility"].items():
        require(key in expected_compatibility and expected_compatibility[key]==value,
                "Checkpoint compatibility differs from historical result: "+key)
    require(payload.get("architecture",{}).get("model_weight_sha256") == run["pretrained_sha256"],
            "Checkpoint pretrained fingerprint differs")
    return {**expected, "local_lora_factor_role":role,
            "resume_capability":payload.get("resume_capability"),
            "shared_tensor_count":len(payload["shared_state"]),
            "local_tensor_counts":None if states is None else [len(s) for s in states],
            "compatibility":payload["compatibility"]}


def make_model_args(payload,run,args):
    value=dict(run["experiment"])
    value.update(payload["compatibility"])
    # Non-LoRA compatibility fields are null; constructor still expects numeric defaults.
    for key,default in (("lora_rank",8),("lora_alpha",16.0),("lora_dropout",0.0),
                        ("apply_lora_backbone",True),("apply_lora_decoder",True),
                        ("backbone_min_channels",64),("dirichlet_alpha",0.1)):
        if value.get(key) is None:
            value[key]=default
    value.update(dataset="visdrone2019-det",mode="fl",num_classes=10,device="cpu",
                 model_weights=str(args.model_weights),model_name="rtdetr-l")
    return SimpleNamespace(**value)


def official_lines(boxes):
    """Convert [[x1,y1,x2,y2,score,zero_based_class],...] to official Nx8 text."""
    indexed=[]
    for index,row in enumerate(boxes):
        require(len(row)==6 and all(math.isfinite(float(v)) for v in row),"Invalid detector row")
        x1,y1,x2,y2,score,category=map(float,row)
        require(0<=score<=1 and category.is_integer() and 0<=category<10,"Invalid score/category")
        require(x2>=x1 and y2>=y1,"Negative prediction width/height")
        indexed.append((index,[x1,y1,x2-x1,y2-y1,score,int(category)+1]))
    indexed.sort(key=lambda pair:(-pair[1][4],pair[0]))
    return "".join(",".join(format(v,".17g") for v in values[:5])+","+str(values[5])+",-1,-1\n"
                   for _,values in indexed)
