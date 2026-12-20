# Study runners

Run the examples from the directory containing `runners/`, `splits/` and `artifacts/`. The [legacy guide](legacy/README.md), [grouped guide](grouped/README.md) and [VisDrone guide](visdrone/README.md) specify input layouts, environments and commands. Start with a new work directory outside the repository. Obtain the datasets and the RT-DETR-L initialization described in each guide.

| Study | Number | Entry point | Protocol |
|---|---:|---|---|
| Original AOD-4 | 96 | `legacy/run.py` | Solo, centralized and federated settings using the nine historical manifests |
| AOD-4 source-filtered | 12 | `legacy/run.py` | Reuse selected historical checkpoints on the original and retained views |
| FedProx | 12 pilots, 12 selected evaluations | `legacy/run.py` and `legacy/core/scripts/select_fedprox_mu.py` | Validation-only μ sweep, selected seed-42 pilot replay and seeds 43–44 |
| VisDrone2019-DET | 24 | `visdrone/run.py` | Train using six manifests, then score the selected shared or personalized models with ignored regions |
| Video-grouped AOD-4 Primary | 48 | `grouped/run.py` and `evaluate_grouped.py` | Four methods × two conditions × three partition seeds × two training seeds |
| Resource-matched Decoder and Backbone | 12 each | Same grouped runners | Decoder AB rank 35 and Backbone AB rank 10 |
| LoRA-FAIR adaptation | 12 | Same grouped runners | Joint rank 8 with server correction at each round |
| Independent representative retraining | 1 | [Original RC1 instructions](../representative/representative/TRAINING.md) | Separate training attempt with its own checkpoint |

The indexed study reports contain 229 evaluations and 217 distinct selected checkpoints. Source-filtered evaluations reuse 12 historical weights. The FedProx pilot grid is additional validation evidence. The three seed-42 stages for each method are the pilot sweep, validation selection, and evaluation of the selected pilot. Source digests identify the available implementation snapshots; per-run evidence and frozen settings are listed separately. The VisDrone official evaluation uses the pinned upstream toolkit and its documented research-use conditions.

## Test evaluation for the 84 grouped runs

Training finishes all 20 rounds using validation for checkpoint selection. To evaluate a new completed run, set the same training work and data-check paths described in the grouped guide.

```bash
CELL=backbone_ab_r10__group_random_reference__p42__t1042__lora
export CUDA_VISIBLE_DEVICES=0
python3 runners/evaluate_grouped.py test --run "$CELL" --work "$WORK" \
  --data-check "$DATA_CHECK" --output "$EVAL_PARENT/new-backbone-test"
```

To evaluate a cataloged weight obtained separately, rebuild the grouped views using `prepare_aod4.py build`, extract the member named for the cell in `artifacts/checkpoints.csv`, and run:

```bash
python3 runners/evaluate_grouped.py test --run "$CELL" --checkpoint "$SELECTED_PT" \
  --weights "$BASE" --data-check "$DATA_CHECK" --output "$EVAL_PARENT/distributed-backbone-test"
```

The runner checks the per-cell weight digest, validation-selected round, normalized split identity, frozen base, architecture and the role and values of the client-local factors. For weight-only replay, it maps the recorded training split digest to the rebuilt manifest and resolves the current base weight path using its pinned digest. A fresh-run evaluation also binds the local 20-round communication ledger. Both report equal-client local AP, worst-client AP and pooled common-test AP, AP50 and AP75 in fractions. The pooled metrics average the three client endpoints. `smoke` executes one held validation image per restored client. The original accepted training directory can also be checked in place with `--published-run-dir`.

## Verification

```bash
PYTHONDONTWRITEBYTECODE=1 python3 runners/verify_integration.py check --output /tmp/new-study-runner-check
```

The offline check joins the recipes to the result/checkpoint indices, checks file hashes, validates argument and split bindings, and regenerates the released tables. `verify_integration.py server --help` lists the input paths for the real-data checks. Server mode verifies historical labeled forward/backward execution, the original FedProx validation selection, all 24 VisDrone result gates and six training views, the FAIR correction tests and selected AOD-4 models on a held validation image. An asset directory enables the additional distribution replay. These checks report their own coverage in `runner_verification.json`.
