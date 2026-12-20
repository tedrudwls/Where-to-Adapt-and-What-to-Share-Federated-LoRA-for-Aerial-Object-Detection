# VisDrone2019-DET

The 24 training cells cross IID and Dirichlet α=0.1 with seeds 42–44 and four methods. In each cell the partition seed also seeds training. `full_ft`, `lora`, `fedsa_lora` and `fixed_share_b_lora` denote FedAvg-FT, FedLoRA-AB, FedLoRA-A and FedLoRA-B. The three clients participate in 20 rounds of five local epochs. The shared and client-local factors come from the same earliest round maximizing equal-client validation AP. Local B belongs to FedLoRA-A, local A to FedLoRA-B.

Use the Python dependencies in `../../representative/core/requirements.txt`, Linux Bash and util-linux flock. Set `V` to this directory. Use the base RT-DETR-L weight identified by `pretrained_sha256` in `plan`. Running `train` uses a private copy of the source and selected YOLO views so transient caches stay in scratch. The output retains the run result, checkpoint and training logs. The result checker compares the base weight location and digest; use the same base weight path when checking a new run.

```bash
python "$V/run.py" list
python "$V/run.py" plan s42_iid_lora
python "$V/run.py" prepare --raw-root "$RAW" --protocol-root "$PROTOCOL"
python "$V/run.py" check --raw-root "$RAW" --protocol-root "$PROTOCOL"
python "$V/run.py" train s42_iid_lora --raw-root "$RAW" --protocol-root "$PROTOCOL" \
  --model-weights "$BASE" --work "$WORK" --device cuda:0
python "$V/run.py" check-trained s42_iid_lora --raw-root "$RAW" --protocol-root "$PROTOCOL" \
  --model-weights "$BASE" --work "$WORK"
```

**Input layout.** Obtain the three VisDrone2019-DET archives for train, val and test-dev. The archived preparation tool checks their full byte counts and SHA-256. Place the ZIPs at `$RAW/../archives/VisDrone2019-DET-{train,val,test-dev}.zip` using these three separate names. Extract the training and validation directories under `$RAW/VisDrone2019-DET-{train,val}/`. Extract test-dev's `images/` and `annotations/` directly under `$RAW`, matching the frozen relative paths. The original split shapes are 6,471, 548 and 1,610. `prepare` builds a fresh source-clean protocol root with six manifests, client assignments and YOLO views. It verifies the generated JSON byte identities against the release. If you already have these views and their checksum sidecars, start with `check`. The original loader revalidates memberships, links, labels and assignment identities for each of the six manifests. Preparing from archives also verifies raw file contents. Each run can be invoked separately with `CUDA_VISIBLE_DEVICES` set by the caller.

**Official scoring.** The training result records the original ten-class validation and derived test metrics. The separate replay uses the native ignored-region scoring protocol on all 1,610 original test-dev frames. Acquire [the VisDrone DET toolkit](https://github.com/VisDrone/VisDrone2018-DET-toolkit/tree/005445782213e20cb91bc50a597db3dd949e749a) at the pinned revision and provide its directory to the oracle. The upstream README specifies research use. The MATLAB source files are obtained upstream; `OFFICIAL_EVALUATOR_PROVENANCE.json` identifies the revision and each expected file. The historical Python port retains its research-use notice. Cite the dataset and the original toolkit. The oracle checks the port against MATLAB or Octave on 11 synthetic/adversarial cases, with tolerance of 1e−10 percentage points. If using a relocatable Octave environment, activate it so its supporting binaries are on PATH.

```bash
python "$V/run.py" oracle --toolkit "$VISDRONE_TOOLKIT" --runtime "$OCTAVE_BIN" --output "$ORACLE"
python "$V/run.py" evaluate s42_iid_lora --raw-root "$RAW" --protocol-root "$PROTOCOL" \
  --model-weights "$BASE" --checkpoint "$SELECTED_PT" --oracle-report "$ORACLE" \
  --output "$NEW_EVAL_DIR" --device cuda:0
```

Use the checkpoint member specified in `../../artifacts/checkpoints.csv` for the selected run. It must match the original, candidate or published digest for that exact row. Candidate filenames in the catalog describe the release staging layout; availability follows the catalog's publication status. For a fresh training run substitute `--trained-work "$WORK"` for `--checkpoint "$SELECTED_PT"`. The runner verifies the fresh result, recalculates the selected round from validation history and restores the associated client factors. Supply a new evaluation output directory for each invocation. `official_results.json` contains common-test and client-local equal-client means, worst-client AP, metric scale, per-client metrics and checkpoint digest. AP, AP50 and AP75 are fractions; multiply by 100 for percentage points. Every independent endpoint exports its prediction files. Shared global endpoints reuse one inference stream; the two personalized methods infer for all three clients. Frozen settings use confidence 0.001, IoU 0.7, 640-pixel images, batch 8, float inference and a requested detection cap of 500 with the detector's native 300 queries.

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s "$V" -p 'test*.py'
```
