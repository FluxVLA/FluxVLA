# PEAR training and evaluation

Use [MIT Han Lab PEAR at `ee0deca8`](https://github.com/mit-han-lab/pear/tree/ee0deca897028af5979226733fbb47ee6135cf7b)
and its patched verl for rollout, training and checkpoint export. The older
revision in the [attribution](../fluxvla/models/third_party_models/pear/ATTRIBUTION.txt)
identifies the original protocol and controller, not the runtime to install.
This integration builds on [FluxVLA PR #167](https://github.com/FluxVLA/FluxVLA/pull/167).

FluxVLA runs the policy and prepares training commands. PEAR performs rollout,
parameter updates, weight synchronization and checkpoint merging. Only RoboLab
evaluation needs the companion FluxThemis controller, not PEAR training.

## Environment

Run from the FluxVLA checkout using PEAR's installed verl interpreter with
MMEngine 0.10.7, pyzmq and msgpack. Set `PEAR_ROOT` to the pinned checkout,
`WORK_DIR` to its installation directory and `VERL_PYTHON` to
`$WORK_DIR/envs/verl/bin/python`. Keep this environment separate from the
standard FluxVLA installation. `scripts/pear_entry.py` registers only the
components required by `serve` or `rl`, without importing CUDA backbones.

## RoboLab evaluation

Use the [RoboLab preset](../configs/pear/qwen3_8_27b_pear_robolab_inference.py)
with an existing Ray cluster with the `rollout` resource. Use a fresh
namespace for each run. Set `PEAR_ROOT`, `WORK_DIR`, `LOCAL_DIR`, `PEAR_RAY_ADDRESS`,
`PEAR_RAY_NAMESPACE`, `MODEL` (a frozen HF directory), and `RUN` (a new
output directory). PEAR's `gpu_process_variables.sh` reads `LOCAL_DIR` for
node-local storage. Use absolute paths accessible to the relevant workers. In a shell
at the FluxVLA root, first check the resolved settings without starting Ray:

```bash
source "$PEAR_ROOT/scripts/gpu_process_variables.sh" "$WORK_DIR/envs/verl"
export PYTHONPATH="$PEAR_ROOT/pear/utils/sitecustomize:$PEAR_ROOT:$PEAR_ROOT/3rdparty/verl/src:${PYTHONPATH:-}"
bash "$PEAR_ROOT/3rdparty/verl/scripts/checkout_verl.sh" --check
"$VERL_PYTHON" tools/pear/serve_pear.py --model "$MODEL" --run-dir "$RUN" \
  --gpu h100 --gpus 4 --dry-run
```

Omit `--dry-run` only when the allocation is ready. This starts one replica
(H100 TP4 or `--gpu gb300 --gpus 2`), not a trainer or the PEAR simulator
pool. `--gpu custom --gpus N` uses one N-way vLLM replica without preset
kernels. Only this mode accepts `--attention-backend` and `--enforce-eager`.
`--sessions-per-replica` and `--gpu-memory-utilization` default to 32 and
0.85. The custom path retains PEAR's worker, token interface and context budget. It is
not a claim of numerical equivalence or a guarantee that the model fits.
The simulator needs a separate allocation from the model replica.

The default context is 260096 tokens, including a 4096-token initial
prompt allowance and a 256000-token response budget. To change these,
export the same `PEAR_RESPONSE_BUDGET` and `PEAR_MAX_MODEL_LEN` in the
replica and client shells. The latter must cover the prompt plus the budget.
When enabled, `inference_model.trace_dir` saves the current camera images,
prompt, state and token history metadata. Keep these artifacts private.

LMCache is disabled to avoid reserving a large host cache for one
worker. Keep the process alive for the evaluation. Wait for the engine
identity JSON and set `PEAR_ROLLOUT_ACTOR` to its `actor` field. In the
FluxVLA worker environment, make the same patched verl and PEAR importable,
set the same Ray address and namespace, and set `PEAR_TOKENIZER_PATH` to
`$MODEL`. The client checks the live engine's model path, load format and
context size before inference. This does not replace recording a digest of
the weights and tokenizer; never replace files in place during a run.

Start the FluxVLA policy on CPU. The separate replica handles GPU inference.
The optional HTTP path (`use_official_rollout=False`) uses `PEAR_BASE_URL`
and `PEAR_MODEL`; it reconstructs text rather than retaining token IDs.

```bash
export CONFIG="$PWD/configs/pear/qwen3_8_27b_pear_robolab_inference.py"
CUDA_VISIBLE_DEVICES='' "$VERL_PYTHON" scripts/pear_entry.py serve \
  --config "$CONFIG" --request-timeout-s 1500
```

On the simulator host, follow `docs/robolab.md` in a matching
[FluxThemis](https://github.com/FluxVLA/FluxThemis) checkout containing
`configs/robolab/pear.py`. Run `--smoke --dry-run` first, then `--smoke`
for one episode or `--full` for all 120 tasks (one episode each).

Each decision uses two 640 × 360 RGB views and seven state values. FluxThemis
executes up to 100 absolute-IK controls per decision. Only native success
counts as a win. Following PEAR's `pear/envs/robolab/scores.py`, budget
exhaustion, invalid actions and physics divergence count as losses, not
missing trials. Check the run status and trial count before reporting results.
The native HDF5 Score is separate from success rate.

## Post-training

Use an existing Ray cluster with PEAR's role labels, simulator environments
and shared paths. The local reward helpers are for tests, not a trainer.

Set `MODEL` to the original
`Qwen/Qwen3.8-27B` directory (revision
`1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`), and `RUN` to a new directory.
Set `WORK_DIR` to the directory built by PEAR's installer. Pass the simulator
paths to the Ray workers explicitly; adapt them if installed elsewhere.

```bash
sim=(sim_env.libero_python="$WORK_DIR/envs/libero/bin/python"
     sim_env.libero_config_path="$WORK_DIR/envs/libero/etc/libero"
     sim_env.libero_mesa_dir="$WORK_DIR/envs/mesa")

"$VERL_PYTHON" scripts/pear_entry.py rl --dry-run \
  --config configs/pear/rl/stage1_libero.py --work-dir "$RUN/stage1" \
  --cfg-options model.path="$MODEL" "${sim[@]}"
```

Stage 1 uses the upstream LIBERO Goal, Spatial and Object tasks. Stage 2
(`stage2_libero.py`) uses all four LIBERO suites. Stage 3
(`stage3_libero_robodojo.py`) adds RoboDojo training data and requires its
simulator pool. Neither depends on a RoboDojo evaluation client. The optional
length-penalty recipe resumes a full stage 3 checkpoint, not an exported
model. Set `runner.resume_from_path` to that checkpoint. These later
recipes use PEAR's own tools. For the documented stage 3 GB300 layout,
set `sim_env.robodojo_apps_per_gpu=24` instead of the H100 default of 8.

For later stages set `model.path` to the exported actor and
`model.draft_model` to the local base model directory. Both must be visible
to workers.

Before dropping `--dry-run`, explicitly review `cluster.trainer_nnodes`,
`cluster.rollout_nnodes`, `cluster.sim_nnodes`, `hardware.gpu_arch`, GPU
counts, cache memory, step limits and the generated command. Example sizes
are not resource discovery. A dry run neither starts Ray nor verifies assets.
Before a real launch, source PEAR's `scripts/gpu_process_variables.sh`
with the installed verl environment as in the upstream recipes. Use
separate output directories: an existing checkpoint marker can resume a
training run.

Keep the patched verl checkout and its Git metadata for the launch check.
On resume let PEAR reissue unfinished sessions; do not clear its queue.

## Export a distributed actor for the next stage

Set `STEP` to a frozen `global_step_N` folder and `EXPORT` to a new directory.
Use `MODEL` from the start of that training stage, not a later policy.

```bash
"$VERL_PYTHON" scripts/pear_rl_export.py "$STEP" "$EXPORT" --backend verl \
  --base-model-dir "$MODEL" --run-config "$HYDRA_CONFIG"
```

`HYDRA_CONFIG` is the original launch's `.hydra/config.yaml`. If omitted,
the wrapper selects the latest launch in the run's `hydra` directory.
PEAR selects the backend and FP32 modules from this config. Check the
exported shards, tensor dtypes, tokenizer and processor before supplying
`model.path` to the next stage. A single-file consolidated export is not a
test of VeOmni shard merging.

## CPU checks

From the FluxVLA checkout with the CPU test dependencies installed:

```bash
python -m pytest --cpu-model-tests -m 'not themis' \
  test/test_models/test_pear_vla.py test/test_runners/test_pear_serving_and_rl.py
```

With the companion checkout on `PYTHONPATH` and its dependencies installed,
omit the marker filter to include the cross-repository checks.
