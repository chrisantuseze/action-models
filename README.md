# Action Models Playground

A research testbed on the **CALVIN** benchmark for:

1. **VLA**: **π0.5** (Physical Intelligence, [`openpi`](https://github.com/Physical-Intelligence/openpi)), fine-tuned on CALVIN.
2. **World-action model**: **ACWM**, an *action-conditioned* world-action model in this repo. It predicts the next
   observation latent and robot state **given the current state and action**, and predicts action chunks from the
   current state and history.
3. **VLA + WAM synergy**: π0.5 proposes K action chunks; ACWM imagines each chunk's consequences; the chunk with
   the highest imagined task progress is executed.

All three are evaluated closed-loop in the real CALVIN simulator with the official protocol
(1000 chains × 5 language-specified subtasks, average completed length).

---

## Architecture

```
                         ┌───────────────── openpi env (py3.11, JAX) ─────────────────┐
 CALVIN raw split ──► convert_calvin_to_lerobot ──► LeRobot ──► compute_norm_stats ──► train (LoRA)
                         │                                                     │
                         │                     scripts/pi05/serve.py ◄─────────┘ checkpoint
                         └───────────────────────────│─────────────────────────────┘
                                                     │ websocket (openpi-client), can be remote
 ┌──────────────── main env (py3.10, PyTorch) ───────▼────────────────────────────────┐
 │  CALVIN sim (calvin_env, EGL) ◄──► MultistepEvaluator ◄──► policy:                  │
 │                                                         • Pi05Policy               │
 │  CALVIN raw split ──► scripts/acwm/train.py ──► ACWM ──►• ACWMPolicy               │
 │                                                         • SynergyPolicy (π0.5 + ACWM)│
 └─────────────────────────────────────────────────────────────────────────────────────┘
```

Two environments are needed because CALVIN's simulator stack only works on Python 3.10, while openpi requires
3.11 and its own pinned JAX/LeRobot. π0.5 also needs more GPU memory than a consumer card: inference needs
more than 8 GB and LoRA fine-tuning more than 22.5 GB. So it runs as a server, locally or on a remote GPU.

### ACWM (Action-Conditioned World-Action Model), `src/models/acwm/`

* **Perception (frozen):** DINOv2-S by default (`mae_vitb16`, GR-1's backbone, and `dinov2_vitb14` also
  available). Each camera frame becomes CLS + 4×4 pooled patch tokens, layer-normalised.
* **Sequence:** `[lang] | z_t (34 tokens: static + gripper cams) | s_t | a_t | z_{t+1} | …`, a causal transformer
  with a block-causal mask.
* **Read-outs:**
  * at `s_t`, which cannot see `a_t`: action chunk `â_{t:t+10}` and task progress `p̂_t`;
  * at `a_t`, which does see `a_t`: next latent `ẑ_{t+1}` and next state `ŝ_{t+1}`.
* **Imagination:** predicted latents live in the input space, so `imagine()` rolls any candidate plan forward
  autoregressively with a sliding window of the training length.
* **Losses:** latent MSE, state MSE, smooth-L1 for the arm and BCE for the gripper (chunks masked at the
  segment boundary), and BCE for progress.

---

## Setup

```bash
git submodule update --init --recursive        # external/openpi, external/calvin (+tacto), external/GR-1

# Main env: CALVIN simulator, ACWM, evaluation (Python 3.10, torch cu128)
uv sync --extra calvin --extra dev

# openpi env: pi0.5 conversion / training / serving (Python 3.11)
cd external/openpi && GIT_LFS_SKIP_SMUDGE=1 uv sync && cd ../..

# Data: debug (~1.3 GB) for smoke tests; ABC (~517 GB) for the standard ABC→D benchmark
scripts/calvin/download_data.sh debug
scripts/calvin/download_data.sh ABC
```

## Pipelines

### 1. π0.5 on CALVIN (openpi env)

```bash
export HF_LEROBOT_HOME=$PWD/data/lerobot
OPENPI="uv run --project external/openpi python"

$OPENPI scripts/pi05/convert_calvin_to_lerobot.py --split-dir data/calvin/task_ABC_D/training --repo-id calvin/task_ABC_D
$OPENPI scripts/pi05/compute_norm_stats.py --config-name pi05_calvin_lora --repo-id calvin/task_ABC_D
$OPENPI scripts/pi05/train.py pi05_calvin_lora --exp-name abc_lora --repo-id calvin/task_ABC_D
$OPENPI scripts/pi05/serve.py --checkpoint-dir checkpoints/openpi/pi05_calvin_lora/abc_lora/29999 --repo-id calvin/task_ABC_D
```

Configs (`openpi_calvin/config.py`, registered into openpi at runtime):
* `pi05_calvin_lora`: LoRA, batch 32, 30k steps.
* `pi05_calvin`: full fine-tune.

Both use action horizon 10, start from `gs://openpi-assets/checkpoints/pi05_base`, and use 7-d `rel_actions`.
State is `robot_obs` with roll and yaw as sin/cos (17-d, `src/calvin/state.py`), but pi0.5 ignores it while
`discrete_state_input=False`. Observations: static camera → base view, gripper camera → wrist view.

### 2. ACWM (main env)

```bash
uv run python scripts/acwm/train.py --config configs/acwm/calvin_abc.yaml
uv run python scripts/acwm/train.py --config configs/acwm/calvin_debug.yaml --set train.max_steps=300   # smoke test
```

### 3. Closed-loop CALVIN evaluation (main env)

```bash
SPLIT=data/calvin/task_ABC_D/validation
uv run python scripts/calvin/eval.py --policy pi05    --split-dir $SPLIT --pi05-host <server>
uv run python scripts/calvin/eval.py --policy acwm    --split-dir $SPLIT --acwm-ckpt outputs/acwm/abc/last.pt
uv run python scripts/calvin/eval.py --policy synergy --split-dir $SPLIT --acwm-ckpt outputs/acwm/abc/last.pt \
    --pi05-host <server> --num-candidates 5 --horizon 10 --replan-steps 5
```

Outputs go to `outputs/calvin_eval/<policy>/`:
* `results.jsonl`: one line per chain; interrupted runs resume from it.
* `summary.json`: average length, success rate for 1–5 chained subtasks, and per-task success.
* `synergy_decisions.jsonl`: per-replan candidate scores, synergy only.
* `videos/`: with `--num-videos N`.

## Tests

```bash
uv run pytest                                                            # main env
uv run --project external/openpi pytest tests/test_openpi_calvin.py      # openpi side
```

## Layout

```
openpi_calvin/            pi0.5 ↔ CALVIN: transforms, TrainConfigs, multi-candidate server wrapper (openpi env)
src/calvin/               dataset reader, simulator wrapper, official eval sequences + evaluator
src/models/acwm/          ACWM config, frozen encoders, model, runtime (checkpoint/encode/history)
src/policies/             Pi05Policy (websocket client), ACWMPolicy, SynergyPolicy
src/training/             ACWM data windows + training loop
src/data/                 earlier generic dataset adapters (not used by the CALVIN pipeline)
scripts/{calvin,acwm,pi05}/  entry points
external/                 openpi, calvin, GR-1 submodules
```
