# Project Plan & Tracking: Action Models Test Ground (VLA + WAM)

> **Repository:** `action_models`  
> **Status:** Initialized & Active  
> **Primary Goal:** Implement, fine-tune, evaluate, and synthesize **Vision-Language-Action (VLA)** models and **World Action Models (WAM)**.

---

## 1. Core Models Selected

### A. VLA Baseline: $\pi_{0.5}$ (Physical Intelligence / `openpi`)
* **Paradigm:** Flow Matching Vision-Language-Action Model.
* **Architecture:** Multimodal vision-language backbone co-trained with flow-matching action chunking heads.
* **Key Innovation:** Heterogeneous co-training across diverse robot embodiments (ALOHA, DROID) and internet-scale vision data with *knowledge insulation* for open-world generalization.
* **Input $\to$ Output:** $(O_t, \text{Language}) \longrightarrow \hat{A}_{t:t+H}$ (high-frequency action chunks).
* **Reference Repository:** [`Physical-Intelligence/openpi`](https://github.com/Physical-Intelligence/openpi).

### B. World-Action Model: ACWM (Action-Conditioned World-Action Model, this repo)
* **Why not GR-1 directly:** GR-1's `forward(rgb, hand_rgb, state, language, attention_mask)` takes no actions as input,
  so it cannot predict the consequence of a *given* candidate action chunk, which is what re-ranking needs.
  GR-1 remains in `external/GR-1` as a reference/baseline.
* **Architecture:** GR-1-style causal transformer over `[lang] | z_t | s_t | a_t | …` with a block-causal mask;
  frozen DINOv2-S latents (CLS + 4×4 pooled patches per camera).
* **Input $\to$ Output:**
  * policy read-out at $s_t$: $(z_{\le t}, s_{\le t}, a_{<t}, \text{lang}) \to \hat{A}_{t:t+k}$ and task progress $\hat p_t$;
  * dynamics read-out at $a_t$: $(z_{\le t}, s_{\le t}, a_{\le t}, \text{lang}) \to (\hat z_{t+1}, \hat s_{t+1})$.
* **Imagination:** autoregressive latent rollout of any candidate plan (`ACWM.imagine`).

---

## 2. Research Synergies to Explore

1. **Direct Execution vs. Foresight:**
   * Benchmark reactive flow-matched actions ($\pi_{0.5}$) against ACWM's world-model-trained action head on ambiguous scenes, novel object layouts, and visual clutter.
2. **Imagination-Guided Action Filtering & Re-ranking:**
   * Sample $K$ candidate action chunk trajectories from $\pi_{0.5}$'s flow matching distribution.
   * Roll each candidate chunk forward through ACWM, conditioned on the candidate's actions, to imagine future latents $\hat{z}_{t+H}^{(k)}$.
   * Score candidates by imagined task-progress gain (plus optional agreement with ACWM's own action prediction) and execute the best (`src/policies/synergy.py`).
3. **Dynamics Pretraining Transfer:**
   * Compare sample-efficiency when training ACWM (dynamics-supervised) versus $\pi_{0.5}$ on few-shot demonstration regimes (e.g., 5, 20, 50 demonstrations).

---

## 3. Data & Benchmark Strategy

* **Primary Simulation Benchmark:** **CALVIN** (PyBullet multi-task manipulation, 34 tasks, 7-DoF actions).
  * Official splits from calvin.cs.uni-freiburg.de via `scripts/calvin/download_data.sh {debug,D,ABC,ABCD}`; benchmark: ABC→D.
* **Secondary / Embodied Benchmark:** **LeRobot ALOHA Sim** (`lerobot/aloha_sim_transfer_cube_human`, `lerobot/aloha_sim_insertion_human`).
* **Zero-Download Synthetic Oracle:**
  * Built-in synthetic trajectory generator in `src/data/synthetic_generator.py` for testing and debugging pipelines without downloading 30+ GB datasets.

---

## 4. Phased Roadmap & Progress Checklist

### Phase 1: Scaffolding (done)
- [x] Repository layout, uv tooling, submodules (`openpi`, `calvin`, `GR-1`).

### Phase 2: Real pipelines (done; verified on the CALVIN debug split)
- [x] CALVIN raw-split reader (`src/calvin/dataset.py`); debug split downloaded via `scripts/calvin/download_data.sh`.
- [x] Real CALVIN simulator wrapper, headless EGL (`src/calvin/env.py`).
- [x] Official multistep evaluator with upstream sequences and initial states (parity-tested), resumable (`src/calvin/evaluate.py`).
- [x] pi0.5: CALVIN→LeRobot conversion, openpi transforms + TrainConfigs (LoRA / full), norm stats, train + serve
      scripts, multi-candidate server (`openpi_calvin/`, `scripts/pi05/`). Verified up to a fully transformed training batch.
- [x] pi0.5 websocket client policy (`src/policies/pi05.py`).
- [x] ACWM model, frozen encoders, training loop (`src/models/acwm/`, `src/training/`); 300-step smoke run on debug data.
- [x] ACWM policy and pi0.5+ACWM synergy policy; closed-loop smoke runs in the real simulator.
- [x] Tests: causality invariants, protocol parity, policies, evaluator (`tests/`).

### Handoff (2026-12-01, moving to a >=32 GB server)
* State: roll and yaw are now sin/cos (17-d, `src/calvin/state.py`). ACWM checkpoints and norm stats made before this are invalid.
* pi0.5 has never been trained or served with a real checkpoint, and no benchmark numbers exist.
* pi0.5 ignores state with `discrete_state_input=False`. To decide before the fine-tune: keep it, or enable it
  (which also needs the norm stats recomputed and the token length checked).
* Not in git, recreate on the server: both venvs, `data/`, `assets/`, `outputs/`, `checkpoints/`.
  Clone with `--recurse-submodules` (`external/calvin` nests `calvin_env`).
* To decide: scale up `configs/acwm/calvin_abc.yaml` for 32 GB; add a GreenWAM baseline adapter.
* World model: keep ACWM. GreenWAM (CALVIN ABC->D avg len 4.64, no training code) as baseline policy; OpenWAM
  (arXiv 2610.07922) forward-dynamics mode as optional ranking comparison.
* `src/data/` is legacy and unused by the CALVIN pipeline.

### Phase 3: Training at scale (needs data + GPU)
- [ ] Download `task_ABC_D` (~517 GB).
- [ ] Fine-tune pi0.5 (LoRA needs a GPU with more than 22.5 GB; the local RTX 5060 has 8 GB, so use a remote GPU).
- [ ] Train ACWM on ABC (fits the local 8 GB GPU with `configs/acwm/calvin_abc.yaml`).
- [ ] Baselines: pi0.5 and ACWM-policy average length on ABC→D (1000 chains).

### Phase 4: Synergy experiments
- [ ] pi0.5 + ACWM re-ranking on ABC→D; sweep K, horizon, score weights.
- [ ] Measure ACWM imagination quality: latent/state error vs. rollout depth on held-out data.
- [ ] Failure analysis per task (`summary.json` per_task, `synergy_decisions.jsonl`).
- [ ] Optional: latent→pixel decoder to visualise imagined futures.
