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

### B. WAM Baseline: GR-1 (ByteDance Research)
* **Paradigm:** Joint Video-Language-Action / World Action Foundation Model.
* **Architecture:** Causal GPT-style transformer with MAE ViT visual encoder pre-trained on internet-scale video (Ego4D / web data).
* **Key Innovation:** Jointly predicts future visual observations ($\hat{O}_{t+1}$) and robot actions ($\hat{A}_t$) end-to-end.
* **Input $\to$ Output:** $(O_{\le t}, A_{< t}, \text{Language}) \longrightarrow (\hat{O}_{t:t+H}, \hat{A}_{t:t+H})$.
* **Reference Repository:** [`bytedance/GR-1`](https://github.com/bytedance/GR-1).

---

## 2. Research Synergies to Explore

1. **Direct Execution vs. Foresight:**
   * Benchmark reactive flow-matched actions ($\pi_{0.5}$) against joint predictive actions (GR-1) on ambiguous scenes, novel object layouts, and visual clutter.
2. **Imagination-Guided Action Filtering & Re-ranking:**
   * Sample $K$ candidate action chunk trajectories from $\pi_{0.5}$'s flow matching distribution.
   * Roll each candidate chunk forward through GR-1's world model to generate imagined future frames $\hat{O}_{t+H}^{(k)}$.
   * Score candidates using a visual goal similarity or task progress discriminator to select the optimal action trajectory before sending motor commands to the robot.
3. **Dynamics Pretraining Transfer:**
   * Compare sample-efficiency when fine-tuning GR-1 (which has world dynamics priors) versus $\pi_{0.5}$ on few-shot demonstration regimes (e.g., 5, 20, 50 demonstrations).

---

## 3. Data & Benchmark Strategy

* **Primary Simulation Benchmark:** **CALVIN** (PyBullet multi-task manipulation, 34 tasks, 7-DoF actions).
  * Data available via Hugging Face (`StarCycle/calvin_lmdb`).
* **Secondary / Embodied Benchmark:** **LeRobot ALOHA Sim** (`lerobot/aloha_sim_transfer_cube_human`, `lerobot/aloha_sim_insertion_human`).
* **Zero-Download Synthetic Oracle:**
  * Built-in synthetic trajectory generator in `src/data/synthetic_generator.py` for testing and debugging pipelines without downloading 30+ GB datasets.

---

## 4. Phased Roadmap & Progress Checklist

### Phase 1: Project Scaffolding & Unified Interface (Current)
- [x] Initialize Git repository and directory layout.
- [x] Configure standalone Python package tooling (`uv`).
- [x] Implement `UnifiedTrajectoryDataset` supporting both VLA chunking and WAM next-frame supervision.
- [x] Implement synthetic trajectory generator for zero-dependency local testing.
- [x] Implement model wrappers: $\pi_{0.5}$ policy interface & GR-1 WAM interface.
- [x] Implement the `ImaginationRanker` synergy module.
- [x] Add automated unit tests.

### Phase 2: Dataset Adapters & Pretrained Setup
- [x] Implement CALVIN dataset adapter (`src/data/calvin_adapter.py`) supporting step NPZs and `auto_lang_ann.npy`.
- [x] Implement LeRobot dataset adapter (`src/data/lerobot_adapter.py`) supporting episode bundles and HuggingFace records.
- [x] Build sample data builder CLI (`scripts/download_sample_data.py`).
- [x] Add automated adapter test coverage (`tests/test_adapters.py`).
- [x] Clone and integrate `openpi` submodule for $\pi_{0.5}$ (`external/openpi`).
- [x] Clone and integrate `GR-1` submodule (`external/GR-1`) with checkpoint bindings.
- [x] Build checkpoint manager CLI (`scripts/download_checkpoints.py`).
- [x] Wire model classes to dynamically detect and hook into submodules (`src/models/vla/pi05_policy.py`, `src/models/wam/gr1_wam.py`).
- [x] Implement real neural forward execution dispatch: `policy.infer(...)` for $\pi_{0.5}$ and `policy(...)`/`step()` for GR-1.
- [x] Add model wiring and live dispatch test coverage (`tests/test_model_wiring.py`).

### Phase 3: Closed-Loop Simulation & Evaluation Harness
- [x] Implement CALVIN simulation environment wrapper (`src/envs/calvin_env.py`).
- [x] Implement multi-step policy evaluation runner (`src/evaluators/benchmark_runner.py`).
- [x] Implement closed-loop benchmark comparison CLI (`scripts/run_benchmark_eval.py`).
- [x] Add automated evaluation harness test coverage (`tests/test_evaluation.py`).
- [ ] Connect remote/GPU compute for full model weight fine-tuning.

### Phase 3: Fine-Tuning & Closed-Loop Evaluation
- [ ] Fine-tune $\pi_{0.5}$ on CALVIN/ALOHA dataset using LoRA.
- [ ] Fine-tune GR-1 on identical dataset split.
- [ ] Evaluate baseline task completion rates in closed-loop simulation.

### Phase 4: Synergy Experiments
- [ ] Run closed-loop rollouts using $\pi_{0.5} + \text{GR-1}$ Imagination Re-ranking.
- [ ] Quantify success rate improvement and rollout failure modes.
- [ ] Log visual imagination predictions alongside executed trajectories.
