# Action Models Playground

A unified research and experimentation testbed for:
1. **Vision-Language-Action (VLA)** Models: Starting with **$\pi_{0.5}$** (Physical Intelligence / `openpi`).
2. **World Action Models (WAM)**: Starting with **GR-1** (ByteDance joint video-action foundation model).
3. **VLA + WAM Synergy**: Imagination-guided action chunk re-ranking and foresight verification.

---

## Repository Architecture

```
action_models/
├── PROJECT_PLAN.md                # Detailed project roadmap, specs & tracking
├── README.md                      # Overview & quickstart
├── pyproject.toml                 # Package definition & dependencies
├── configs/                       # Experiment configurations
│   ├── vla/pi05_default.yaml
│   ├── wam/gr1_default.yaml
│   └── synergy/imagination_eval.yaml
├── src/
│   ├── data/
│   │   ├── unified_dataset.py     # Unified trajectory dataset (supports VLA & WAM)
│   │   └── synthetic_generator.py # Local synthetic data generator for zero-download testing
│   └── models/
│       ├── vla/pi05_policy.py     # pi0.5 policy wrapper & flow matching interface
│       ├── wam/gr1_wam.py         # GR-1 joint state-action prediction interface
│       └── synergy/
│           └── imagination_ranker.py # Foresight action filter using WAM imagination
├── scripts/
│   └── run_demo_synergy.py        # End-to-end demonstration script
└── tests/
    └── test_pipeline.py           # Automated unit and integration tests
```

---

## Quickstart

### 1. Environment Setup (using `uv`)

```bash
# Make sure uv is available in PATH
export PATH="$HOME/.local/bin:$PATH"

# Create and activate virtual environment
uv venv .venv
source .venv/bin/activate

# Install the project in editable mode
uv pip install -e .
```

### 2. Run the Synergy Demo

Run a complete demonstration showing synthetic trajectory generation, $\pi_{0.5}$ candidate sampling, and GR-1 imagination-based scoring:

```bash
python scripts/run_demo_synergy.py
```

### 3. Run the Automated Tests

```bash
python -m unittest discover -s tests -p "test_*.py"
```
