<p align="center">
  <h1 align="center">RAQL — Resolution-Adaptive Quantum Learning</h1>
  <p align="center">
    <em>Measurement-Level Privacy Leakage Analysis &amp; Protection in Federated Quantum Learning</em>
  </p>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" alt="Python 3.10+"/>
  <img src="https://img.shields.io/badge/PyTorch-2.2-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.2"/>
  <img src="https://img.shields.io/badge/PennyLane-0.44-6C63FF?logo=data:image/svg+xml;base64,..." alt="PennyLane 0.44"/>
  <img src="https://img.shields.io/badge/License-Academic-blue" alt="License"/>
</p>

---

## Table of Contents

- [Overview](#overview)
- [Key Contributions](#key-contributions)
- [Architecture](#architecture)
- [Theoretical Foundations](#theoretical-foundations)
- [Project Structure](#project-structure)
- [Module Reference](#module-reference)
- [Datasets](#datasets)
- [Experiment Pipeline](#experiment-pipeline)
- [Results](#results)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Citation](#citation)

---

## Overview

**RAQL** (Resolution-Adaptive Quantum Learning) is a novel privacy-preserving framework for **Federated Quantum Machine Learning** that introduces **measurement-level differential privacy** — a fundamentally different privacy paradigm from conventional gradient-level perturbation (DP-SGD).

Instead of adding noise to high-dimensional gradient vectors, RAQL applies privacy protection at the **quantum measurement output** — a single scalar value produced when a quantum state collapses during measurement. By dynamically adapting the **resolution** (granularity) of this measurement output, RAQL achieves provably tighter privacy guarantees with significantly lower accuracy degradation.

### The Core Idea

```
Traditional DP-SGD:   Protect gradients → O(n_params) dimensional noise
RAQL:                 Protect measurements → O(1) dimensional noise + resolution control
```

A Variational Quantum Circuit (VQC) produces a probability distribution upon measurement. RAQL introduces three resolution levels that control how much information is released:

| Resolution | Output | Channel Capacity | Privacy Level |
|:----------:|:------:|:-----------------:|:-------------:|
| **High** | Full probability `p ∈ [0, 1]` | `log₂(2ⁿ)` bits | Lowest |
| **Medium** | Quantized to `k` bins | `log₂(k)` bits | Moderate |
| **Low** | Binary `{0, 1}` | `1` bit | Highest |

An intelligent controller — either a **rule-based Z-score detector** or a **reinforcement learning (RL) agent** — dynamically selects the optimal resolution at each training step based on real-time privacy leakage estimation, model convergence status, and resource constraints.

---

## Key Contributions

1. **Measurement-Level Differential Privacy** — First framework to apply DP at the quantum measurement output rather than at the gradient level, exploiting the inherent information bottleneck of quantum measurement.

2. **Resolution-Adaptive Privacy Control** — Dynamic resolution selection via:
   - **Rule-Based Controller**: Stateful Z-score anomaly detection over a sliding window of leakage estimates.
   - **RL Controller**: Policy-gradient agent with UCB exploration, cosine-annealed ε-greedy, and diversity-constrained reward shaping.

3. **Formal Privacy Bounds** — Provable mutual information bound:
   ```
   I(θ; M_R^DP) ≤ min(log₂(|R|), ε · Δ_R)
   ```
   where `|R|` is the resolution cardinality and `Δ_R` is the measurement sensitivity.

4. **Federated Quantum Learning** — Full FedAvg-based federated training pipeline with per-round DP accounting (advanced composition theorem), multi-seed evaluation, and cross-dataset generalization.

5. **Comprehensive Attack Evaluation** — Empirical validation against membership inference attacks (MIA) and reconstruction attacks.

6. **Resource-Aware Optimization** — Energy and communication cost profiling across consumer device classes (smartphone, IoT, edge server).

---

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    FEDERATED SERVER                       │
│                                                          │
│   ┌──────────┐    FedAvg     ┌──────────────────────┐   │
│   │  Global   │◄────────────│  Aggregated Updates    │   │
│   │  Model    │              └──────────────────────┘   │
│   └────┬─────┘                        ▲                  │
│        │ Broadcast                    │ Upload            │
│        ▼                              │                   │
│   ┌─────────────────────────────────────────────────┐   │
│   │              FEDERATED CLIENTS (×N)              │   │
│   │                                                   │   │
│   │  ┌─────────┐    ┌──────────┐    ┌────────────┐  │   │
│   │  │  Local   │───▶│   VQC    │───▶│ Measurement│  │   │
│   │  │  Data    │    │ Training │    │  Output     │  │   │
│   │  └─────────┘    └──────────┘    └──────┬─────┘  │   │
│   │                                         │        │   │
│   │                              ┌──────────▼──────┐ │   │
│   │                              │  RAQL Privacy   │ │   │
│   │                              │  Pipeline       │ │   │
│   │                              │                  │ │   │
│   │                              │ 1. Leakage Est. │ │   │
│   │                              │ 2. Resolution   │ │   │
│   │                              │    Selection    │ │   │
│   │                              │ 3. Output       │ │   │
│   │                              │    Smoothing    │ │   │
│   │                              │ 4. DP Noise     │ │   │
│   │                              └─────────────────┘ │   │
│   └─────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────┘
```

---

## Theoretical Foundations

### Theorem 1 — Measurement-Level Privacy Bound

For a VQC with `n` qubits, measurement resolution `R`, and (ε, δ)-DP mechanism:

```
I(θ; M_R^DP) ≤ min(log₂(|R|), ε · Δ_R)
```

This bound is **inherently tighter** than gradient-level bounds because:
- Measurement output is **1-dimensional** (scalar) vs. gradient space which is **O(n_params)-dimensional**
- Quantum measurement is a **lossy projection** — many quantum states map to the same classical output
- Resolution control provides an **additional privacy amplification knob** beyond DP noise

### Theorem 2 — RAQL Convergence Bound

Under L-smooth loss and bounded gradients, the RAQL algorithm converges at rate:

```
E[||∇F||²] ≤ O((F₀ - F*) / (η·T)) + O(σ²_DP / (n·T)) + O(η · L · σ²)
```

Adaptive resolution **reduces the average σ²_DP** compared to static approaches by using high resolution during safe periods and low resolution during high-risk periods.

### Effective Privacy Amplification

```
ε_eff(R) = ε_base × capacity_factor(R)

  High:   ε_eff = 1.0 × ε_base    (no amplification)
  Medium: ε_eff = 0.5 × ε_base    (2× amplification)
  Low:    ε_eff = 0.1 × ε_base    (10× amplification)
```

---

## Project Structure

```
RAQL-SeniorDesignProject/
│
├── quantum/                        # Quantum computing core
│   ├── vqc_model.py                # Variational Quantum Classifier (PennyLane)
│   ├── measurement.py              # Resolution functions (high/medium/low)
│   ├── train_local.py              # Baseline local VQC training
│   ├── train_local_private.py      # Privacy-aware training with RAQL pipeline
│   └── inference_local_private.py  # Privacy-preserving inference
│
├── privacy/                        # Privacy & control modules
│   ├── dp_mechanism.py             # Gaussian DP mechanism + DP accountant
│   ├── dp_accountant.py            # Privacy budget tracking (advanced composition)
│   ├── leakage_estimator.py        # Entropy-based leakage estimation
│   ├── sensitivity.py              # Resolution-dependent sensitivity
│   ├── adaptive_controller.py      # Rule-based & Z-score adaptive controller
│   ├── rl_controller.py            # RL policy-gradient agent (UCB + diversity)
│   ├── controller_factory.py       # Controller instantiation factory
│   ├── theoretical_bounds.py       # Formal privacy bounds & convergence analysis
│   └── fql_comparison.py           # Gradient-level vs. measurement-level comparison
│
├── federated/                      # Federated learning infrastructure
│   ├── server.py                   # FedAvg aggregation server
│   ├── client_train.py             # Multi-mode client training dispatcher
│   ├── client_dataset.py           # Client dataset wrapper
│   └── client_inference.py         # Client-side inference wrapper
│
├── attacks/                        # Privacy attack implementations
│   ├── membership_inference.py     # Membership inference attack (MIA)
│   └── reconstruction_attack.py    # Least-squares reconstruction attack
│
├── data_loader/                    # Dataset loaders (federated-ready)
│   ├── uci_har_loader.py           # UCI Human Activity Recognition loader
│   └── pamap2_loader.py            # PAMAP2 Physical Activity loader
│
├── preprocessing/                  # Data preprocessing pipeline
│   ├── normalize.py                # Min-max normalization
│   ├── pca_reduce.py               # PCA dimensionality reduction
│   └── quantum_encode.py           # Angle encoding for VQC input
│
├── evaluation/                     # Evaluation utilities
│   ├── accuracy.py                 # Model accuracy evaluation
│   └── plots.py                    # Privacy-utility tradeoff visualization
│
├── analysis/                       # Statistical analysis
│   └── statistical_tests.py        # T-tests, Wilcoxon, Cohen's d
│
├── experiments/                    # Reproducible experiment scripts
│   ├── phase1_check.py             # Data loading verification
│   ├── phase2_leakage_demo.py      # Leakage measurement demo
│   ├── phase3_adaptive_privacy_demo.py  # Adaptive privacy demo (UCI HAR + PAMAP2)
│   ├── phase4_federated_eval.py    # Full federated evaluation (UCI HAR)
│   ├── phase4_federated_pamap2.py  # Full federated evaluation (PAMAP2)
│   ├── phase5_attack_analysis.py   # Attack evaluation (MIA + Reconstruction)
│   └── phase5_optimization.py      # Pareto frontier analysis (ε sweep)
│
├── Final_results/                  # Experimental outputs
│   ├── files/                      # CSV results (40 files, multi-seed)
│   ├── plots/                      # Publication-ready figures (9 plots)
│   └── reports/                    # LaTeX manuscripts
│
├── data/                           # Datasets
│   ├── uci_har/                    # UCI HAR Dataset
│   └── pamap2/                     # PAMAP2 Dataset
│
└── requirements.txt                # Python dependencies
```

---

## Module Reference

### `quantum/vqc_model.py` — Variational Quantum Classifier

The VQC uses PennyLane's `lightning.qubit` backend with adjoint differentiation for efficient gradient computation:

- **Encoding**: Angle embedding via `RY` gates — each qubit encodes one input feature
- **Ansatz**: Parameterized `Rot` gates + `CNOT` entanglement ladder per layer
- **Measurement**: `PauliZ` expectation on qubit 0, converted to class probabilities

### `privacy/rl_controller.py` — Reinforcement Learning Agent

A 3-layer MLP policy network (3→64→32→3) with advanced exploration:

| Feature | Description |
|---------|-------------|
| **UCB Bonus** | Upper Confidence Bound exploration for under-visited resolutions |
| **Cosine ε-Annealing** | Smooth exploration decay across training steps |
| **Warmup Phase** | Round-robin resolution forcing during initial 20% of each episode |
| **Diversity Penalty** | Steep penalty when any resolution usage falls below 10% |
| **Entropy Regularization** | Encourages policy spread to avoid premature convergence |

**Reward function**:
```
R = R_utility + R_privacy + R_cost
  = clip(Δloss, -1, 1) − λ·leakage − β·energy_cost
```

### `privacy/adaptive_controller.py` — Z-Score Controller

Stateful online controller with a sliding window of 50 recent leakage values:
- `Z > 1.0` → **Low resolution** (top 16% risk)
- `Z > 0.0` → **Medium resolution** (above average risk)
- `Z ≤ 0.0` → **High resolution** (below average risk, safe to learn)

### `privacy/dp_mechanism.py` — Differential Privacy

- **Gaussian mechanism** calibrated to `(ε, δ)` with proper `σ = (Δ · √(2ln(1.25/δ))) / ε`
- **DP Accountant** supporting basic and advanced composition theorems
- **MI bound computation** for resolution-dependent privacy guarantees

---

## Datasets

| Dataset | Subjects | Features | Classes | Samples | Domain |
|---------|:--------:|:--------:|:-------:|:-------:|--------|
| **UCI HAR** | 30 | 561 → 12 (PCA) | 6 | 7,352 | Smartphone accelerometer/gyroscope |
| **PAMAP2** | 9 | 19 → 12 (PCA) | 12+ | ~3,800 windows | Physical activity monitoring (IMU + HR) |

Both datasets undergo: **Min-Max Normalization → Global PCA → Normalization → Angle Encoding (×π)**

Each subject is treated as one federated client, preserving natural data heterogeneity (non-IID).

---

## Experiment Pipeline

The experiments are organized in five progressive phases:

```
Phase 1: Data Verification
    └── Validate loaders, feature dimensions, client splits

Phase 2: Leakage Demonstration
    └── Train single client, collect raw quantum measurements, compute leakage

Phase 3: Adaptive Privacy Demo
    └── Single-client RAQL training on both UCI HAR & PAMAP2
    └── Verify resolution switching, energy/communication costs

Phase 4: Full Federated Evaluation (★ Main Experiments)
    └── 5 modes × 2 datasets × 3 seeds × 15 rounds
    └── Modes: Baseline | DP-SGD | Static | Adaptive-Rule | Adaptive-RL
    └── Metrics: Accuracy, Leakage, MIA, Reconstruction MSE, DP Budget

Phase 5: Attack Analysis & Pareto Optimization
    └── Detailed MIA & reconstruction evaluation
    └── Epsilon sweep (0.1, 0.5, 1.0, 5.0, 10.0) for Pareto frontier
```

### Training Modes

| Mode | Resolution | Privacy | Controller |
|------|:---------:|:-------:|:----------:|
| `baseline` | High (fixed) | None | — |
| `dp_sgd` | High (fixed) | Gradient-level DP | — |
| `static` | Low (fixed) | Measurement-level DP | — |
| `adaptive_rule` | Dynamic | Measurement-level DP | Z-Score |
| `adaptive_rl` | Dynamic | Measurement-level DP | RL Agent |

---

## Results

### Generated Plots

The `Final_results/plots/` directory contains 9 publication-ready figures:

| # | Plot | Description |
|:-:|------|-------------|
| 1 | `accuracy_over_rounds.png` | Model accuracy convergence across all 5 modes |
| 2 | `leakage_over_rounds.png` | Privacy leakage trajectory per round |
| 3 | `mia_accuracy_comparison.png` | Membership inference attack success rates |
| 4 | `reconstruction_mse_comparison.png` | Reconstruction attack MSE comparison |
| 5 | `resolution_distribution.png` | Adaptive resolution selection breakdown |
| 6 | `pareto_privacy_utility.png` | Privacy-utility Pareto frontier |
| 7 | `cumulative_epsilon.png` | DP budget consumption over rounds |
| 8 | `energy_savings_comparison.png` | Energy efficiency across modes |
| 9 | `resolution_diversity.png` | Resolution diversity scores (RL vs. Rule) |

### Result Files

- **40 CSV files** across 2 datasets × 5 modes × 3 seeds + aggregated summaries
- Multi-seed evaluation (seeds: 42, 100, 2023) with mean ± std reporting
- Statistical significance testing via T-tests, Wilcoxon signed-rank, and Cohen's d

---

## Getting Started

### Prerequisites

- **Python** ≥ 3.10
- **CUDA** (optional, for GPU-accelerated PyTorch)

### Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/RAQL-SeniorDesignProject.git
cd RAQL-SeniorDesignProject

# Create a virtual environment
python -m venv myenv
source myenv/bin/activate    # Linux/macOS
myenv\Scripts\activate       # Windows

# Install dependencies
pip install -r requirements.txt
```

### Dataset Setup

1. **UCI HAR**: Download from [UCI ML Repository](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) and extract to `data/uci_har/UCI HAR Dataset/`
2. **PAMAP2**: Download from [UCI ML Repository](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring) and extract to `data/pamap2/PAMAP2_Dataset/Protocol/`

---

## Usage

### Step 1 — Verify Data Loading

```bash
python experiments/phase1_check.py
```

### Step 2 — Run Leakage Demonstration

```bash
python experiments/phase2_leakage_demo.py
```

### Step 3 — Adaptive Privacy Demo (Single Client)

```bash
python experiments/phase3_adaptive_privacy_demo.py
```

### Step 4 — Full Federated Evaluation

```bash
# UCI HAR (all modes, 3 seeds, 15 rounds)
python experiments/phase4_federated_eval.py

# PAMAP2 (all modes, 3 seeds, 15 rounds)
python experiments/phase4_federated_pamap2.py
```

### Step 5 — Attack Analysis & Optimization

```bash
# Membership inference & reconstruction attacks
python experiments/phase5_attack_analysis.py

# Pareto frontier (epsilon sweep)
python experiments/phase5_optimization.py
```

### Step 6 — Statistical Significance Tests

```bash
python analysis/statistical_tests.py
```

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| Quantum Circuit Simulation | [PennyLane](https://pennylane.ai/) 0.44 + Lightning backend |
| Deep Learning | [PyTorch](https://pytorch.org/) 2.2 |
| Data Processing | NumPy, Pandas, Scikit-learn |
| Visualization | Matplotlib |
| Statistical Analysis | SciPy |

---

## Citation

If you use this work in your research, please cite:

```bibtex
@misc{raql2026,
  title   = {Resolution-Adaptive Quantum Measurement Level Privacy Leakage
             and Protection in Federated Quantum Learning},
  year    = {2026},
  note    = {Senior Design Project}
}
```

---

<p align="center">
  <sub>Built with ⚛️ quantum circuits and 🔒 differential privacy</sub>
</p>
