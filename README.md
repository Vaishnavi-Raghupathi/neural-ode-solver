# Hybrid Neural–Numerical Error-Corrected ODE Solver

A systematic comparison of classical numerical methods, hybrid ML-enhanced solvers, and Physics-Informed Neural Networks (PINNs) for solving nonlinear ordinary differential equations across varying stiffness regimes.

## Overview

This project explores when and why machine learning-enhanced numerical solvers outperform classical methods. Through controlled experiments on benchmark dynamical systems, we demonstrate that different neural architectures excel in different numerical regimes.

### Key Results

- 93.3% error reduction using Hybrid RK4+NN on Van der Pol oscillator (mildly stiff regime)
- 81% error reduction using PINN on Robertson stiff chemical kinetics system
- Systematic benchmarking across 3 solver architectures and 2 nonlinear ODE systems

## Methodology

### Solvers Implemented

1. **Classical RK4**: Fourth-order Runge-Kutta baseline
2. **Hybrid RK4+NN**: Neural network correction model that learns RK4's truncation error
3. **Physics-Informed Neural Network (PINN)**: Enforces ODE residuals through physics-based loss functions

### Test Systems

**Van der Pol Oscillator**

The Van der Pol equation models nonlinear oscillatory behavior with parameter-controlled stiffness.

- Parameters tested: μ = 1.0 (mild), μ = 2.5 (moderate stiffness)
- Purpose: Benchmark oscillatory behavior with varying stiffness

**Robertson Chemical Kinetics**

A three-component stiff chemical reaction system with widely separated time scales.

- Purpose: Highly stiff system where explicit methods typically fail

## Experimental Results

### Experiment 1: Van der Pol (μ = 1.0, dt = 0.05)

**Fine timestep regime**

| Solver | Final Error |
|--------|-------------|
| RK4 | 3.0 × 10⁻⁵ |
| Hybrid RK4+NN | 3.4 × 10⁻⁵ (12% degradation) |
| PINN | Failed (phase drift) |

**Analysis**: At near-machine-precision accuracy, no learnable residual structure exists. Neural methods fit numerical noise.

### Experiment 2: Van der Pol (μ = 2.5, dt = 0.25)

**Coarse timestep, mildly stiff regime**

| Solver | Final Error | Improvement |
|--------|-------------|-------------|
| RK4 | 0.62 | Baseline |
| Hybrid RK4+NN | 0.04 | 93.3% reduction |
| PINN | 0.18 | 71% reduction |

**Analysis**: Moderate stiffness creates structured truncation error. Hybrid model learns this pattern and corrects consistently over time.

### Experiment 3: Robertson Stiff System

**Highly stiff regime**

| Solver | Final Error | Improvement |
|--------|-------------|-------------|
| RK4 | 1.19 | Baseline (unstable) |
| Hybrid RK4+NN | 1.15 | 3% reduction (inherits instability) |
| PINN | 0.23 | 81% reduction |

**Analysis**: Explicit RK4 is fundamentally inappropriate for stiff systems. PINN bypasses numerical stiffness constraints by enforcing ODE residuals continuously.

## Installation

Clone repository:
```
git clone https://github.com/Vaishnavi-Raghupathi/neural-ode-solver.git
cd neural-ode-solver
```

Create virtual environment:
```
python -m venv venv
source venv/bin/activate
```

On Windows use: `venv\Scripts\activate`

Install dependencies:
```
pip install -r requirements.txt
```

### Requirements

- torch >= 2.0.0
- numpy >= 1.24.0
- scipy >= 1.10.0
- matplotlib >= 3.7.0

## Usage

### Quick Start
```python
from solvers import RK4Solver, HybridSolver, PINNSolver
from systems import VanDerPol, Robertson

# Define ODE system
system = VanDerPol(mu=2.5)

# Initialize solver
solver = HybridSolver(system, dt=0.25, hidden_dim=64)

# Solve
t, y = solver.solve(t_span=(0, 20), y0=[2.0, 0.0])

# Evaluate
error = solver.compute_error(y_true)
print(f"Final error: {error:.4f}")
```

### Running Experiments

Reproduce Van der Pol experiments:
```
python experiments/van_der_pol_fine.py
python experiments/van_der_pol_coarse.py
```

Reproduce Robertson experiment:
```
python experiments/robertson_stiff.py
```

Generate comparison plots:
```
python experiments/plot_results.py
```

## Project Structure
```
neural-ode-solver/
│
├── solvers/
│   ├── rk4.py              # Classical RK4 implementation
│   ├── hybrid.py           # Hybrid RK4+NN solver
│   └── pinn.py             # Physics-Informed Neural Network
│
├── systems/
│   ├── van_der_pol.py      # Van der Pol oscillator
│   └── robertson.py        # Robertson chemical kinetics
│
├── experiments/
│   ├── van_der_pol_fine.py
│   ├── van_der_pol_coarse.py
│   ├── robertson_stiff.py
│   └── plot_results.py
│
├── utils/
│   ├── metrics.py          # Error calculation utilities
│   └── visualization.py    # Plotting helpers
│
├── requirements.txt
└── README.md
```

## Key Insights

### When to Use Each Solver

| Regime | Best Solver | Why |
|--------|-------------|-----|
| Non-stiff, fine timestep | RK4 | Already at machine precision |
| Mildly stiff, coarse timestep | Hybrid RK4+NN | Learns structured truncation error |
| Highly stiff | PINN | Bypasses stability constraints |

### Critical Findings

1. **ML methods only help when numerical error is learnable** - At machine precision, neural networks fit noise
2. **Hybrid corrections inherit base solver stability** - Cannot fix fundamental method inappropriateness
3. **PINNs excel where explicit methods break** - Physics constraints provide stability classical methods lack

## Academic Context

This work addresses a gap in the hybrid ODE solver literature: most papers study architectures in isolation without systematically answering which neural architecture is best for learning ODE solver corrections.

Our experiments reveal that the answer is regime-dependent, motivating future work on adaptive architecture selection.

## Future Work

- Extend benchmarking to additional architectures (CNNs, SIRENs, Neural ODEs, Transformers)
- Test on chaotic systems (Lorenz attractor, double pendulum)
- Develop adaptive solver that selects architecture based on detected stiffness
- Explore Fourier/Operator Networks for spectral methods
- Benchmark computational cost vs. accuracy tradeoffs

## Citation

If you use this code in your research, please cite:
```
@software{raghupathi2025hybrid,
  author = {Raghupathi, Vaishnavi},
  title = {Hybrid Neural–Numerical Error-Corrected ODE Solver},
  year = {2025},
  url = {https://github.com/Vaishnavi-Raghupathi/neural-ode-solver}
}
```

## Contributing

Contributions are welcome. Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Inspired by recent work in Universal Differential Equations and Physics-Informed Neural Networks
- Thanks to the PyTorch and SciPy communities for excellent scientific computing tools

## Contact

Vaishnavi R - vaishnaviraghupathi007@gmail.com

Project Link: https://github.com/Vaishnavi-Raghupathi/neural-ode-solver

---

Note: This is an undergraduate research project exploring the intersection of numerical methods and machine learning. Results are preliminary and intended for educational purposes.