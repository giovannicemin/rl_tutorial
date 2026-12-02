# Reinforcement Learning Tutorial
Author: Giovanni Cemin

Reinforcement learning tutorial for the 1st MLCQS Winter School for PhD and
Master students at the Max Planck Institute for the Science of Light, Erlangen
(30 November – 4 December 2026).

## Overview
- **Tuesday, Part I: introduction to RL.** You will implement REINFORCE and (parts of) PPO
  and use them to balance a single and a double inverted pendulum on a cart.
  - `1_environment`: the cart-pole environment, a random policy and a hand-written controller.
  - `2_reinforce`: REINFORCE from scratch (policy, reward-to-go, loss, training step); the baseline.
  - `3_ppo`: the double pole, where REINFORCE struggles; advantage estimation (GAE) and the clipped PPO loss.
- **Wednesday, Part II: RL for quantum control.** You will write quantum environments and train
  them with PPO.
  - `4_qubit_control`: prepare a qubit state with full and partial observations, delayed, sparse and
    measurement-based rewards, and noise with active feedback.
  - `5_continuous_two_qubits`: continuous control angles with a Gaussian policy, and a Bell state on two qubits.
  - `6_ground_state_circuits` (bonus, proof of concept): prepare the ground state of the Heisenberg chain with a
    quantum circuit built gate by gate by the agent, with the energy as the reward, with and without noise.

Each notebook is self-guided: a short recap of the theory, exercises marked 📝 with a check cell after each
one, hints you can expand, and optional ⭐ exercises for those who finish early.

## Prerequisites
- Basic knowledge of Python and NumPy.
- Basic knowledge of [JAX](https://docs.jax.dev/en/latest/index.html)
  (`jax.numpy`, `jax.grad`, `jax.jit`). Everything else is introduced in the notebooks.

---

## Setup

You can work **on your own computer** (recommended: faster, and your work is saved locally) or on
**Google Colab** (see [below](#running-on-google-colab)).

### 1. Get the code
```bash
git clone https://github.com/giovannicemin/rl_tutorial.git
cd rl_tutorial
```
(If you don't use git, download the ZIP from the repository page and unpack it.
We may push small fixes before the tutorial, so please run `git pull` on the morning
of the tutorial.)

### 2. Check your Python version
```bash
python3 --version        # Windows: python --version
```
You need **Python 3.11 or newer**. If you have it, follow **3a**. If not (or you
are unsure), follow **3b**, which installs a suitable Python for you without
touching your system.

### 3a. Python ≥ 3.11 available: use `venv`
From inside the `rl_tutorial` folder:

macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```
Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3b. No suitable Python: use `uv` (recommended) or conda
**uv** (a fast Python and package manager, see [installation](https://docs.astral.sh/uv/getting-started/installation/)):
```bash
uv venv --python 3.12
source .venv/bin/activate          # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
```
**conda / mamba**, if you already use it:
```bash
conda create -n rl_tutorial python=3.12
conda activate rl_tutorial
pip install -r requirements.txt
```

### 4. Check the installation
```bash
python check_setup.py
```
This trains a small agent for a few seconds. It must end with **`✅ READY`**.

### 5. Start Jupyter
Every time you work on the tutorial: open a terminal, go to the `rl_tutorial` folder,
activate the environment (`source .venv/bin/activate`, or `conda activate rl_tutorial`)
and run
```bash
jupyter lab
```
Then open the notebooks in the `notebooks/` folder.

### Troubleshooting
- **Intel (x86) Mac:** recent JAX versions are not available for this platform.
  Use `pip install -r requirements-intel-mac.txt` in step 3 (and Python 3.10–3.12).
- **`pip`/`python` not found, or packages "missing" although you installed them:**
  the environment is probably not activated. Activate it (step 5) and try again.
  Check with `which python` (Windows: `where python`): it should point into `.venv`.
- **Notebooks can't find `rl_tutorial` or `jax`, but `check_setup.py` works:**
  Jupyter is using a different Python. Inside the activated environment run
  `python -m ipykernel install --user --name rl_tutorial` and select the kernel
  "rl_tutorial" in Jupyter (*Kernel → Change Kernel*).
- **Windows, `Activate.ps1` cannot be loaded:** run
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once in PowerShell, or use
  the Command Prompt with `.venv\Scripts\activate.bat`.
- Still stuck? Send the full output of `python check_setup.py` to Giovanni Cemin
  before the tutorial.

---

## Running on Google Colab
You need a Google account. Click on a badge to open the notebook in Colab:

| notebook | |
|---|---|
| 1. The environment | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/giovannicemin/rl_tutorial/blob/main/notebooks/1_environment.ipynb) |
| 2. REINFORCE | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/giovannicemin/rl_tutorial/blob/main/notebooks/2_reinforce.ipynb) |
| 3. PPO | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/giovannicemin/rl_tutorial/blob/main/notebooks/3_ppo.ipynb) |
| 4. Qubit control | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/giovannicemin/rl_tutorial/blob/main/notebooks/4_qubit_control.ipynb) |
| 5. Continuous actions and two qubits | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/giovannicemin/rl_tutorial/blob/main/notebooks/5_continuous_two_qubits.ipynb) |
| 6. Ground states with quantum circuits | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/giovannicemin/rl_tutorial/blob/main/notebooks/6_ground_state_circuits.ipynb) |

To save your own copy: *File → Save a copy in Drive*. Otherwise your work is lost when you close the tab.

---

## Repository structure
```
notebooks/         the exercises (start here)
solutions/         the same notebooks with the solutions (published after the tutorial)
src/rl_tutorial/   tutorial code: environments, networks, rollout, REINFORCE, PPO, plotting
visual_elements/   figures used in the notebooks
check_setup.py     installation test
```
