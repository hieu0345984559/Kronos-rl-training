# KRATOS RL TRAINING

> **Autonomous Reinforcement Learning Framework for Algorithmic Trading Research and Policy Optimization**

[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Stable-Baselines3](https://img.shields.io/badge/RL-Stable--Baselines3-orange)](https://stable-baselines3.readthedocs.io/)
[![Gymnasium](https://img.shields.io/badge/Env-Gymnasium-brightgreen)](https://gymnasium.farama.org/)
[![Status](https://img.shields.io/badge/status-research%20%26%20development-yellow)](https://github.com/hieu0345984559/kratos-rl-training)

---

## 1. Project Overview

**Kratos RL Training** is an open-source, AI-driven quantitative research project focused on exploring the application of **Deep Reinforcement Learning (DRL)** in financial market environments.

Conventional algorithmic trading frameworks often depend on fixed, hand-crafted heuristics and rigid technical indicator rules. While these rules capture historical patterns under specific regimes, they frequently break down in volatile, non-stationary market conditions. 

Kratos RL Training addresses this challenge by framing trading as a **sequential decision-making problem** under uncertainty. Rather than hard-coding entry and exit triggers, the agent learns adaptive policies via continuous trial-and-error interactions inside simulated, realistic market environments.

---

## 2. Vision and Objectives

The primary objective of this repository is to establish a rigorous, reproducible research and training pipeline for market-making, position sizing, and directional trading agents.

### Core Objectives:
- **Autonomous Agent Development**: Design and train Deep Reinforcement Learning agents capable of discrete or continuous trade execution and dynamic portfolio rebalancing.
- **Data Engineering**: Ingest, normalize, and construct high-fidelity historical market feature stores across multiple timeframes and market regimes.
- **Simulation Environments**: Develop custom, modular trading environments compliant with the Farama Gymnasium standard, simulating realistic order execution, slippage, and fee dynamics.
- **Policy Optimization**: Implement state-of-the-art policy-gradient and actor-critic algorithms (such as PPO) with curriculum and multi-environment vectorization.
- **Risk-Aware Reward Design**: Formulate reward mechanisms that prioritize risk-adjusted returns (e.g., Sharpe, Sortino ratios, and drawdown penalties) over raw cumulative profit.
- **Validation & Stress Testing**: Evaluate agent robustness across unseen market regimes, out-of-sample datasets, and stress-period simulations.
- **Model Export**: Package and export validated neural network weights and preprocessing pipelines for production deployment into the separate **Kratos Trader** live-execution engine.

---

## 3. How Reinforcement Learning Works in Kratos

The trading problem is modeled as a **Partially Observable Markov Decision Process (POMDP)** where the agent interacts with the market environment across discrete timesteps $t$:

```
┌─────────────────────────────────────────────────────────────┐
│                     Market Environment                      │
│        (Simulated Exchange, Order Book, Historical Data)    │
└──────────────┬──────────────────────────────▲───────────────┘
               │                              │
  Observation  │ $S_t$               Action   │ $A_t$
  & Reward     │ $R_t$            (Buy/Sell/Hold)
               ▼                              │
┌─────────────────────────────────────────────┴───────────────┐
│                      RL Trading Agent                       │
│              (Policy Network $\pi_\theta(A_t | S_t)$)       │
└─────────────────────────────────────────────────────────────┘
```

1. **State Observation ($S_t$)**: At timestep $t$, the agent receives a feature vector containing historical market data (normalized OHLCV prices, technical indicators, rolling volatility metrics) alongside current internal portfolio states (open position size, unrealized PnL, cash ratio).
2. **Action Selection ($A_t$)**: The policy network $\pi_\theta(A_t | S_t)$ maps the current state to an action distribution. The agent selects an action:
   - *Discrete space*: `[HOLD, BUY / LONG, SELL / SHORT, CLOSE_POSITION]`
   - *Continuous space (Planned)*: Target position allocation percentage $[-1.0, 1.0]$.
3. **Environment Step & Execution**: The simulated environment calculates transaction costs, simulated spread, slippage, and updates portfolio value based on price change $\Delta P_{t+1}$.
4. **Reward Calculation ($R_t$)**: The environment computes a scalar reward signal penalizing volatility, excessive trading fees, and severe drawdowns while rewarding steady equity growth.
5. **Policy Update**: The agent stores transitions $(S_t, A_t, R_t, S_{t+1}, \text{Done})$ and iteratively updates network parameters $\theta$ to maximize the expected cumulative discounted return:
   $$\mathbb{E} \left[ \sum_{k=0}^{T} \gamma^k R_{t+k} \right]$$

---

## 4. System Architecture

The architecture decouples data ingestion, environment simulation, model training, and model export into specialized modules:

```mermaid
flowchart TD
    subgraph Data_Pipeline["Data Engineering Pipeline"]
        A[Market Data Ingestion\nCCXT / Exchange APIs] --> B[Data Cleaning & Normalization]
        B --> C[Feature Engineering\nTA & Volatility Features]
    end

    subgraph Simulation["Gymnasium Environment"]
        C --> D[Custom Trading Env\nFarama Gymnasium API]
        D --> E[Order Simulation & Fees]
        E --> F[Reward Function\nRisk-Adjusted PnL]
    end

    subgraph Agent_Training["Agent & Training Pipeline"]
        F --> G[RL Policy Network\nPPO / PyTorch]
        G --> H[Vectorized Training\nStable-Baselines3]
        H --> I[Hyperparameter Optimization\nOptuna]
        H --> J[Experiment Tracking\nTensorBoard]
    end

    subgraph Model_Validation["Validation & Export"]
        H --> K[Out-of-Sample Evaluation]
        K --> L[Risk & Metric Reports]
        L --> M[Exported Model Weights\nTorchScript / ONNX]
    end

    M -.-> N[Kratos Trader\nLive Execution Engine]
```

---

## 5. Technology Stack

| Category | Technology | Research Role / Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ | Core development language for rapid research and ML ecosystem compatibility |
| **Deep Learning** | PyTorch | Custom neural network architectures, custom feature extractors, and backprop |
| **RL Framework** | Stable-Baselines3 | Validated implementations of PPO, A2C, and Recurrent PPO (LSTM) |
| **Environment** | Gymnasium | Standardized API for custom reinforcement learning environments |
| **Market Data** | CCXT | Multi-exchange unified cryptocurrency market data ingestion |
| **Data Processing** | NumPy, Pandas | High-performance matrix operations and time-series manipulation |
| **Hyperparameter Tuning**| Optuna | Bayesian optimization for finding optimal network and learning hyperparameters |
| **Experiment Monitoring**| TensorBoard | Tracking loss functions, entropy, value loss, and rolling reward curves |
| **Export Formats** | PyTorch (`.pt`), ONNX | Interoperable serialization for integration with runtime execution services |

---

## 6. Training Pipeline

The planned training workflow follows a strict scientific research protocol:

1. **Dataset Partitioning**:
   - **Training Set (In-Sample)**: Historical periods used to optimize the agent's policy.
   - **Validation Set**: Intermittent validation during training to detect overfitting and trigger early stopping.
   - **Out-of-Sample (OOS) Test Set**: Strictly held-out market periods (e.g., distinct bull, bear, and consolidation regimes) to assess generalization.
2. **Vectorized Training**:
   - Utilize multi-process vectorized environments (`DummyVecEnv` / `SubprocVecEnv`) to parallelize experience collection across multiple time slices.
3. **Hyperparameter Tuning**:
   - Automated exploration of critical hyperparameters: learning rate schedules, clip ranges ($\epsilon$), entropy coefficients (exploration-exploitation trade-off), and GAE parameter ($\lambda$).
4. **Monitoring**:
   - Continuous logging of episode length, value loss, policy gradient loss, explained variance, and rolling episodic reward.

---

## 7. Evaluation and Risk Management

Evaluating financial RL policies requires metrics far beyond standard cumulative rewards:

- **Sharpe Ratio & Sortino Ratio**: Measuring returns generated per unit of total risk and downside risk.
- **Maximum Drawdown (MDD)**: Measuring the largest peak-to-trough decline during the evaluation horizon.
- **Calmar Ratio**: Ratio of annualized return to maximum drawdown.
- **Profit Factor & Win Rate**: Total gross profit divided by total gross loss across simulated trades.
- **Turnover & Fee Attribution**: Quantifying the impact of slippage and trading fees to ensure strategies are not penalized into non-viability.
- **Regime Stress Testing**: Evaluating trained policies against synthetic scenarios and high-volatility flash events.

---

## 8. Relationship with Kratos Trader

**Kratos RL Training** is the dedicated research and modeling component of the broader **Kratos Trading Ecosystem**:

```
┌─────────────────────────────────┐           ┌─────────────────────────────────┐
│       Kratos RL Training        │           │          Kratos Trader          │
│       (This Repository)         │           │       (Separate Project)        │
├─────────────────────────────────┤           ├─────────────────────────────────┤
│ • Historical Data Ingestion     │           │ • Real-time WebSocket Feeds     │
│ • Custom Gymnasium Environments │  Export   │ • Live Portfolio Management     │
│ • Policy Optimization (PPO)     │ ────────> │ • Direct Exchange Execution     │
│ • Risk-Reward Shaping           │ (Weights) │ • Hardware / API Key Security   │
│ • Out-of-Sample Backtesting     │           │ • Operational Safety Limits     │
└─────────────────────────────────┘           └─────────────────────────────────┘
```

- **Kratos RL Training (Research & Modeling)**: Focuses on offline model exploration, training runs, environment fidelity, reward experimentation, and model validation.
- **Kratos Trader (Live Execution)**: A dedicated system designed to load verified model weights, listen to live exchange feeds, manage order lifecycle, and enforce strict hardware-level risk management.

---

## 9. Current Development Status & Roadmap

> [!NOTE]
> This project is currently in the **active foundation and architecture design phase**. Features listed as planned represent the ongoing research roadmap.

- [x] Initial repository structure and workspace configuration
- [x] Baseline dependency specification and environment configuration
- [x] `.gitignore` optimization for ML checkpoints, logs, and sensitive configurations
- [ ] CCXT-based historical OHLCV data pipeline
- [ ] Farama Gymnasium compliant market environment implementation
- [ ] Baseline PPO policy configuration via Stable-Baselines3
- [ ] TensorBoard experiment logging integration
- [ ] Risk-adjusted reward function benchmarks (Sharpe / Drawdown penalty)
- [ ] Automated backtesting and out-of-sample evaluation harness
- [ ] ONNX / TorchScript model export pipeline
- [ ] Integration interface with Kratos Trader

---

## 10. Project Structure

```text
kratos-rl-training/
├── ai/
│   ├── checkpoints/         # Model weights & training artifacts (git-ignored)
│   ├── kronos_model.py      # Neural network architectures & feature extractors
│   ├── predictor.py         # Inference and policy evaluation wrappers
│   ├── strategy.py          # Action mapping and policy interfaces
│   └── trainer.py           # RL training loops and vectorized runner
├── app/
│   └── dashboard.py         # Visualization utilities and performance tracking
├── charts/
│   ├── candlestick.py       # Financial plotting helpers
│   ├── indicators.py        # Technical indicator calculations
│   └── visualization.py     # Training curve and evaluation plots
├── data/
│   ├── storage/             # Cached market data and datasets (git-ignored)
│   ├── binance_client.py    # Market data fetcher (planned CCXT integration)
│   ├── data_loader.py       # Dataset loading and batch generators
│   └── preprocessing.py     # Feature scaling and normalization
├── history/
│   ├── database.py          # Local experiment and metadata storage
│   ├── reports.py           # Backtest and metric reporting
│   └── trade_repository.py  # Simulated trade record management
├── trading/
│   ├── backtest.py          # Out-of-sample backtesting engine
│   ├── paper_trader.py      # Dry-run execution simulator
│   ├── portfolio.py         # Virtual balance, cash, and asset accounting
│   └── risk_manager.py      # Position limits and drawdown guardrails
├── .env.example             # Template for environment variables and API keys
├── .gitignore               # Comprehensive Git ignore rules for ML/Python
├── config.yaml              # Hyperparameters and environment configuration
├── main.py                  # Entry point for training and evaluation tasks
├── README.md                # Project documentation
└── requirements.txt         # Core dependencies
```

---

## 11. Getting Started

### Prerequisites
- Python 3.10 or higher
- Git
- NVIDIA GPU with CUDA support (recommended for accelerated training)

### Installation
```bash
# Clone the repository
git clone https://github.com/hieu0345984559/kratos-rl-training.git
cd kratos-rl-training

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 12. Disclaimer

> [!WARNING]
> **Strictly for Academic and Research Purposes Only.**
>
> 1. **No Financial Advice**: This project is developed solely as an educational, algorithmic, and machine learning research effort. Nothing in this repository constitutes financial, investment, legal, or trading advice.
> 2. **No Profit Guarantees**: Financial markets are non-stationary, stochastic, and inherently unpredictable. Reinforcement Learning models are prone to overfitting and survivorship bias. **Past simulated performance does not guarantee future results.**
> 3. **Risk of Capital Loss**: Algorithmic trading carries substantial financial risk. The authors and contributors accept no liability for financial losses incurred through the direct or indirect use of this software.
> 4. **Not a Live Execution Engine**: This repository is designed exclusively for offline training and simulation. Do not connect untrusted or unvalidated experimental models to live trading accounts with real capital.
