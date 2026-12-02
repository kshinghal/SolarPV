# AI-Driven Predictive Thermal Optimization of Solar Photovoltaic Modules Using Adaptive Intelligent Control

Official simulation code and dataset repository for the manuscript:

> **Artificial Intelligence-Driven Predictive Thermal Optimization of Solar Photovoltaic Modules Using Adaptive Intelligent Control**  
> Kshitij Shinghal¹, Amit Saxena¹*, Rajul Misra², Vikas Kumar³, Rohit Garg⁴  
> *¹Dept. of Electronics & Communication Engg., ²Dept. of Electrical Engg., ³Dept. of Computer Science & Engg., ⁴Dept. of Mechanical Engg., Moradabad Institute of Technology, Moradabad, U.P., India*  
> *Journal of Thermal Engineering*, 2026.

---

## Overview

Elevated operating temperatures degrade the electrical conversion efficiency of crystalline silicon photovoltaic (PV) modules, while static or reactive active cooling systems often suffer from parasitic pumping losses and thermal inertia lag. This repository implements a foresight-driven **ANN–DQN predictive thermal optimization framework**:

1. **Coupled Transient Thermal–Electrical Model (`pv_thermal_model.py`):** Simulates a 330 W monocrystalline PV module ($A = 1.94\text{ m}^2$, $\eta_{\text{ref}} = 17.0\%$, $\beta = -0.40\%/^\circ\text{C}$, $C_{\text{mod}} = 35.8\text{ kJ/K}$) with back-surface hydronic cooling ($P_{\text{pump,max}} = 35\text{ W}$) and generates the 30-day (4,320-sample) composite climate dataset.
2. **ANN Predictive Thermal Estimator (`train_ann.py`):** A feed-forward multilayer perceptron (`5 -> 16 -> 8 -> 1`, ReLU hidden activations, linear output, Adam optimizer, L2 regularization, early stopping) predicting 5-minute ahead module temperature.
3. **DQN Adaptive Cooling Controller (`train_dqn.py`):** A Deep Q-Network (`64 -> 32`, experience replay buffer of $10^4$, target network sync every 200 steps) selecting discrete pumping levels $a_t \in \{0.0, 0.25, 0.50, 0.75, 1.0\}$ to maximize net electrical energy yield while suppressing thermal stress.

---

## Repository Structure

```text
pv-ai-thermal-optimization/
├── README.md                    # Project documentation
├── requirements.txt             # Python dependencies
├── pv_thermal_model.py          # Coupled thermal–electrical model & 30-day dataset generator
├── train_ann.py                 # ANN temperature predictor training & evaluation (Table 1A & 1B)
├── train_dqn.py                 # DQN adaptive cooling controller & baseline comparison
└── pv_30day_dataset.csv         # Generated 4,320-sample diurnal dataset (created by pv_thermal_model.py)
```

---

## Installation

Python 3.9 or higher is recommended. Install the required packages using:

```bash
pip install -r requirements.txt
```

---

## Usage

Run the scripts sequentially to generate the dataset, train the predictive ANN model, and train/evaluate the DQN cooling controller:

```bash
# 1. Generate the 30-day (4,320-sample) simulated diurnal dataset
python pv_thermal_model.py

# 2. Train and evaluate the 5-16-8-1 ANN thermal predictor (70/15/15 split)
python train_ann.py

# 3. Train the 64-32 DQN controller and compare against the uncooled baseline
python train_dqn.py
```

---

## Dataset Description (`pv_30day_dataset.csv`)

The generated dataset contains **4,320 continuous 5-minute samples** spanning **30 diurnal cycles (06:00–18:00)** under composite climate variations ($G \in [120, 980]\text{ W/m}^2$, $T_a \in [22.5, 42.8]^\circ\text{C}$, $V_w \in [0.5, 4.2]\text{ m/s}$, $\text{RH} \in [30, 80]\%$).

| Column | Unit | Description |
| :--- | :---: | :--- |
| `day` | — | Simulated day index (`1` to `30`) |
| `hour` | h | Time of day (`6.0` to `17.9167` in 5-min steps) |
| `G_Wm2` | W/m² | Incident solar irradiance |
| `T_a_C` | °C | Ambient air temperature |
| `V_w_ms` | m/s | Ambient wind speed |
| `RH_pct` | % | Relative humidity |
| `T_p_prev_C` | °C | Previous time-step PV module temperature |
| `T_p_C` | °C | Current PV module temperature (prediction target) |
| `P_pv_W` | W | Instantaneous PV electrical power output |
| `eta_pct` | % | Instantaneous electrical conversion efficiency |

---

## Citation

If you use this code or dataset in your research, please cite:

```bibtex
@article{shinghal2026ai_pv_thermal,
  title   = {Artificial Intelligence-Driven Predictive Thermal Optimization of Solar Photovoltaic Modules Using Adaptive Intelligent Control},
  author  = {Shinghal, Kshitij and Saxena, Amit and Misra, Rajul and Kumar, Vikas and Garg, Rohit},
  journal = {Journal of Thermal Engineering},
  year    = {2026},
  volume  = {12},
  number  = {6}
}
```

---

## License

This project is released under the MIT License.