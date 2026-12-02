"""
Deep Q-Network (64 -> 32) Adaptive PV Cooling Controller
Integrating 5-Minute Ahead ANN Thermal Forecasting (Section 5).
"""

import random
from collections import deque

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pv_thermal_model import PVThermalElectricalModel
from train_ann import ThermalANN

ACTIONS = [0.0, 0.25, 0.50, 0.75, 1.0]


class QNetwork(nn.Module):
    def __init__(self, state_dim: int = 7, action_dim: int = 5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, action_dim),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, transition):
        self.buffer.append(transition)

    def sample(self, batch_size: int = 32):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, s_next, done = zip(*batch)
        return (
            torch.tensor(np.array(s), dtype=torch.float32),
            torch.tensor(a, dtype=torch.long).unsqueeze(1),
            torch.tensor(r, dtype=torch.float32).unsqueeze(1),
            torch.tensor(np.array(s_next), dtype=torch.float32),
            torch.tensor(done, dtype=torch.float32).unsqueeze(1),
        )

    def __len__(self):
        return len(self.buffer)


def build_state(T_p, T_p_pred, G, T_a, V_w, P_pv, P_cool) -> np.ndarray:
    """Normalized 7-element state vector (Eq. 6)."""
    return np.array(
        [
            T_p / 80.0,
            T_p_pred / 80.0,
            G / 1000.0,
            T_a / 50.0,
            V_w / 5.0,
            P_pv / 330.0,
            P_cool / 35.0,
        ],
        dtype=np.float32,
    )


def compute_reward(P_pv: float, P_cool: float, T_p_C: float, w_T: float = 0.15) -> float:
    """Non-dimensionalized energy-aware reward function (Eq. 8)."""
    P_stc = 330.0
    T_ref_K = 298.15
    T_p_K = T_p_C + 273.15
    net_power_term = (P_pv - P_cool) / P_stc
    thermal_penalty = w_T * ((T_p_K - T_ref_K) / T_ref_K) ** 2
    return float(net_power_term - thermal_penalty)


def train_and_evaluate(csv_path: str = "pv_30day_dataset.csv", episodes: int = 120, seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    df = pd.read_csv(csv_path)
    pv_model = PVThermalElectricalModel()

    # Load pre-trained ANN predictor
    ann = ThermalANN()
    ann.load_state_dict(torch.load("thermal_ann.pt", weights_only=True))
    ann.eval()
    scaler = joblib.load("ann_scaler.joblib")

    def predict_next_temp(G, T_a, V_w, RH, T_p_curr) -> float:
        x = scaler.transform([[G, T_a, V_w, RH, T_p_curr]])
        with torch.no_grad():
            return float(ann(torch.tensor(x, dtype=torch.float32)).item())

    online_net = QNetwork()
    target_net = QNetwork()
    target_net.load_state_dict(online_net.state_dict())

    optimizer = torch.optim.Adam(online_net.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    replay = ReplayBuffer(capacity=10000)

    gamma = 0.95
    batch_size = 32
    sync_steps = 200
    global_step = 0
    eps = 1.0
    eps_min = 0.05
    eps_decay = 0.96

    days = df["day"].unique()

    # Training loop
    for ep in range(1, episodes + 1):
        day_df = df[df["day"] == rng_choice(days)].reset_index(drop=True)
        T_p = float(day_df.loc[0, "T_p_prev_C"])
        P_pv = float(day_df.loc[0, "P_pv_W"])
        P_cool = 0.0

        for idx in range(len(day_df)):
            row = day_df.loc[idx]
            T_pred = predict_next_temp(row["G_Wm2"], row["T_a_C"], row["V_w_ms"], row["RH_pct"], T_p)
            state = build_state(T_p, T_pred, row["G_Wm2"], row["T_a_C"], row["V_w_ms"], P_pv, P_cool)

            if random.random() < eps:
                a_idx = random.randrange(len(ACTIONS))
            else:
                with torch.no_grad():
                    a_idx = int(online_net(torch.tensor(state)).argmax().item())

            action = ACTIONS[a_idx]
            T_next, P_pv_next, _, P_cool_next = pv_model.step(
                T_p, row["G_Wm2"], row["T_a_C"], row["V_w_ms"], action=action
            )
            reward = compute_reward(P_pv_next, P_cool_next, T_next, w_T=0.15)
            done = idx == len(day_df) - 1

            next_row = day_df.loc[min(idx + 1, len(day_df) - 1)]
            T_pred_next = predict_next_temp(
                next_row["G_Wm2"], next_row["T_a_C"], next_row["V_w_ms"], next_row["RH_pct"], T_next
            )
            next_state = build_state(
                T_next, T_pred_next, next_row["G_Wm2"], next_row["T_a_C"], next_row["V_w_ms"], P_pv_next, P_cool_next
            )

            replay.push((state, a_idx, reward, next_state, float(done)))
            T_p, P_pv, P_cool = T_next, P_pv_next, P_cool_next
            global_step += 1

            if len(replay) >= batch_size:
                s_b, a_b, r_b, sn_b, d_b = replay.sample(batch_size)
                q_vals = online_net(s_b).gather(1, a_b)
                with torch.no_grad():
                    max_next_q = target_net(sn_b).max(1, keepdim=True)[0]
                    target_q = r_b + gamma * max_next_q * (1.0 - d_b)
                loss = criterion(q_vals, target_q)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            if global_step % sync_steps == 0:
                target_net.load_state_dict(online_net.state_dict())

        eps = max(eps_min, eps * eps_decay)

    torch.save(online_net.state_dict(), "dqn_cooling_controller.pt")
    print("Training complete. Saved dqn_cooling_controller.pt")

    # Evaluation on a representative peak summer day (08:00-17:00)
    eval_day = df[(df["day"] == 30) & (df["hour"] >= 8.0) & (df["hour"] <= 17.0)].reset_index(drop=True)
    T_base = float(eval_day.loc[0, "T_p_prev_C"])
    T_ai = T_base
    P_pv_ai, P_cool_ai = float(eval_day.loc[0, "P_pv_W"]), 0.0

    base_T, ai_T, base_eta, ai_eta = [], [], [], []
    E_base_kWh, E_ai_gross_kWh, E_cool_kWh = 0.0, 0.0, 0.0
    dt_hr = 5.0 / 60.0

    for idx in range(len(eval_day)):
        row = eval_day.loc[idx]
        # Uncooled baseline
        T_base, P_b, eta_b, _ = pv_model.step(T_base, row["G_Wm2"], row["T_a_C"], row["V_w_ms"], action=0.0)
        base_T.append(T_base)
        base_eta.append(eta_b * 100.0)
        E_base_kWh += (P_b * dt_hr) / 1000.0

        # AI-RL controller
        T_pred = predict_next_temp(row["G_Wm2"], row["T_a_C"], row["V_w_ms"], row["RH_pct"], T_ai)
        state = build_state(T_ai, T_pred, row["G_Wm2"], row["T_a_C"], row["V_w_ms"], P_pv_ai, P_cool_ai)
        with torch.no_grad():
            a_idx = int(online_net(torch.tensor(state)).argmax().item())
        T_ai, P_pv_ai, eta_ai, P_cool_ai = pv_model.step(
            T_ai, row["G_Wm2"], row["T_a_C"], row["V_w_ms"], action=ACTIONS[a_idx]
        )
        ai_T.append(T_ai)
        ai_eta.append(eta_ai * 100.0)
        E_ai_gross_kWh += (P_pv_ai * dt_hr) / 1000.0
        E_cool_kWh += (P_cool_ai * dt_hr) / 1000.0

    E_ai_net_kWh = E_ai_gross_kWh - E_cool_kWh
    rel_eta_gain = ((np.mean(ai_eta) - np.mean(base_eta)) / np.mean(base_eta)) * 100.0
    net_energy_gain = ((E_ai_net_kWh - E_base_kWh) / E_base_kWh) * 100.0

    print("\n--- Evaluation Summary (08:00-17:00) ---")
    print(f"Peak Temp (C)        | Baseline: {np.max(base_T):.2f} | AI-RL: {np.max(ai_T):.2f}")
    print(f"Avg Temp (C)         | Baseline: {np.mean(base_T):.2f} | AI-RL: {np.mean(ai_T):.2f}")
    print(f"Avg Efficiency (%)   | Baseline: {np.mean(base_eta):.2f} | AI-RL: {np.mean(ai_eta):.2f} (Rel: +{rel_eta_gain:.2f}%)")
    print(f"Gross Energy (kWh)   | Baseline: {E_base_kWh:.3f} | AI-RL: {E_ai_gross_kWh:.3f}")
    print(f"Parasitic Pump (kWh) | Baseline: 0.000 | AI-RL: {E_cool_kWh:.3f}")
    print(f"Net Energy (kWh)     | Baseline: {E_base_kWh:.3f} | AI-RL: {E_ai_net_kWh:.3f} (Gain: +{net_energy_gain:.2f}%)")


def rng_choice(arr):
    return arr[random.randrange(len(arr))]


if __name__ == "__main__":
    train_and_evaluate()