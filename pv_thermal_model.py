"""
Coupled Dynamic Thermal-Electrical Model for a 330 W Monocrystalline PV Module
and 30-Day (4,320-sample) Diurnal Dataset Generator.
"""

import numpy as np
import pandas as pd


class PVThermalElectricalModel:
    """Transient thermal-electrical PV model with active back-surface water cooling."""

    def __init__(self):
        # Module & physical constants (Section 3.1)
        self.C_mod = 35800.0        # Effective thermal capacity (J/K) = 35.8 kJ/K
        self.alpha = 0.90           # Surface absorptivity
        self.A = 1.94               # Module surface area (m^2)
        self.epsilon = 0.88         # Surface emissivity
        self.sigma = 5.67e-8        # Stefan-Boltzmann constant (W/m^2*K^4)
        self.eta_ref = 0.17         # Reference electrical efficiency (17.0%)
        self.T_ref_C = 25.0         # Reference temperature (deg C)
        self.T_ref_K = 298.15       # Reference temperature (K)
        self.beta = 0.0040          # Temperature coefficient (0.40 %/deg C)
        self.P_stc = 330.0          # Rated power at STC (W)

        # Active water cooling parameters
        self.m_max = 0.05           # Max coolant mass flow rate (kg/s)
        self.c_w = 4186.0           # Specific heat capacity of water (J/kg*K)
        self.P_pump_max = 35.0      # Max hydraulic pump power (W)
        self.hx_eff = 0.35          # Back-surface heat exchanger effectiveness

    def efficiency(self, T_p_C: float) -> float:
        """Electrical efficiency as a function of panel temperature (Eq. 2)."""
        return self.eta_ref * (1.0 - self.beta * (T_p_C - self.T_ref_C))

    def cooling_power(self, action: float) -> float:
        """Parasitic hydraulic pumping power P_cooling(a_t) = P_pump_max * a_t^3."""
        return self.P_pump_max * (action ** 3)

    def step(
        self,
        T_p_C: float,
        G: float,
        T_a_C: float,
        V_w: float,
        action: float = 0.0,
        dt: float = 300.0,
        substeps: int = 10,
    ) -> tuple[float, float, float, float]:
        """
        Advance the transient thermal-electrical state by dt seconds (default 5 min)
        using sub-stepped Euler integration of Eq. (1).

        Returns:
            T_next_C: Updated panel temperature (deg C)
            P_pv: Electrical power output (W)
            eta: Electrical efficiency (fraction)
            P_cool: Parasitic cooling pump power (W)
        """
        T_p_K = T_p_C + 273.15
        T_a_K = T_a_C + 273.15
        T_w_in_K = T_a_K - 2.0  # Coolant inlet slightly below ambient

        h_tot = 5.7 + 3.8 * V_w
        m_dot = action * self.m_max
        dt_sub = dt / substeps

        for _ in range(substeps):
            eta = self.efficiency(T_p_K - 273.15)
            P_pv = eta * G * self.A

            q_rad_in = self.alpha * G * self.A
            q_conv = h_tot * self.A * (T_p_K - T_a_K)
            q_rad_out = self.epsilon * self.sigma * self.A * (T_p_K**4 - T_a_K**4)

            # Coolant heat removal: m_dot * c_w * (T_w,out - T_w,in)
            if m_dot > 0.0 and T_p_K > T_w_in_K:
                dT_water = self.hx_eff * (T_p_K - T_w_in_K)
                q_cool = m_dot * self.c_w * dT_water
            else:
                q_cool = 0.0

            dT_dt = (q_rad_in - P_pv - q_conv - q_rad_out - q_cool) / self.C_mod
            T_p_K += dT_dt * dt_sub

        T_next_C = T_p_K - 273.15
        eta_final = self.efficiency(T_next_C)
        P_pv_final = eta_final * G * self.A
        P_cool = self.cooling_power(action)
        return T_next_C, P_pv_final, eta_final, P_cool


def generate_30day_dataset(output_csv: str = "pv_30day_dataset.csv", seed: int = 42) -> pd.DataFrame:
    """
    Generate 30 simulated diurnal cycles (06:00-18:00, 5-min intervals = 4,320 samples)
    matching the composite climate ranges in Section 3.1 & Table 1A.
    """
    rng = np.random.default_rng(seed)
    model = PVThermalElectricalModel()

    days = 30
    steps_per_day = 144  # 12 hours * 12 samples/hour
    records = []

    for day in range(1, days + 1):
        # Daily weather scaling for composite climate variability
        cloud_factor = rng.uniform(0.75, 1.0)
        T_a_base = rng.uniform(22.5, 29.0)
        T_a_amp = rng.uniform(8.0, 13.8)
        V_w_base = rng.uniform(0.8, 2.5)
        RH_base = rng.uniform(40.0, 70.0)

        T_p = T_a_base + 1.5  # Initial morning panel temperature

        for step_idx in range(steps_per_day):
            hour = 6.0 + (step_idx * 5.0) / 60.0
            phase = (hour - 6.0) / 12.0  # 0.0 at 06:00 -> 1.0 at 18:00

            # Solar irradiance G in [120, 980] W/m^2
            G_clear = 120.0 + 860.0 * np.sin(np.pi * phase) ** 1.15
            G = np.clip(G_clear * cloud_factor + rng.normal(0.0, 18.0), 120.0, 980.0)

            # Ambient temperature T_a in [22.5, 42.8] deg C (peaks ~14:00)
            T_a = np.clip(
                T_a_base + T_a_amp * np.sin(np.pi * np.clip((hour - 6.5) / 13.5, 0.0, 1.0))
                + rng.normal(0.0, 0.3),
                22.5,
                42.8,
            )

            # Wind speed V_w in [0.5, 4.2] m/s
            V_w = np.clip(V_w_base + 0.8 * np.sin(np.pi * phase) + rng.normal(0.0, 0.4), 0.5, 4.2)

            # Relative humidity RH in [30, 80] %
            RH = np.clip(RH_base - 18.0 * np.sin(np.pi * phase) + rng.normal(0.0, 2.0), 30.0, 80.0)

            T_prev = T_p
            T_next, P_pv, eta, _ = model.step(T_prev, G, T_a, V_w, action=0.0)

            records.append(
                {
                    "day": day,
                    "hour": round(hour, 4),
                    "G_Wm2": round(float(G), 2),
                    "T_a_C": round(float(T_a), 2),
                    "V_w_ms": round(float(V_w), 2),
                    "RH_pct": round(float(RH), 2),
                    "T_p_prev_C": round(float(T_prev), 3),
                    "T_p_C": round(float(T_next), 3),
                    "P_pv_W": round(float(P_pv), 2),
                    "eta_pct": round(float(eta * 100.0), 3),
                }
            )
            T_p = T_next

    df = pd.DataFrame(records)
    df.to_csv(output_csv, index=False)
    print(f"Saved {len(df)} samples to {output_csv}")
    return df


if __name__ == "__main__":
    generate_30day_dataset()