"""First-principles Dynamic MESH Simulator calibrated to Columna 4 (Columna 4.pdf).

Design basis from Columna 4.pdf (Pages 1, 2, 4-8, 12):
- Vessel: Stainless Steel A-240 T-304, Diameter = 20 in (0.508 m), Height = 55 ft (16.76 m)
- Packed sections: 3 beds (5.60 m stripping + 6.10 m + 6.10 m rectifying)
- Operating pressure: 1.35 psig (~1.106 bar abs); Design pressure: 100 psi
- Design throughput: 38,100 kg/day (1,587.5 kg/hr = 3,500 lb/hr)
- Binary design basis: 30 wt% Methanol / 70 wt% Water feed (preheated to 71.1 C)
  -> Distillate: 80 wt% Methanol / 20 wt% Water (~77.8 C dome, R = 1.0)
  -> Bottoms:    2 wt% Methanol / 98 wt% Water (~105.6 C bottoms, 200 C thermal oil reboiler)
- Optional ternary mode: Acetone / Methanol / Water (matching sytheticData/mesh and simulation.ipynb)

Includes:
- Antoine VLE with Wilson-like non-ideal activity correction for Methanol-Water
- Dynamic stage-by-stage component material balances (ODEs) + quasi-steady vapor hydraulics
- Receiver tank & bottoms sump level dynamics (mapping directly to JSN-SR04T ultrasonic sensor)
- Configurable "real-plant mismatch" parameters (packing fouling, ambient heat loss, feed swings)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

ChemicalSystem = Literal["methanol_water", "acetone_methanol_water"]

# Antoine constants: log10(P_mmHg) = A - B / (T_C + C)  (NIST / Poling-Prausnitz)
ANTOINE_MMHG: dict[str, tuple[float, float, float]] = {
    "acetone": (7.11714, 1210.595, 229.664),
    "methanol": (8.08097, 1582.271, 239.726),
    "water": (8.07131, 1730.630, 233.426),
}

MOLAR_MASS_G_MOL: dict[str, float] = {
    "acetone": 58.08,
    "methanol": 32.04,
    "water": 18.015,
}

# Approximate latent heat of vaporization (kJ/kmol) near normal boiling point
LATENT_HEAT_KJ_KMOL: dict[str, float] = {
    "acetone": 29100.0,
    "methanol": 35210.0,
    "water": 40650.0,
}

# Margules 1-parameter non-ideality for MeOH-Water (captures slight positive deviation from Raoult)
MARGULES_A_MEOH_WATER = 0.62


def psat_bar(component: str, temp_c: np.ndarray | float) -> np.ndarray:
    """Saturation vapor pressure in bar via Antoine equation."""
    a, b, c = ANTOINE_MMHG[component]
    p_mmhg = np.power(10.0, a - b / (np.asarray(temp_c, dtype=np.float64) + c))
    return p_mmhg / 750.061683


def activity_coeffs(components: tuple[str, ...], x: np.ndarray) -> np.ndarray:
    """Compute liquid activity coefficients gamma_i (shape: (..., n_comp))."""
    if components == ("methanol", "water"):
        x_m = np.clip(x[..., 0], 1e-6, 1.0 - 1e-6)
        x_w = 1.0 - x_m
        g_m = np.exp(MARGULES_A_MEOH_WATER * (x_w ** 2))
        g_w = np.exp(MARGULES_A_MEOH_WATER * (x_m ** 2))
        return np.stack([g_m, g_w], axis=-1)
    # Ternary acetone-methanol-water: mild positive deviation for organics in water
    x_w = np.clip(x[..., -1:], 1e-6, 1.0 - 1e-6)
    g = np.ones_like(x)
    g[..., :-1] = np.exp(0.45 * (x_w ** 2))
    g[..., -1:] = np.exp(0.35 * ((1.0 - x_w) ** 2))
    return g


def bubble_point_vle(
    components: tuple[str, ...],
    x: np.ndarray,
    pressure_bar: float | np.ndarray,
    t_init_c: np.ndarray | None = None,
    n_iter: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Newton-Raphson bubble-point temperature T (degC) and equilibrium vapor y.

    Args:
        components: ordered tuple of component names
        x: liquid mole fractions, shape (..., n_comp)
        pressure_bar: stage pressure in bar (scalar or broadcastable to x[..., 0])
        t_init_c: optional warm-start temperatures in degC

    Returns:
        T_c: bubble-point temperature (degC), shape x.shape[:-1]
        y: equilibrium vapor mole fractions, shape x.shape
    """
    x_safe = np.clip(x, 1e-8, 1.0)
    x_safe = x_safe / np.sum(x_safe, axis=-1, keepdims=True)
    gamma = activity_coeffs(components, x_safe)

    if t_init_c is None:
        t_boil = np.array(
            [{"acetone": 56.0, "methanol": 64.7, "water": 100.0}[c] for c in components],
            dtype=np.float64,
        )
        t_c = np.sum(x_safe * t_boil, axis=-1)
    else:
        t_c = np.array(t_init_c, dtype=np.float64, copy=True)

    p_bar = np.asarray(pressure_bar, dtype=np.float64)
    ln10 = np.log(10.0)

    for _ in range(n_iter):
        f_val = np.zeros_like(t_c)
        df_val = np.zeros_like(t_c)
        for idx, comp in enumerate(components):
            _, b, c = ANTOINE_MMHG[comp]
            p_sat = psat_bar(comp, t_c)
            term = x_safe[..., idx] * gamma[..., idx] * p_sat
            f_val += term
            df_val += term * (ln10 * b / ((t_c + c) ** 2))
        f_val -= p_bar
        step = np.clip(f_val / np.maximum(df_val, 1e-8), -15.0, 15.0)
        t_c = np.clip(t_c - step, 30.0, 145.0)

    p_sats = np.stack([psat_bar(c, t_c) for c in components], axis=-1)
    y = x_safe * gamma * p_sats / p_bar[..., None]
    y = np.clip(y, 0.0, 1.0)
    y = y / np.maximum(np.sum(y, axis=-1, keepdims=True), 1e-12)
    return t_c, y


def mole_to_mass_frac(components: tuple[str, ...], mole_frac: np.ndarray) -> np.ndarray:
    mw = np.array([MOLAR_MASS_G_MOL[c] for c in components], dtype=np.float64)
    mass = mole_frac * mw
    return mass / np.maximum(np.sum(mass, axis=-1, keepdims=True), 1e-12)


def mass_to_mole_frac(components: tuple[str, ...], mass_frac: np.ndarray) -> np.ndarray:
    mw = np.array([MOLAR_MASS_G_MOL[c] for c in components], dtype=np.float64)
    moles = mass_frac / mw
    return moles / np.maximum(np.sum(moles, axis=-1, keepdims=True), 1e-12)


@dataclass(frozen=True)
class Columna4Spec:
    """Physical design parameters from Columna 4.pdf + optional plant-mismatch knobs."""

    system: ChemicalSystem = "methanol_water"
    n_stages: int = 12              # 0=condenser/drum, 1..10=packed column zones, 11=reboiler/sump
    feed_stage: int = 7             # stripping/rectifying split matching 5.6m / 12.2m packed beds
    diameter_m: float = 0.508       # 20 in
    height_m: float = 16.76         # 55 ft
    pressure_psig: float = 1.35     # operating dome pressure (psig)
    ambient_bar: float = 1.01325    # 1 atm
    dp_column_bar: float = 0.045    # packed bed pressure drop top-to-bottom (bar)
    murphree_eff: float = 0.72      # nominal packing stage efficiency (calibrated to 80%/2% PDF spec)
    heat_loss_kw: float = 8.0       # nominal insulated column heat loss (kW)
    stage_holdup_kmol: float = 0.85 # liquid holdup per packed zone (kmol)
    drum_holdup_kmol: float = 4.5   # overhead reflux/receiver drum holdup (kmol)
    sump_holdup_kmol: float = 6.0   # bottoms reboiler sump holdup (kmol)
    nom_feed_kghr: float = 1587.5   # 38,100 kg/day = 1,587.5 kg/hr
    nom_reflux_ratio: float = 1.0   # Stream 5 / Stream 6 = 1,256 / 1,256 lb/hr
    nom_reboiler_kw: float = 475.0  # thermal-oil (200 C) reboiler duty for 2,512 lb/hr vapor (~41 kmol/hr)

    @property
    def components(self) -> tuple[str, ...]:
        if self.system == "methanol_water":
            return ("methanol", "water")
        return ("acetone", "methanol", "water")

    @property
    def pressure_bar_top(self) -> float:
        return self.ambient_bar + self.pressure_psig * 0.0689476


class Columna4MESHSimulator:
    """Dynamic stage-by-stage MESH ODE simulator for Columna 4.

    Produces synchronized ESP32-measurable channels AND unmeasured internal states
    (distillate purity x_D, bottoms solvent loss x_B, 10-zone axial temperature profile).
    """

    def __init__(self, spec: Columna4Spec | None = None) -> None:
        self.spec = spec or Columna4Spec()
        self.components = self.spec.components
        self.n_comp = len(self.components)
        self.n_stages = self.spec.n_stages

        # Linear pressure profile from dome (stage 0) to reboiler sump (stage N-1)
        self.stage_pressures_bar = np.linspace(
            self.spec.pressure_bar_top,
            self.spec.pressure_bar_top + self.spec.dp_column_bar,
            self.n_stages,
        )
        self.holdups_kmol = np.full(self.n_stages, self.spec.stage_holdup_kmol, dtype=np.float64)
        self.holdups_kmol[0] = self.spec.drum_holdup_kmol
        self.holdups_kmol[-1] = self.spec.sump_holdup_kmol

        # Nominal feed composition in mole fraction
        if self.spec.system == "methanol_water":
            self.nom_z_mass = np.array([0.30, 0.70], dtype=np.float64)
        else:
            self.nom_z_mass = np.array([0.12, 0.23, 0.65], dtype=np.float64)
        self.nom_z_mol = mass_to_mole_frac(self.components, self.nom_z_mass)

        self._t_cache: np.ndarray | None = None

    def _mean_molar_mass(self, z_mol: np.ndarray) -> float:
        mw = np.array([MOLAR_MASS_G_MOL[c] for c in self.components], dtype=np.float64)
        return float(np.dot(z_mol, mw))

    def _mean_latent_heat(self, x_bottom: np.ndarray) -> float:
        lam = np.array([LATENT_HEAT_KJ_KMOL[c] for c in self.components], dtype=np.float64)
        return float(np.dot(x_bottom, lam))

    def rhs(
        self,
        x_state: np.ndarray,
        feed_kghr: float,
        z_feed_mol: np.ndarray,
        reboiler_kw: float,
        reflux_ratio: float,
        pressure_psig: float,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Compute dx/dt (1/s) from MESH material + energy + VLE equations."""
        s = self.spec
        n = self.n_stages
        x = np.clip(x_state.reshape(n, self.n_comp), 1e-7, 1.0)
        x = x / np.sum(x, axis=-1, keepdims=True)

        p_top_bar = s.ambient_bar + pressure_psig * 0.0689476
        p_profile = np.linspace(p_top_bar, p_top_bar + s.dp_column_bar, n)

        # Equilibrium (E) + Murphree packing efficiency
        t_profile, y_eq = bubble_point_vle(self.components, x, p_profile, t_init_c=self._t_cache)
        self._t_cache = t_profile

        y_actual = y_eq.copy()
        eff = float(np.clip(s.murphree_eff, 0.25, 1.0))
        # Murphree efficiency blends vapor leaving stage k with vapor entering from k+1
        for k in range(n - 2, 0, -1):
            y_actual[k] = y_actual[k + 1] + eff * (y_eq[k] - y_actual[k + 1])
        y_actual = np.clip(y_actual, 0.0, 1.0)
        y_actual /= np.maximum(np.sum(y_actual, axis=-1, keepdims=True), 1e-12)

        # Feed molar flow (kmol/s)
        mw_f = self._mean_molar_mass(z_feed_mol)
        F_kmol_s = max(feed_kghr, 100.0) / (mw_f * 3600.0)

        # Heat balance (H) -> vapor boilup V (kmol/s) from net reboiler duty
        net_q_kw = max(reboiler_kw - s.heat_loss_kw, 50.0)
        lam_b = self._mean_latent_heat(x[-1])
        V_boil = net_q_kw / lam_b  # kmol/s (since kW = kJ/s and lam_b = kJ/kmol)

        # Constant molar overflow (quasi-steady vapor hydraulics) with reflux split
        R = max(reflux_ratio, 0.1)
        D_kmol_s = V_boil / (1.0 + R)
        L_rect = R * D_kmol_s
        L_strip = L_rect + F_kmol_s
        B_kmol_s = max(L_strip - V_boil, 0.05 * F_kmol_s)

        # Component Material Balances (M): d(x_{k,i})/dt
        dxdt = np.zeros_like(x)

        # Stage 0: Total condenser + overhead reflux drum
        # Vapor V_boil arrives from stage 1; liquid (L_rect + D) leaves at x[0]
        dxdt[0] = (V_boil * y_actual[1] - (L_rect + D_kmol_s) * x[0]) / self.holdups_kmol[0]

        # Packed column zones 1 .. N-2
        for k in range(1, n - 1):
            L_in = L_rect if k <= s.feed_stage else L_strip
            L_out = L_rect if k < s.feed_stage else L_strip
            feed_term = F_kmol_s * z_feed_mol if k == s.feed_stage else 0.0
            dxdt[k] = (
                L_in * x[k - 1]
                + V_boil * y_actual[k + 1]
                + feed_term
                - L_out * x[k]
                - V_boil * y_actual[k]
            ) / self.holdups_kmol[k]

        # Stage N-1: Reboiler + bottoms sump
        dxdt[-1] = (L_strip * x[-2] - V_boil * y_actual[-1] - B_kmol_s * x[-1]) / self.holdups_kmol[-1]

        # Distillate & bottoms mass fractions
        x_d_mass = mole_to_mass_frac(self.components, x[0])
        x_b_mass = mole_to_mass_frac(self.components, x[-1])

        aux = {
            "T_top_c": float(t_profile[0]),         # Overhead dome PT100 (PDF: 77.8 C)
            "T_mid_c": float(t_profile[s.feed_stage]),
            "T_bottom_c": float(t_profile[-1]),     # Reboiler / bottoms PT100 (PDF: 105.6 C)
            "x_D_light_wt": float(np.sum(x_d_mass[:-1])),   # Total organic purity (wt frac)
            "x_B_light_wt": float(np.sum(x_b_mass[:-1])),   # Bottoms organic loss (wt frac)
            "x_D_meoh_wt": float(x_d_mass[0] if s.system == "methanol_water" else x_d_mass[1]),
            "x_B_meoh_wt": float(x_b_mass[0] if s.system == "methanol_water" else x_b_mass[1]),
            "D_kghr": float(D_kmol_s * self._mean_molar_mass(x[0]) * 3600.0),
            "B_kghr": float(B_kmol_s * self._mean_molar_mass(x[-1]) * 3600.0),
            "V_kmol_hr": float(V_boil * 3600.0),
        }
        return dxdt.ravel(), t_profile, aux

    def find_steady_state(self, max_minutes: float = 180.0, dt_s: float = 15.0) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Integrate to nominal steady state at Columna 4 design operating point."""
        x = np.tile(self.nom_z_mol, (self.n_stages, 1)).ravel()
        steps = int((max_minutes * 60.0) / dt_s)
        s = self.spec
        t_prof = np.zeros(self.n_stages)
        aux: dict[str, float] = {}
        for _ in range(steps):
            k1, t_prof, aux = self.rhs(x, s.nom_feed_kghr, self.nom_z_mol, s.nom_reboiler_kw, s.nom_reflux_ratio, s.pressure_psig)
            k2, _, _ = self.rhs(x + 0.5 * dt_s * k1, s.nom_feed_kghr, self.nom_z_mol, s.nom_reboiler_kw, s.nom_reflux_ratio, s.pressure_psig)
            k3, _, _ = self.rhs(x + 0.5 * dt_s * k2, s.nom_feed_kghr, self.nom_z_mol, s.nom_reboiler_kw, s.nom_reflux_ratio, s.pressure_psig)
            k4, _, _ = self.rhs(x + dt_s * k3, s.nom_feed_kghr, self.nom_z_mol, s.nom_reboiler_kw, s.nom_reflux_ratio, s.pressure_psig)
            x = x + (dt_s / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            x_mat = np.clip(x.reshape(self.n_stages, self.n_comp), 1e-7, 1.0)
            x = (x_mat / np.sum(x_mat, axis=-1, keepdims=True)).ravel()
        return x, t_prof, aux

    def simulate_trajectory(
        self,
        run_id: int,
        hours: float = 12.0,
        sample_sec: float = 60.0,
        dt_s: float = 20.0,
        seed: int = 7,
        regime: str = "nominal",
        x_init: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Simulate a dynamic Columna 4 operating shift with realistic disturbances & tank dynamics.

        Regimes:
          - 'nominal': standard plant operation with smooth feed/duty/reflux/pressure variations
          - 'ood_disturbance': large feed composition swings (18-42 wt%) & heavy thermal oil upsets
          - 'fouled_plant': mismatched real plant (reduced packing efficiency + heat loss)
        """
        rng = np.random.default_rng(seed + run_id * 31)
        x = x_init.copy() if x_init is not None else self.find_steady_state(max_minutes=120.0, dt_s=20.0)[0]
        s = self.spec

        n_samples = int((hours * 3600.0) / sample_sec)
        substeps = max(1, int(round(sample_sec / dt_s)))

        # Smooth AR(1) disturbance generators for realistic plant shifts
        feed_kghr = s.nom_feed_kghr * rng.uniform(0.90, 1.10)
        reboiler_kw = s.nom_reboiler_kw * rng.uniform(0.92, 1.08)
        reflux_ratio = s.nom_reflux_ratio * rng.uniform(0.85, 1.15)
        pressure_psig = s.pressure_psig + rng.normal(0.0, 0.08)
        z_light_wt = float(np.sum(self.nom_z_mass[:-1]))

        # Receiver tank level (%) driven by distillate imbalance + proportional level controller
        tank_level_pct = 50.0 + rng.uniform(-5.0, 5.0)

        # Scheduled step disturbance mid-shift
        step_idx = int(rng.integers(n_samples // 4, 3 * n_samples // 4))
        step_feed_delta = rng.uniform(-180.0, 180.0) if regime == "ood_disturbance" else rng.uniform(-80.0, 80.0)
        step_z_delta = rng.uniform(-0.09, 0.09) if regime == "ood_disturbance" else rng.uniform(-0.04, 0.04)
        step_q_delta = rng.uniform(-90.0, 90.0) if regime == "ood_disturbance" else rng.uniform(-45.0, 45.0)

        rows: list[dict[str, float]] = []

        for step in range(n_samples):
            if step == step_idx:
                feed_kghr = float(np.clip(feed_kghr + step_feed_delta, 950.0, 2200.0))
                z_light_wt = float(np.clip(z_light_wt + step_z_delta, 0.16, 0.44))
                reboiler_kw = float(np.clip(reboiler_kw + step_q_delta, 340.0, 640.0))

            # Gentle random walk around operating point
            feed_kghr = float(np.clip(feed_kghr + rng.normal(0.0, 8.0) - 0.03 * (feed_kghr - s.nom_feed_kghr), 950.0, 2200.0))
            reboiler_kw = float(np.clip(reboiler_kw + rng.normal(0.0, 3.5) - 0.03 * (reboiler_kw - s.nom_reboiler_kw), 340.0, 640.0))
            reflux_ratio = float(np.clip(reflux_ratio + rng.normal(0.0, 0.015) - 0.04 * (reflux_ratio - s.nom_reflux_ratio), 0.65, 1.55))
            pressure_psig = float(np.clip(pressure_psig + rng.normal(0.0, 0.025) - 0.10 * (pressure_psig - s.pressure_psig), 0.70, 2.40))
            z_light_wt = float(np.clip(z_light_wt + rng.normal(0.0, 0.002), 0.16, 0.44))

            if s.system == "methanol_water":
                z_mass = np.array([z_light_wt, 1.0 - z_light_wt], dtype=np.float64)
            else:
                z_mass = np.array([z_light_wt * 0.35, z_light_wt * 0.65, 1.0 - z_light_wt], dtype=np.float64)
            z_mol = mass_to_mole_frac(self.components, z_mass)

            t_prof = np.zeros(self.n_stages)
            aux: dict[str, float] = {}
            for _ in range(substeps):
                k1, t_prof, aux = self.rhs(x, feed_kghr, z_mol, reboiler_kw, reflux_ratio, pressure_psig)
                k2, _, _ = self.rhs(x + 0.5 * dt_s * k1, feed_kghr, z_mol, reboiler_kw, reflux_ratio, pressure_psig)
                k3, _, _ = self.rhs(x + 0.5 * dt_s * k2, feed_kghr, z_mol, reboiler_kw, reflux_ratio, pressure_psig)
                k4, _, _ = self.rhs(x + dt_s * k3, feed_kghr, z_mol, reboiler_kw, reflux_ratio, pressure_psig)
                x = x + (dt_s / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
                x_mat = np.clip(x.reshape(self.n_stages, self.n_comp), 1e-7, 1.0)
                x = (x_mat / np.sum(x_mat, axis=-1, keepdims=True)).ravel()

            # Receiver tank level dynamics (JSN-SR04T ultrasonic proxy, 0-100%)
            d_flow_err = (aux["D_kghr"] - 570.0) / 570.0
            tank_level_pct = float(
                np.clip(tank_level_pct + 0.8 * d_flow_err - 0.08 * (tank_level_pct - 50.0) + rng.normal(0.0, 0.15), 15.0, 88.0)
            )

            # Convert feed_kghr -> feed_flow_lpm (density ~0.95 kg/L for 30 wt% MeOH/Water)
            feed_lpm = feed_kghr / (60.0 * 0.95)

            rec: dict[str, float] = {
                "run_id": float(run_id),
                "step": float(step),
                "time_min": float(step * sample_sec / 60.0),
                # ESP32-measurable sensors + control inputs
                "T_top_c": aux["T_top_c"],
                "T_mid_c": aux["T_mid_c"],
                "T_bottom_c": aux["T_bottom_c"],
                "pressure_psig": pressure_psig,
                "tank_level_pct": tank_level_pct,
                "feed_flow_lpm": feed_lpm,
                "reboiler_duty_kw": reboiler_kw,
                "reflux_ratio": reflux_ratio,
                # Unmeasured commercial targets (inferred by soft-sensor)
                "x_D_wt": aux["x_D_light_wt"],
                "x_B_wt": aux["x_B_light_wt"],
                "z_feed_wt": z_light_wt,
                "D_kghr": aux["D_kghr"],
                "B_kghr": aux["B_kghr"],
            }
            # 10-zone axial packed column temperature profile (stages 1..10)
            for z_idx in range(1, self.n_stages - 1):
                rec[f"T_zone_{z_idx:02d}"] = float(t_prof[z_idx])
            rows.append(rec)

        return pd.DataFrame(rows)


def generate_columna4_datasets(
    out_dir: Path,
    system: ChemicalSystem = "methanol_water",
    n_nominal_runs: int = 36,
    n_ood_runs: int = 10,
    n_fouled_runs: int = 8,
    hours: float = 8.0,
) -> dict[str, Path]:
    """Generate Nominal, OOD-Disturbance, and Fouled-Real-Plant datasets for Columna 4."""
    out_dir.mkdir(parents=True, exist_ok=True)
    nom_sim = Columna4MESHSimulator(Columna4Spec(system=system))

    # Print steady-state verification against Columna 4.pdf Page 2
    x_ss, t_ss, aux_ss = nom_sim.find_steady_state()
    print(
        f"[Columna 4 MESH Steady-State ({system})] "
        f"T_top={aux_ss['T_top_c']:.2f} C (PDF: 77.8 C) | "
        f"T_bot={aux_ss['T_bottom_c']:.2f} C (PDF: 105.6 C) | "
        f"x_D={aux_ss['x_D_light_wt']*100:.2f} wt% (PDF: 80.0%) | "
        f"x_B={aux_ss['x_B_light_wt']*100:.2f} wt% (PDF: 2.0%)",
        flush=True,
    )

    nom_frames = [
        nom_sim.simulate_trajectory(run_id=i, hours=hours, seed=100, regime="nominal", x_init=x_ss)
        for i in range(n_nominal_runs)
    ]
    nom_path = out_dir / f"columna4_{system}_nominal.csv"
    pd.concat(nom_frames, ignore_index=True).to_csv(nom_path, index=False)
    print(f"Generated {n_nominal_runs} nominal shifts -> {nom_path}", flush=True)

    ood_frames = [
        nom_sim.simulate_trajectory(run_id=1000 + i, hours=hours, seed=500, regime="ood_disturbance", x_init=x_ss)
        for i in range(n_ood_runs)
    ]
    ood_path = out_dir / f"columna4_{system}_ood.csv"
    pd.concat(ood_frames, ignore_index=True).to_csv(ood_path, index=False)
    print(f"Generated {n_ood_runs} OOD shifts -> {ood_path}", flush=True)

    # Mismatched "Real Plant" (Day-1 commissioning test): 18% packing fouling + 28 kW ambient heat loss
    fouled_spec = Columna4Spec(
        system=system,
        murphree_eff=nom_sim.spec.murphree_eff * 0.82,
        heat_loss_kw=28.0,
        dp_column_bar=0.065,
    )
    fouled_sim = Columna4MESHSimulator(fouled_spec)
    x_ss_f, _, aux_f = fouled_sim.find_steady_state()
    print(
        f"[Fouled Real-Plant Steady-State]        "
        f"T_top={aux_f['T_top_c']:.2f} C | T_bot={aux_f['T_bottom_c']:.2f} C | "
        f"x_D={aux_f['x_D_light_wt']*100:.2f} wt% | x_B={aux_f['x_B_light_wt']*100:.2f} wt%",
        flush=True,
    )
    fouled_frames = [
        fouled_sim.simulate_trajectory(run_id=2000 + i, hours=hours, seed=900, regime="fouled_plant", x_init=x_ss_f)
        for i in range(n_fouled_runs)
    ]
    fouled_path = out_dir / f"columna4_{system}_fouled.csv"
    pd.concat(fouled_frames, ignore_index=True).to_csv(fouled_path, index=False)

    return {"nominal": nom_path, "ood": ood_path, "fouled": fouled_path}
