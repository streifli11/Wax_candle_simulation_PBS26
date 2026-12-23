"""
Wax material model: enthalpy-based phase change and temperature-dependent properties.

Enthalpy formulation (per kg, reference 0 °C), single melting temperature Tm:

    solid   (H <= H_s = cp_s·Tm):                 T = H / cp_s,        f = 0
    mushy   (H_s < H < H_l = H_s + L):            T = Tm,              f = (H - H_s) / L
    liquid  (H >= H_l):                           T = Tm + (H - H_l) / cp_l,  f = 1

Latent heat L is absorbed at constant temperature Tm while the liquid fraction f rises from 0 to 1.

Viscosity (Pa·s), with f the liquid fraction:
    μ_liq(T) = μ_ref·exp(-a·max(T - Tm, 0))
    μ(T, f)  = μ_liq(T) · (μ_solid / μ_liq(T))^((1 - f)³)

The blend is logarithmic with a cubic exponent: μ = μ_solid at f = 0 and μ = μ_liq at f = 1, and it
falls steeply once f exceeds ~0.5. A linear blend kept the melt paste-like (about 22 Pa·s at f ≈ 0.5-1),
which stopped the melt from flowing. This blend is a documented approximation of a mushy-zone
viscosity law (the mushy zone is a porous paste), not a fitted model.

The liquid viscosity is an EFFECTIVE value (see README): μ_ref is set at the melting point,
and the exponential decrease with temperature is a simplified Arrhenius-type law.

Conductivity: k(f) = (1 - f)·k_s + f·k_l, multiplied by `conductivity_scale`, a numerical
approximation. Real wax conduction alone would take hours to melt a candle at 1 cm resolution.
"""
from .backend import xp


class WaxMaterial:
    def __init__(self, wax, conductivity_scale=1.0, mu_solid=100.0,
                 mu_liquid_at_melt=2.0, mu_temp_coeff=0.05):
        self.rho_s = float(wax["solid_density_kg_m3"])
        self.rho_l = float(wax["liquid_density_kg_m3"])
        self.Tm = float(wax["melting_temperature_c"])
        self.cp_s = float(wax["solid_specific_heat_j_kg_k"])
        self.cp_l = float(wax["liquid_specific_heat_j_kg_k"])
        self.latent = float(wax["latent_heat_fusion_j_kg"])
        self.k_s = float(wax["solid_thermal_conductivity_w_m_k"]) * float(conductivity_scale)
        self.k_l = float(wax["liquid_thermal_conductivity_w_m_k"]) * float(conductivity_scale)
        self.mu_solid = float(mu_solid)
        self.mu_ref = float(mu_liquid_at_melt)
        self.mu_a = float(mu_temp_coeff)
        if min(self.rho_s, self.rho_l, self.cp_s, self.cp_l, self.latent, self.k_s, self.k_l) <= 0:
            raise ValueError("material properties must be positive")
        self.h_solidus = self.cp_s * self.Tm
        self.h_liquidus = self.h_solidus + self.latent

    def enthalpy_from_temperature(self, T):
        """Specific enthalpy (J/kg) for a temperature (°C), treating T >= Tm as liquid-side."""
        T = xp.asarray(T, dtype=float)
        return xp.where(T < self.Tm, self.cp_s * T, self.h_liquidus + self.cp_l * (T - self.Tm))

    def state_from_enthalpy(self, H):
        """Return (temperature °C, liquid fraction f) arrays for specific enthalpy H."""
        H = xp.asarray(H, dtype=float)
        T = xp.where(H <= self.h_solidus, H / self.cp_s,
                     xp.where(H <= self.h_liquidus, self.Tm,
                              self.Tm + (H - self.h_liquidus) / self.cp_l))
        f = xp.clip((H - self.h_solidus) / self.latent, 0.0, 1.0)
        return T, f

    def conductivity(self, f):
        f = xp.asarray(f, dtype=float)
        return (1.0 - f) * self.k_s + f * self.k_l

    def viscosity(self, T, f):
        T = xp.asarray(T, dtype=float)
        f = xp.asarray(f, dtype=float)
        mu_liq = self.mu_ref * xp.exp(-self.mu_a * xp.maximum(T - self.Tm, 0.0))
        return mu_liq * (self.mu_solid / mu_liq) ** ((1.0 - f) ** 3)
