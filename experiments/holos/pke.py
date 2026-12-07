"""
Implements the Holos-Quad microreactor model described in:

Leo Tunkle, Kamal Abdulraheem, Linyu Lin, Majdi I. Radaideh,
Nuclear microreactor transient and load-following control with deep reinforcement learning,
Energy Conversion and Management: X,
Volume 27,
2025,
101090,
ISSN 2590-1745,
https://doi.org/10.1016/j.ecmx.2025.101090.

The authors' original implementation is available at: https://github.com/aims-umich/microdrum-marl.

The point kinetics and 3-temperature thermal-fluids model and its parameters (Table 2) come from:

B. Kochunas, K. Barr, S. Kinast, and S. Choi,
Global and Local Reactivity Assessments for Passive Control Systems of Multi-module HTGR Special Purpose Reactors,
NE/8887/2020-003-00 (NURAM-2020-005-00), University of Michigan, 2020.

This implementation departs from Tunkle et al.'s in the fuel heat balance. Eq. 8 of that report (and Tunkle et al.'s
code) removes fuel heat as K_fm * (Tf - Tc), but the report's linearized model (Eqs. 14 and 18), the definition of
K_fm (fuel to moderator), and the moderator heat balance (Eq. 9) all use K_fm * (Tf - Tm), which also conserves
energy. The initial temperatures are the steady state of the corrected equations for the 590 C core inlet
temperature (Table 3 of the report; ANL/NSE-22/4 Table 3-1), rather than back-solved to fit the typo.
"""

import time
import numpy as np
import pandas as pd


class HolosPK:
    """Class representing the Holos Quad physical system using point kinetics equations."""

    def __init__(self):
        ##############################
        # Default reactor parameters #
        ##############################

        # values mostly from table 2 inChoi 2020
        self.sigma_xe = 2.65e-22  # xenon micro xsec m^2 according to online sources
        self.yield_i = 0.061  # yield iodine
        self.yield_xe = 0.002  # yield xenon
        self.lambda_xe = 2.09e-5  # decay of xenon s^-1
        self.lambda_i = 2.87e-5  # decay of iodine s^-1
        self.Sigma_f = 0.1117  # macro xsec fission m^-1, worked out backwards from estimated values in Choi 2020 p. 28 Fig.15c
        self.therm_n_vel = 2.19e3  # thermal neutron velocity m/s according to Wikipedia on neutron temp (0.25 eV)
        self.neutron_lifetime = 1.68e-3  # s, Lambda in paper
        self.betas = np.array(
            [
                1.42481e-04,
                9.24281e-04,
                7.79956e-04,
                2.06583e-03,
                6.71175e-04,
                2.17806e-04,
            ]
        )
        # the sum of the group fractions (480.15 pcm, vs. 480.10 pcm rounded in Table 2), so full power is an exact steady state
        self.beta = self.betas.sum()
        self.lambdas = np.array(
            [1.272e-02, 3.174e-02, 1.160e-01, 3.110e-01, 1.400e00, 3.870e00]
        )
        self.cp_f = 977  # specific heat of fuel
        self.cp_m = 1697  # specific heat of moderator
        self.cp_c = 5188.6  # specific heat of coolant
        self.M_f = 2002  # mass of fuel
        self.M_m = 11573  # mass of moderator
        self.M_c = 500  # mass of coolant
        self.heat_f = 0.96  # q in paper, fraction of heat deposited in fuel
        self.T_in = 863.15  # coolant inlet temp in K (590 C, Kochunas et al. 2020 Table 3)
        self.dT_in = 0.0  # disturbance offset on the inlet temp in K, set by the env each step (0 at steady state)
        self.K_fm = 1.17e6  # W/K heat transfer coefficient fuel to moderator
        self.K_mc = 2.16e5  # W/K heat transfer coefficient moderator to coolant
        self.M_dot = 17.5  # kg/s, mass flow rate
        self.alpha_f = -2.875e-5  # K^-1
        self.alpha_m = -3.696e-5  # K^-1
        self.alpha_c = 0.0  # K^-1
        self.n_0 = 2.25e13  # m^-3
        self.P_r = 22e6  # rated power in Watts
        self.u0 = 77.8  # degrees, steady state full power drum angle (77.56 earlier)
        self.rho_max = 0.00510  # max reactivity per drum (510 pcm)
        # full power steady state temperatures (Tf0, Tm0, Tc0) and outlet temp (T_out), in K
        self.steady_state_temperatures()
        # steady state drum reactivity
        self.rho_ss = self.rho_max * (1 - np.cos(np.deg2rad(self.u0))) / 2
        # initial iodine concentration
        self.i0 = (
            self.yield_i * self.Sigma_f * self.therm_n_vel * self.n_0 / self.lambda_i
        )
        # initial xenon concentration
        self.xe0 = (
            self.yield_xe * self.Sigma_f * self.therm_n_vel * self.n_0
            + self.lambda_i * self.i0
        ) / (self.lambda_xe + self.sigma_xe * self.therm_n_vel * self.n_0)

    def steady_state_temperatures(self):
        """Sets the full power steady state temperatures from the inlet temperature.

        Setting the fuel, moderator, and coolant heat balances in reactor_dae to zero at full power (n_r = 1) gives
            fuel:      K_fm (Tf - Tm) = q P_r
            moderator: K_mc (Tm - Tc) = (1 - q) P_r + K_fm (Tf - Tm) = P_r
            coolant:   2 M_dot cp_c (Tc - T_in) = K_mc (Tm - Tc) = P_r
        i.e. all of the power flows fuel -> moderator -> coolant -> out, so the temperatures follow from T_in.
        Tc is the average of the inlet and outlet temperatures (the reason for the factor of 2), so T_out = 2 Tc - T_in.
        """
        self.Tc0 = self.T_in + self.P_r / (2 * self.M_dot * self.cp_c)
        self.Tm0 = self.Tc0 + self.P_r / self.K_mc
        self.Tf0 = self.Tm0 + self.heat_f * self.P_r / self.K_fm
        # not a state, only a diagnostic (Kochunas et al. 2020 Table 3 reports 849.1 C = 1122.25 K from SAM)
        self.T_out = 2 * self.Tc0 - self.T_in

    def get_initial_conditions(self):
        """Gets initial conditions using reactor params from init.

        Returns:
            list: state variables for initial condition of the reactor
        """
        n_r = 1  # neutron density
        c1, c2, c3, c4, c5, c6 = [n_r] * 6  # precursor concentrations
        Tf = self.Tf0  # fuel temp
        Tm = self.Tm0  # moderator temp
        Tc = self.Tc0  # coolant temp
        xe = self.xe0  # xenon concentration
        i = self.i0  # iodine concentration

        return [n_r, c1, c2, c3, c4, c5, c6, Tf, Tm, Tc, xe, i]

    def calc_reactivity(self, state, drum_angles):
        """Calculates reactivity at a given state with given drum angles

        Args:
            state (tuple): tuple of reactor state variables in the form from get_initial_state()
            drum_angles (tuple): tuple of eight drum angles (in named order) in degrees

        Returns:
            float: reactivity value, rho
        """
        _, _, _, _, _, _, _, Tf, Tm, _, xe, _ = state

        drum_reactivity = np.sum(
            self.rho_max * (1 - np.cos(np.deg2rad(drum_angles))) / 2 - self.rho_ss
        )

        rho = (
            drum_reactivity
            + self.alpha_f * (Tf - self.Tf0)
            + self.alpha_m * (Tm - self.Tm0)
            - self.sigma_xe * (xe - self.xe0) / self.Sigma_f
        )

        return rho

    def drum_forcing(self, drum_angles, new_drum_angles, time=1):
        """Describes the drums moving linearly from drum_angles to new_drum_angles over a time step determined by time.

        Plain arithmetic instead of scipy's interp1d: reactor_dae evaluates the angles ~150 times per step, and interp1d's input checks were most of a rollout's run time.

        Args:
            drum_angles (list): list of current drum angles, in degrees
            new_drum_angles (list): list of drum angles at the end of the step, in degrees (already clipped to physical limits)
            time (int, optional): duration of a single control step in seconds. Defaults to 1 second.

        Returns:
            tuple: starting drum angles in degrees and drum rates in deg/s, so the angles at time t are start_angles + rates * t
        """
        start_angles = np.asarray(drum_angles, dtype=float)
        rates = (np.asarray(new_drum_angles, dtype=float) - start_angles) / time
        return start_angles, rates

    def reactor_dae(self, t, state, start_angles, rates):
        """Calculates derivatives for reactor state update.

        Args:
            t (float): time since the start of the step, in seconds
            state (tuple): current (at time t) state vector for the reactor
            start_angles (np.ndarray): drum angles at the start of the step in degrees (in order), from drum_forcing
            rates (np.ndarray): drum rates over the step in deg/s (in order), from drum_forcing

        Returns:
            list: state derivatives
        """
        n_r, c1, c2, c3, c4, c5, c6, Tf, Tm, Tc, xe, i = state
        # drum angles at time t, moving linearly over the step
        drum_angles = start_angles + rates * t
        rho = self.calc_reactivity(state, drum_angles)
        precursor_concentrations = np.array([c1, c2, c3, c4, c5, c6])

        # Kinetics equations with six-delayed neutron groups
        # get d(neutron density)
        d_n_r = (
            (rho - self.beta) * n_r + np.sum(self.betas * precursor_concentrations)
        ) / self.neutron_lifetime

        # get d(precursor concentrations)[1-6]
        d_c1, d_c2, d_c3, d_c4, d_c5, d_c6 = (
            self.lambdas * n_r - self.lambdas * precursor_concentrations
        )

        # Thermal–hydraulics model of the reactor core
        # get d(fuel temp). Fuel heat goes to the moderator, as in Kochunas et al. 2020 Eqs. 9, 14, and 18 (their Eq. 8 has Tc by mistake)
        d_Tf = (self.heat_f * self.P_r * n_r - self.K_fm * (Tf - Tm)) / (
            self.M_f * self.cp_f
        )

        # get d(moderator temp)
        d_Tm = (
            (1 - self.heat_f) * self.P_r * n_r
            + self.K_fm * (Tf - Tm)
            - self.K_mc * (Tm - Tc)
        ) / (self.M_m * self.cp_m)

        # get d(coolant temp)
        d_Tc = (
            self.K_mc * (Tm - Tc)
            - 2 * self.M_dot * self.cp_c * (Tc - (self.T_in + self.dT_in))
        ) / (self.M_c * self.cp_c)

        # Xenon and Iodine dynamics
        n_rate_density = self.therm_n_vel * self.n_0 * n_r
        # get d(iodine concentration)
        d_i = self.yield_i * self.Sigma_f * n_rate_density - self.lambda_i * i
        # get d(xenon concentration)
        d_xe = (
            self.yield_xe * self.Sigma_f * n_rate_density
            + self.lambda_i * i
            - self.lambda_xe * xe
            - self.sigma_xe * xe * n_rate_density
        )

        return [d_n_r, d_c1, d_c2, d_c3, d_c4, d_c5, d_c6, d_Tf, d_Tm, d_Tc, d_xe, d_i]
