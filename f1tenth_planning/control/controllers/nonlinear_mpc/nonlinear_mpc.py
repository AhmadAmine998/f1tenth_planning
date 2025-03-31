"""
NMPC waypoint tracker using CasADi. On init, takes in model equation. 
"""
from dataclasses import dataclass, field
import numpy as np
from f1tenth_planning.control.controller import Controller
from f1tenth_planning.control.dynamics_model import Dynamics_Model
from f1tenth_planning.control.config.solver_config import solver_config
from f1tenth_planning.control.discretizers import rk4_discretization
from f1tenth_planning.utils.utils import nearest_point
from f1tenth_gym.envs.track import Track
import casadi as ca

class Nonlinear_MPC_Solver:
    """
    NMPC Solver, uses CasADi to solve the nonlinear MPC problem using whatever model is passed in.

    Args:
        track (f1tenth_gym_ros:Track): track object, contains the reference raceline
        config (mpc_config, optional): MPC configuration object, contains MPC costs and constraints
        model (Dynamics_Model): dynamics model object, contains the vehicle dynamics
        ipopt_opts (dict, optional): options for the IPOPT solver
    """

    def __init__(self, config: solver_config, model: Dynamics_Model, ipopt_opts: dict) -> None:
        self.config = config
        self.model = model
        self.ipopt_opts = ipopt_opts
        self.discretizer = rk4_discretization
        self.init_problem()

    def init_problem(self):
        self.opti = ca.Opti()
        
        # matrix containing all states over all time steps +1 (each column is a state vector)
        self.X = self.opti.variable(self.config.nx, self.config.N + 1)

        # matrix containing all control actions over all time steps (each column is an action vector)
        self.U = self.opti.variable(self.config.nu, self.config.N)

        # Vector for the initial state constraint
        self.X0 = self.opti.parameter(self.config.nx)

        # coloumn vector for storing initial state and target state
        self.X_ref = self.opti.parameter(self.config.nx, self.config.N + 1)

        # column vector for storing the parameters for each time step
        self.P = self.opti.parameter(self.model.num_params, self.config.N + 1)

        # state weights matrix converted from config Qk
        Q = ca.diagcat(*np.diag(self.config.Q))

        # controls weights matrix
        R = ca.diagcat(*np.diag(self.config.R))

        # System dynamics function
        f = self.model.f_casadi_opti

        cost_fn = 0  # cost function        
        # loop over all time steps
        for k in range(self.config.N):
            current_state = self.X[:, k]
            current_control = self.U[:, k]
            current_reference = self.X_ref[:, k]
            current_params = self.P[:, k]

            # state tracking cost + input cost
            cost_fn = cost_fn \
                + (current_state - current_reference).T @ Q @ (current_state - current_reference) \
                + current_control.T @ R @ current_control    
            
            # state dynamics constraint
            next_state = self.X[:, k + 1]
            st_next_RK4 = self.discretizer(f, current_state, current_control, current_params, self.config.DT)
            self.opti.subject_to(next_state == st_next_RK4)

        # Minimize the cost function
        self.opti.minimize(cost_fn)

        # State and input constraints
        self.opti.subject_to(self.X[:, 0] == self.X0) # x(0) = x0
        for k in range(self.config.N):
            # state and input constraints
            self.opti.subject_to(self.X[:, k] <= self.config.x_max)
            self.opti.subject_to(self.X[:, k] >= self.config.x_min)
            self.opti.subject_to(self.U[:, k] <= self.config.u_max)
            self.opti.subject_to(self.U[:, k] >= self.config.u_min)

        self.opti.solver("ipopt", self.ipopt_opts)
        self.opti.set_value(self.P, ca.repmat(self.model.parameters_vector_from_config(self.model.params), 1, self.config.N + 1))
        return
    
    def solve(self, x0, xref, p=None):
        """"
        Solve the NMPC problem using the current state and reference trajectory."
        
        Args:
            x0 (np.ndarray): (nx,): Initial state of the system.
            xref (np.ndarray): (nx, N+1): Reference trajectory for the system.
            p (np.ndarray, optional): (num_params, N+1): Parameters for the system dynamics. Defaults to None.
        
        Returns:
            np.ndarray: Predicted states over the prediction horizon.
            np.ndarray: Optimal control inputs.
        """
        self.opti.set_value(self.X0, x0)
        self.opti.set_value(self.X_ref, xref)

        # Only update parameters if they are provided
        if p is not None:
            if p.shape[0] != self.model.num_params:
                raise ValueError(f"Expected {self.model.num_params} parameters, got {p.shape[0]}")
            if p.shape[1] == 1:
                p = ca.repmat(p, 1, self.config.N + 1)
            elif p.shape[1] != self.config.N + 1:
                raise ValueError(f"Expected {self.config.N + 1} columns for parameters, got {p.shape[1]}")

            self.opti.set_value(self.P, p)
            
        try:
            mpc_solution = self.opti.solve()
        except Exception as e:
            print(f"Solver failed: {e}")
            raise(e)
            
        optimal_control = mpc_solution.value(self.U)
        predicted_states = mpc_solution.value(self.X)
        return predicted_states, optimal_control