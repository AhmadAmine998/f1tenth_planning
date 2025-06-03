
import os
# Force JAX to use CPU before any other imports
# os.environ['JAX_PLATFORM_NAME'] = 'cpu'
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'

import numpy as np
import gymnasium as gym
from f1tenth_gym.envs import F110Env
import time
from f1tenth_planning.control.config.dynamics_config import f1tenth_params
from f1tenth_planning.control import Nonlinear_Dynamic_MPPI_Planner
from f1tenth_planning.control.config.dynamics_config import dynamics_config
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import random
import json
from datetime import datetime

# Helper function to convert numpy types to native Python types
def convert_to_serializable(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    return obj

# Define the function to run one simulation with given parameters
def run_one_simulation(sampled_params, run_idx):
    try:
        # Create environment without rendering for faster execution
        env = gym.make(
            "f1tenth_gym:f1tenth-v0",
            config={
                "map": "Spielberg_blank",
                "num_agents": 1,
                "control_input": "accl",
                "observation_config": {"type": "dynamic_state"},
            },
            render_mode=None  # Disable rendering
        )
        
        # Get default parameters and create updated config
        default_params = f1tenth_params()
        updated_params = dynamics_config(**vars(default_params))
        
        # Map sampled parameters to config fields
        param_mapping = {
            'mu': 'MU',
            'Csf': 'C_SF',
            'Csr': 'C_SR',
            'lf': 'LF',
            'lr': 'LR',
            'hcg': 'H',
            'm': 'M',
            'Iz': 'I',
            'l': 'WHEELBASE'
        }
        
        # Update parameters with sampled values
        for key, value in sampled_params.items():
            setattr(updated_params, param_mapping[key], value)
        
        # Create planner with updated parameters
        planner = Nonlinear_Dynamic_MPPI_Planner(
            track=env.unwrapped.track, 
            params=updated_params
        )
        
        # Reset environment
        poses = np.array([[
            env.track.raceline.xs[0],
            env.track.raceline.ys[0],
            env.track.raceline.yaws[0]
        ]])
        obs, _ = env.reset(options={"poses": poses})
        done = False
        
        # Data collection containers
        laptime = 0.0
        cross_track_errors = []
        laptimes = []
        states = []
        timesteps = []
        
        # Run simulation
        while not done:
            # Get control action
            (steerv, accl), info = planner.plan(obs["agent_0"])
            
            # Step environment
            obs, dt, terminated, truncated, _ = env.step(np.array([[steerv, accl]]))
            done = terminated or truncated
            
            # Collect data
            cross_track_errors.append(info["cross_track_error"])
            laptime += dt
            laptimes.append(dt)
            states.append(obs["agent_0"].copy())  # Store a copy
            timesteps.append(dt)

            if laptime >= 60.0:
                print(f"Run {run_idx} exceeded 60 seconds, stopping early.")
                done = True        

        env.close()
        
        # Prepare results in serializable format
        result = {
            "params": sampled_params,
            "cross_track_errors": cross_track_errors,
            "laptimes": laptimes,
            "states": states,
            "total_laptime": sum(timesteps),
            "run_idx": run_idx
        }
        
        return convert_to_serializable(result)
        
    except Exception as e:
        print(f"Error in run {run_idx}: {str(e)}")
        return None

if __name__ == "__main__":
    # Configuration
    N_RUNS = 1  # Number of parameter samples
    N_WORKERS = min(8, os.cpu_count())  # Use 8 workers or available cores
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S.%f")[:-3]
    OUTPUT_FILE = f"benchmark_results_{timestamp}.json"

    run_config = {
        "N_RUNS": N_RUNS,
        "N_WORKERS": N_WORKERS,
        "timestamp": timestamp
    }

    # Parameter ranges (as defined in the original code)
    EPS = 1e-4
    default_f110_params = f1tenth_params()
    default_params = {
        "m": default_f110_params.M,
        "Iz": default_f110_params.I,
        "lf": default_f110_params.LF,
        "lr": default_f110_params.LR,
        "hcg": default_f110_params.H,
        "Csf": default_f110_params.C_SF,
        "Csr": default_f110_params.C_SR,
        "mu": default_f110_params.MU,
        "l": default_f110_params.WHEELBASE
    }
    param_ranges = {
        "l": (default_params["l"] - EPS, default_params["l"] + EPS),
        "m": (default_params["m"] * 0.5, default_params["m"] * 1.5),
        "Iz": (default_params["Iz"] * 0.5, default_params["Iz"] * 1.5),
        "lf": (default_params["lf"] * 0.5, default_params["lf"] * 1.5),
        "lr": (default_params["lr"] * 0.5, default_params["lr"] * 1.5),
        "hcg": (default_params["hcg"] * 0.5, default_params["hcg"] * 1.5),
        "Csf": (default_params["Csf"] * 0.5, default_params["Csf"] * 1.5),
        "Csr": (default_params["Csr"] * 0.5, default_params["Csr"] * 1.5),
        "mu": (0.1, 1.5),
    }
    
    # Generate random parameter sets
    param_sets = []
    for _ in range(N_RUNS):
        params = {}
        for key, (low, high) in param_ranges.items():
            params[key] = random.uniform(low, high)
        param_sets.append(params)
    
    # Add the base case with default parameters
    base_params = {
        "mu": default_params["mu"],
        "Csf": default_params["Csf"],
        "Csr": default_params["Csr"],
        "lf": default_params["lf"],
        "lr": default_params["lr"],
        "hcg": default_params["hcg"],
        "m": default_params["m"],
        "Iz": default_params["Iz"],
        "l": default_params["l"]
    }
    param_sets = [base_params] + param_sets  # Add base case as first element

    results = []
    # Append run configuration to results
    results.append({
        "run_config": run_config,
        "param_ranges": param_ranges,
        "base_params": base_params
    })

    # Read the results already there, check if the output file exists
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, "r") as f:
            existing_results = json.load(f)
        results.extend(existing_results)
    else:
        print(f"Output file {OUTPUT_FILE} does not exist, starting fresh.")
    # Ensure output directory exists
    print(f"Starting {len(param_sets)} simulations with {N_WORKERS} workers...")
    print(f"Output will be saved to {OUTPUT_FILE}")

    # Run simulations in parallel
    with ProcessPoolExecutor(max_workers=N_WORKERS) as executor:
        # Submit all tasks
        futures = {
            executor.submit(run_one_simulation, params, i): i
            for i, params in enumerate(param_sets)
        }
        
        # Collect results with progress bar
        for future in tqdm(as_completed(futures), total=len(futures)):
            result = future.result()
            if result is not None:
                results.append(result)
    
    # Save results as JSON for human readability
    with open(OUTPUT_FILE, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"Completed {len(results)} simulations. Results saved to {OUTPUT_FILE}")#