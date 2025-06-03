import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os
from glob import glob
from f1tenth_planning.control.config.dynamics_config import f1tenth_params
from tqdm import tqdm

def load_results(filename):
    """Load results from JSON file"""
    with open(filename, 'r') as f:
        return json.load(f)

def calculate_metrics(results, base_params=None):
    """Calculate performance metrics from results"""
    metrics = []
    
    for run in tqdm(results, desc="Calculating metrics"):
        # Calculate average cross-track error
        ctes = run['cross_track_errors']
        avg_cte = np.mean(ctes)
        std_cte = np.std(ctes)
        max_cte = np.max(ctes)

        if base_params is None:
            nominal_params = f1tenth_params()
        else:
            nominal_params = f1tenth_params()
            nominal_params.MU = base_params['mu']
            nominal_params.C_SF = base_params['Csf']
            nominal_params.C_SR = base_params['Csr']
            nominal_params.LF = base_params['lf']
            nominal_params.LR = base_params['lr']
            nominal_params.H = base_params['hcg']
            nominal_params.M = base_params['m']
            nominal_params.I = base_params['Iz']
            nominal_params.WHEELBASE = base_params['l']

        l2_param_distance = np.linalg.norm(
            np.array([
                run['params']['mu'] - nominal_params.MU,
                run['params']['Csf'] - nominal_params.C_SF,
                run['params']['Csr'] - nominal_params.C_SR,
                run['params']['lf'] - nominal_params.LF,
                run['params']['lr'] - nominal_params.LR,
                run['params']['hcg'] - nominal_params.H,
                run['params']['m'] - nominal_params.M,
                run['params']['Iz'] - nominal_params.I,
                run['params']['l'] - nominal_params.WHEELBASE
            ])
        )
        
        # Calculate time-based metrics
        total_time = run['total_laptime']
        
        # Store metrics with parameters
        metrics.append({
            'run_idx': run['run_idx'],
            'avg_cte': avg_cte,
            'std_cte': std_cte,
            'max_cte': max_cte,
            'total_time': total_time,
            'l2_param_distance': l2_param_distance,
            **run['params']  # Include all sampled parameters
        })
    
    return pd.DataFrame(metrics)

def plot_results(df):
    """Generate visualizations from metrics dataframe"""
    # Create output directory for plots
    os.makedirs("analysis_plots", exist_ok=True)
    
    # Set plot style
    sns.set_theme(style="whitegrid")
    
    # 1. Histogram of average cross-track errors
    plt.figure(figsize=(10, 6))
    sns.histplot(df['max_cte'], bins=30, kde=True)
    plt.title('Distribution of Max Cross-Track Error')
    plt.xlabel('Max CTE (m)')
    plt.ylabel('Frequency')
    plt.savefig("analysis_plots/cte_histogram.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Param Distance (L2 norm) vs Max CTE
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x='l2_param_distance', y='max_cte', alpha=0.6)
    plt.title('L2 Parameter Distance vs. Max CTE')
    plt.xlabel('L2 Parameter Distance')
    plt.ylabel('Max CTE (m)')
    plt.savefig("analysis_plots/param_distance_vs_cte.png", dpi=300, bbox_inches='tight')
    plt.close()

    # Param Distance (L2 norm) vs Avg CTE
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x='l2_param_distance', y='avg_cte', alpha=0.6)
    plt.title('L2 Parameter Distance vs. Average CTE')
    plt.xlabel('L2 Parameter Distance')
    plt.ylabel('Average CTE (m)')
    plt.savefig("analysis_plots/param_distance_vs_avg_cte.png", dpi=300, bbox_inches='tight')
    plt.close()

    # 2. Boxplot of CTE metrics
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df[['avg_cte', 'max_cte']])
    plt.title('Cross-Track Error Distribution')
    plt.ylabel('CTE (m)')
    plt.savefig("analysis_plots/cte_boxplot.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Scatter plot of CTE vs. friction coefficient
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x='mu', y='avg_cte', alpha=0.6)
    plt.title('Average CTE vs. Friction Coefficient')
    plt.xlabel('Friction Coefficient (μ)')
    plt.ylabel('Average CTE (m)')
    plt.savefig("analysis_plots/cte_vs_mu.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Correlation heatmap
    plt.figure(figsize=(12, 8))
    corr_matrix = df.drop(columns=['run_idx']).corr()
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm')
    plt.title('Parameter-Performance Correlation Matrix')
    plt.savefig("analysis_plots/correlation_matrix.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 5. Pairplot of key parameters vs CTE
    plt.figure(figsize=(10, 6))
    ax = sns.pairplot(
        data=df,
        vars=['mu', 'm', 'Iz', 'lf', 'lr', 'hcg', 'Csf', 'Csr', 'l', 'avg_cte'],
        hue='avg_cte',
        palette='viridis',
        diag_kind='kde',
        plot_kws={'alpha': 0.5}
    )
    ax._legend.remove()  # Remove the legend
    # Create a mappable for the colorbar
    norm = plt.Normalize(df['avg_cte'].min(), df['avg_cte'].max())
    mappable = plt.cm.ScalarMappable(cmap='viridis', norm=norm)
    mappable.set_array([])  # Set an empty array for the colorbar    
    # Add a colorbar
    plt.colorbar(mappable, ax=ax.axes)
    plt.savefig("analysis_plots/parameter_pairplot.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 6. Time vs CTE
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x='total_time', y='avg_cte', alpha=0.6)
    plt.title('Average CTE vs. Lap Time')
    plt.xlabel('Lap Time (s)')
    plt.ylabel('Average CTE (m)')
    plt.savefig("analysis_plots/cte_vs_time.png", dpi=300, bbox_inches='tight')
    plt.close()

def main():
    # Find the latest benchmark results file
    files = glob("benchmark_results_20250530_163548.229.json")
    if not files:
        print("No benchmark files found. Run benchmark.py first.")
        return
        
    latest_file = max(files, key=os.path.getctime)
    print(f"Analyzing results from: {latest_file}")
    

    # Load and process results
    results = load_results(latest_file)

    # Extract the configuration from the first result
    run_config = results[0]['run_config']
    param_ranges = results[0]['param_ranges']
    base_params = results[0]['base_params']
    print("Run Configuration:")
    print(json.dumps(run_config, indent=2))
    print("\nParameter Ranges:")
    print(json.dumps(param_ranges, indent=2))
    print("\nBase Parameters:")
    print(json.dumps(base_params, indent=2))

    # Remove the first entry which contains metadata
    results = results[1:]

    metrics_df = calculate_metrics(results)

    # Filter out results with laptime < 10s
    metrics_df = metrics_df[metrics_df['total_time'] >= 10]

    # Find parameters with the minimum average cross-track error
    min_cte_idx = metrics_df['avg_cte'].idxmin()
    min_cte_params = metrics_df.loc[min_cte_idx]

    # Find parameters with the minimum maximum cross-track error
    min_max_cte_idx = metrics_df['max_cte'].idxmin()
    min_max_cte_params = metrics_df.loc[min_max_cte_idx]

    # Find parameters closest to the ground truth
    min_l2_distance = metrics_df['l2_param_distance'].min()
    gt_params = metrics_df.loc[metrics_df['l2_param_distance'] == min_l2_distance].iloc[0]

    # Find the parameters with the minimum distance to the ground truth, i.e the second closest
    min_l2_distance_idx = metrics_df['l2_param_distance'].nsmallest(2).index[1]
    min_l2_params = metrics_df.loc[min_l2_distance_idx]

    # Find parameters with the minimum lap time
    min_time_idx = metrics_df['total_time'].idxmin()
    min_time_params = metrics_df.loc[min_time_idx]

    # Create a table for comparison
    table_data = {
        'Run': ['avg_cte', 'max_cte', 'total_time', 'l2_param_distance', 'l', 'm', 'Iz', 'lf', 'lr', 'hcg', 'Csf', 'Csr', 'mu'],
        'Min Avg CTE': [min_cte_params['avg_cte'], min_cte_params['max_cte'], min_cte_params['total_time'], min_cte_params['l2_param_distance'], min_cte_params['l'], min_cte_params['m'], min_cte_params['Iz'], min_cte_params['lf'], min_cte_params['lr'], min_cte_params['hcg'], min_cte_params['Csf'], min_cte_params['Csr'], min_cte_params['mu']],
        'Min Max CTE': [min_max_cte_params['avg_cte'], min_max_cte_params['max_cte'], min_max_cte_params['total_time'], min_max_cte_params['l2_param_distance'], min_max_cte_params['l'], min_max_cte_params['m'], min_max_cte_params['Iz'], min_max_cte_params['lf'], min_max_cte_params['lr'], min_max_cte_params['hcg'], min_max_cte_params['Csf'], min_max_cte_params['Csr'], min_max_cte_params['mu']],
        'Min Lap Time': [min_time_params['avg_cte'], min_time_params['max_cte'], min_time_params['total_time'], min_time_params['l2_param_distance'], min_time_params['l'], min_time_params['m'], min_time_params['Iz'], min_time_params['lf'], min_time_params['lr'], min_time_params['hcg'], min_time_params['Csf'], min_time_params['Csr'], min_time_params['mu']],
        'Min L2 Parameter Distance': [min_l2_params['avg_cte'], min_l2_params['max_cte'], min_l2_params['total_time'], min_l2_params['l2_param_distance'], min_l2_params['l'], min_l2_params['m'], min_l2_params['Iz'], min_l2_params['lf'], min_l2_params['lr'], min_l2_params['hcg'], min_l2_params['Csf'], min_l2_params['Csr'], min_l2_params['mu']],
        'Ground Truth': [gt_params['avg_cte'], gt_params['max_cte'], gt_params['total_time'], gt_params['l2_param_distance'], gt_params['l'], gt_params['m'], gt_params['Iz'], gt_params['lf'], gt_params['lr'], gt_params['hcg'], gt_params['Csf'], gt_params['Csr'], gt_params['mu']],
    }

    table_df = pd.DataFrame(table_data)
    print("\nComparison of Parameters:")
    print(table_df.to_string(float_format='{:.3f}'.format))
        
    # Save metrics to CSV for further analysis
    metrics_df.to_csv("performance_metrics.csv", index=False)
    
    # Generate visualizations
    plot_results(metrics_df)
    
    # Print summary statistics
    print("\nPerformance Summary Statistics:")
    print(metrics_df[['avg_cte', 'std_cte', 'max_cte', 'total_time']].describe())
    
    print("\nAnalysis complete. Visualizations saved to 'analysis_plots/' directory.")

if __name__ == "__main__":
    main()