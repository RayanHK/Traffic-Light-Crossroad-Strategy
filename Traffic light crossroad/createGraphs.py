import matplotlib.pyplot as plt
import os
import glob

def plot_traffic_results(log_folder='logs', date_prefix='20251221'):
    strategies = ['dqn', 'fixed', 'maxPressure']
    metrics = {
        'co2_emissions': 'CO2 Emissions (mg)',
        'queue_lengths': 'Average Queue Length (Vehicles)',
        'rewards': 'Reward Score',
        'waiting_times': 'Total Waiting Time (s)'
    }

    # Initialize data structure: data[metric][strategy] = []
    data = {metric: {strat: [] for strat in strategies} for metric in metrics}

    # Load data from files
    for metric in metrics:
        for strategy in strategies:
            # Use glob to find files matching the pattern regardless of the exact timestamp
            # Pattern: logs/dqn-co2_emissions-20251218*.txt
            pattern = os.path.join(log_folder, f"{strategy}-{metric}-{date_prefix}*.txt")
            files = glob.glob(pattern)
            
            if not files:
                print(f"Warning: No file found for {strategy} {metric}")
                continue
            
            # If multiple files exist for the same day, take the most recent one
            latest_file = max(files, key=os.path.getctime)
            
            with open(latest_file, 'r') as f:
                lines = f.readlines()
                data[metric][strategy] = [float(line.strip()) for line in lines if line.strip()]

    # Create the Plot
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'Traffic Strategy Comparison (Averaged over 100 steps)\nDate: {date_prefix}', fontsize=16)

    # Map metrics to subplot positions
    plot_mapping = [
        ('co2_emissions', axes[0, 0]),
        ('queue_lengths', axes[0, 1]),
        ('waiting_times', axes[1, 0]),
        ('rewards', axes[1, 1])
    ]

    for metric_key, ax in plot_mapping:
        found_any_data = False
        for strategy in strategies:
            values = data[metric_key][strategy]
            if values:
                # Multiply x-axis by 100 because each data point represents 100 steps
                x_axis = [i * 100 for i in range(len(values))]
                ax.plot(x_axis, values, label=strategy.upper(), linewidth=2)
                found_any_data = True
        
        ax.set_title(metrics[metric_key])
        ax.set_xlabel('Simulation Step')
        ax.set_ylabel('Value')
        ax.grid(True, linestyle='--', alpha=0.7)
        if found_any_data:
            ax.legend()

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    # Save the comparison plot
    output_filename = f"comparison_results_{date_prefix}.png"
    plt.savefig(output_filename)
    print(f"Plot saved as {output_filename}")
    plt.show()

if __name__ == "__main__":
    # Ensure you are in the directory where the 'logs' folder is located
    plot_traffic_results(log_folder='logs', date_prefix='20251221')