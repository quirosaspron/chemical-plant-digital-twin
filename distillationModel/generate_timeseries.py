
import pandas as pd
import numpy as np

def generate_timeseries_data(steady_state_df, duration_per_state_minutes=30, sampling_interval_seconds=60, noise_level_percent=0.01):
    """
    Generates time-series data from steady-state simulation results by introducing noise
    and creating segments for each steady state.

    Args:
        steady_state_df (pd.DataFrame): DataFrame containing steady-state data.
        duration_per_state_minutes (int): How long (in minutes) each steady state
                                          should persist in the time-series data.
        sampling_interval_seconds (int): The interval (in seconds) between consecutive
                                         data points in the time series.
        noise_level_percent (float): Percentage of the absolute value of each data point
                                     to use as the standard deviation for Gaussian noise.

    Returns:
        pd.DataFrame: A new DataFrame containing the generated time-series data.
    """

    time_series_data = []
    
    # Define columns to apply noise to
    # Based on the user's request, we consider Reflux ratio, Boil-up ratio,
    # and C-Duty - Energy Flow (kW) as inputs, and Distillation - Temperature (C) as output.
    # We will add noise to all numerical columns for realism, especially the inputs and output.
    columns_to_noise = [
        'Reflux ratio', 'Boil-up ratio', 'Distillation - Temperature (C)',
        'Distillation - Molar Fraction (Mixture) / Acetone ()',
        'Distillation - Molar Fraction (Mixture) / Ethanol ()',
        'Distillation - Molar Fraction (Mixture) / Methanol ()',
        'Distillation - Molar Fraction (Mixture) / Water ()',
        'Bottom - Molar Fraction (Mixture) / Acetone ()',
        'Bottom - Molar Fraction (Mixture) / Ethanol ()',
        'Bottom - Molar Fraction (Mixture) / Methanol ()',
        'Bottom - Molar Fraction (Mixture) / Water ()',
        'C-Duty - Energy Flow (kW)', 'R-duty - Energy Flow (kW)'
    ]

    # Generate a time index for each steady state segment
    num_samples_per_state = int(duration_per_state_minutes * 60 / sampling_interval_seconds)
    time_delta = pd.to_timedelta(sampling_interval_seconds, unit='s')

    current_time = pd.Timestamp('2024-01-01 00:00:00') # Starting time for the simulation

    for index, row in steady_state_df.iterrows():
        # Create a DataFrame for the current steady state's duration
        state_segment = pd.DataFrame([row.values] * num_samples_per_state, columns=steady_state_df.columns)

        # Add timestamp
        segment_times = [current_time + i * time_delta for i in range(num_samples_per_state)]
        state_segment.insert(0, 'Timestamp', segment_times)

        # Add noise to relevant columns
        for col in columns_to_noise:
            if col in state_segment.columns:
                # Calculate standard deviation for noise based on the value and noise_level_percent
                # Ensure noise is not absolute for values close to zero, use a floor or min_std_dev
                std_dev = np.maximum(np.abs(state_segment[col].mean()) * noise_level_percent, 1e-6) # min_std_dev to prevent 0 noise
                noise = np.random.normal(0, std_dev, num_samples_per_state)
                state_segment[col] = state_segment[col] + noise
        
        time_series_data.append(state_segment)
        current_time = segment_times[-1] + time_delta # Advance time for the next segment

    return pd.concat(time_series_data, ignore_index=True)

if __name__ == "__main__":
    input_csv_path = 'waterSolventsSim.csv'
    output_csv_path = 'distillation_timeseries_data.csv'

    try:
        steady_state_data = pd.read_csv(input_csv_path)
    except FileNotFoundError:
        print(f"Error: The file '{input_csv_path}' was not found.")
        exit()

    # Generate time-series data
    # You can adjust these parameters as needed
    timeseries_df = generate_timeseries_data(
        steady_state_data,
        duration_per_state_minutes=30,  # Each steady state persists for 30 minutes
        sampling_interval_seconds=60,   # Data point every 60 seconds (1 minute)
        noise_level_percent=0.005       # 0.5% noise level
    )

    # Save the generated time-series data
    timeseries_df.to_csv(output_csv_path, index=False)
    print(f"Time-series data generated and saved to '{output_csv_path}'")

