
import pandas as pd
import numpy as np

def generate_timeseries_data_v2(
    steady_state_df,
    duration_per_state_minutes=30,
    sampling_interval_seconds=60,
    noise_level_percent=0.005,
    time_constant_temp_sec=300,  # Time constant for temperature (e.g., 5 minutes)
    dead_time_temp_sec=60        # Dead time for temperature (e.g., 1 minute)
):
    """
    Generates time-series data from steady-state simulation results, incorporating
    first-order dynamic responses for temperature and adding noise.

    Args:
        steady_state_df (pd.DataFrame): DataFrame containing steady-state data.
        duration_per_state_minutes (int): How long (in minutes) each steady state
                                          should theoretically persist in the time-series data.
        sampling_interval_seconds (int): The interval (in seconds) between consecutive
                                         data points in the time series.
        noise_level_percent (float): Percentage of the absolute value of each data point
                                     to use as the standard deviation for Gaussian noise.
        time_constant_temp_sec (int): Time constant in seconds for the first-order response of temperature.
        dead_time_temp_sec (int): Dead time in seconds for the temperature response.

    Returns:
        pd.DataFrame: A new DataFrame containing the generated time-series data.
    """

    time_series_data = []
    
    # Define columns to apply noise to
    columns_to_noise = [
        'Reflux ratio', 'Boil-up ratio', 'Distillation - Temperature (C)',
        'Distillation - Molar Fraction (Mixture) / Acetone \\(\\)',
        'Distillation - Molar Fraction (Mixture) / Ethanol \\(\\)',
        'Distillation - Molar Fraction (Mixture) / Methanol \\(\\)',
        'Distillation - Molar Fraction (Mixture) / Water \\(\\)',
        'Bottom - Molar Fraction (Mixture) / Acetone \\(\\)',
        'Bottom - Molar Fraction (Mixture) / Ethanol \\(\\)',
        'Bottom - Molar Fraction (Mixture) / Methanol \\(\\)',
        'Bottom - Molar Fraction (Mixture) / Water \\(\\)',
        'C-Duty - Energy Flow (kW)', 'R-duty - Energy Flow (kW)'
    ]
    
    # Identify the key output variable for dynamic response
    temp_column = 'Distillation - Temperature (C)'

    # Generate a time index for each steady state segment
    num_samples_per_state = int(duration_per_state_minutes * 60 / sampling_interval_seconds)
    time_delta = pd.to_timedelta(sampling_interval_seconds, unit='s')
    
    current_time = pd.Timestamp('2024-01-01 00:00:00') # Starting time for the simulation

    # Initialize previous state for dynamic calculation
    prev_state_values = steady_state_df.iloc[0].copy()
    prev_state_values['Timestamp'] = current_time # dummy timestamp for previous state

    for index, current_steady_state_row in steady_state_df.iterrows():
        segment_df = pd.DataFrame(columns=steady_state_df.columns.tolist() + ['Timestamp'])
        
        # Calculate time points for the current segment
        segment_times = [current_time + i * time_delta for i in range(num_samples_per_state)]
        segment_df['Timestamp'] = segment_times

        # Determine the initial values for the dynamic response
        if index == 0:
            initial_temp = current_steady_state_row[temp_column]
            initial_values = current_steady_state_row.copy()
        else:
            initial_temp = prev_state_values[temp_column]
            initial_values = prev_state_values.copy()


        # Apply dynamic response for temperature
        target_temp = current_steady_state_row[temp_column]
        
        for i in range(num_samples_per_state):
            current_elapsed_time = i * sampling_interval_seconds
            
            # For dead time, the response only starts after dead_time_temp_sec
            if current_elapsed_time <= dead_time_temp_sec:
                dynamic_temp = initial_temp
            else:
                effective_time = current_elapsed_time - dead_time_temp_sec
                # First-order response formula: y(t) = y_initial + (y_final - y_initial) * (1 - exp(-t/tau))
                dynamic_temp = initial_temp + (target_temp - initial_temp) * (1 - np.exp(-effective_time / time_constant_temp_sec))
            
            segment_df.loc[i, temp_column] = dynamic_temp

            # For other columns, we can assume a direct step change or a very fast dynamic
            # For now, let's make them transition linearly for simplicity over the segment or just step to new value after dead time
            # For this iteration, let's make other parameters take on the new steady state value after dead time, or initial value before.
            for col in steady_state_df.columns:
                if col not in [temp_column, 'Timestamp']:
                    if current_elapsed_time <= dead_time_temp_sec:
                        segment_df.loc[i, col] = initial_values[col]
                    else:
                        segment_df.loc[i, col] = current_steady_state_row[col]

        # Now apply noise to all relevant columns, AFTER dynamics are calculated
        for col in columns_to_noise:
            if col in segment_df.columns:
                # Calculate standard deviation for noise based on the value and noise_level_percent
                # Use mean of the segment's actual values for std_dev calculation where possible
                std_dev = np.maximum(np.abs(segment_df[col].mean()) * noise_level_percent, 1e-6)
                noise = np.random.normal(0, std_dev, num_samples_per_state)
                segment_df[col] = segment_df[col] + noise
        
        time_series_data.append(segment_df)
        current_time = segment_times[-1] + time_delta # Advance time for the next segment
        prev_state_values = current_steady_state_row.copy() # Update previous state for next iteration

    return pd.concat(time_series_data, ignore_index=True)

if __name__ == "__main__":
    input_csv_path = 'waterSolventsSim.csv'
    output_csv_path_v2 = 'distillation_timeseries_data_v2.csv'

    try:
        steady_state_data = pd.read_csv(input_csv_path)
    except FileNotFoundError:
        print(f"Error: The file '{input_csv_path}' was not found.")
        exit()

    # Generate time-series data with dynamic responses
    timeseries_df_v2 = generate_timeseries_data_v2(
        steady_state_data,
        duration_per_state_minutes=30,  # Each steady state transition and hold for 30 minutes
        sampling_interval_seconds=10,   # Data point every 10 seconds for finer dynamics
        noise_level_percent=0.002,      # Reduced noise level to better observe dynamics
        time_constant_temp_sec=300,     # Temperature time constant (5 minutes)
        dead_time_temp_sec=60           # Temperature dead time (1 minute)
    )

    # Save the generated time-series data
    timeseries_df_v2.to_csv(output_csv_path_v2, index=False)
    print(f"Dynamic time-series data generated and saved to '{output_csv_path_v2}'")

