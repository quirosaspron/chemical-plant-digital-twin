     1 import pandas as pd
     2 import numpy as np
     3 import torch
     4 import torch.nn as nn
     5 from torch.utils.data import Dataset, DataLoader
     6 from sklearn.preprocessing import MinMaxScaler
     7 import os
     8
     9 # --- 0. Configuration and Hyperparameters ---
    10 # These are parameters you'll want to experiment with!
    11 # They define the model's structure and how it learns.
    12 class Config:
    13     # Data parameters
    14     input_csv_path = 'distillation_timeseries_data_v2.csv' # Use the more realistic data
    15     target_column = 'Distillation - Temperature (C)'
    16
    17     # Features to use for training.
    18     # Ensure these match your CSV column names exactly.
    19     # Include both inputs and potentially past values of the target itself.
    20     feature_columns = [
    21         'Reflux ratio', 'Boil-up ratio', 'C-Duty - Energy Flow (kW)',
    22         'Distillation - Temperature (C)' # Including target itself as a feature for sequence modeling
    23     ]
    24
    25     # How many past time steps the model should look at to make a prediction
    26     # This is critical for capturing dynamics.
    27     sequence_length = 60 # e.g., look at the past 60 samples (10 minutes if sampling is 10s)
    28
    29     # Training parameters
    30     train_split_ratio = 0.7 # 70% for training, remaining for validation and testing
    31     validation_split_ratio = 0.15 # 15% for validation, 15% for testing
    32
    33     batch_size = 64
    34     learning_rate = 0.001
    35     num_epochs = 50
    36
    37     # Model architecture parameters
    38     input_size = len(feature_columns) # Number of features used as input
    39     hidden_size = 128 # Number of features in the hidden state of the GRU
    40     num_layers = 2 # Number of GRU layers to stack
    41     output_size = 1 # We are predicting a single value: Temperature
    42
    43     # Device for training (GPU if available, else CPU)
    44     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    45
    46 config = Config()
    47
    48 print(f"Using device: {config.device}")
    49
    50 # --- 1. Data Loading and Preprocessing ---
    51 # This section handles reading your CSV, normalizing data, and creating sequences.
    52
    53 def create_sequences(data, sequence_length):
    54     """
    55     Creates sequences of data for the GRU model.
    56     Each sequence will be of 'sequence_length'.
    57
    58     Args:
    59         data (np.array): The input data (features and target).
    60         sequence_length (int): The number of time steps in each input sequence.
    61
    62     Returns:
    63         tuple: (input_sequences, target_values)
    64                input_sequences: np.array of shape (num_sequences, sequence_length, num_features)
    65                target_values: np.array of shape (num_sequences, 1)
    66     """
    67     xs, ys = [], []
    68     for i in range(len(data) - sequence_length):
    69         ### YOUR CODE HERE ###
    70         # Extract a sequence of 'sequence_length' from 'data' starting at index 'i'.
    71         # This sequence will be your 'x' (input_sequence).
    72
    73         # The target 'y' should be the target_column value at the step immediately
    74         # following the end of your input sequence (i.e., at index 'i + sequence_length').
    75         # Remember, we're trying to predict the next temperature.
    76
    77         # Append the extracted x and y to the respective lists.
    78         # Hint: 'data' contains all features, including the target.
    79         # Ensure 'y' is just the target temperature for the *next* step.
    80         ### END YOUR CODE ###
    81         pass # Remove this 'pass' once you add your code
    82     return np.array(xs), np.array(ys)
    83
    84 # Load the data
    85 if not os.path.exists(config.input_csv_path):
    86     print(f"Error: Input CSV file not found at {config.input_csv_path}")
    87     print("Please make sure 'distillation_timeseries_data_v2.csv' is in the current directory.")
    88     exit()
    89
    90 df = pd.read_csv(config.input_csv_path)
    91
    92 # Extract features and target
    93 features_df = df[config.feature_columns]
    94 target_df = df[[config.target_column]] # Keep as DataFrame for scaler
    95
    96 # Normalize features
    97 # It's crucial to fit the scaler ONLY on the training data to avoid data leakage!
    98 # For now, we'll scale the whole dataset, but in a real scenario, you'd split first.
    99 scaler_features = MinMaxScaler(feature_range=(0, 1))
   100 scaled_features = scaler_features.fit_transform(features_df)
   101
   102 # Normalize target (temperature) separately if you only predict temperature
   103 # This allows inverse transforming the prediction more easily.
   104 scaler_target = MinMaxScaler(feature_range=(0, 1))
   105 scaled_target = scaler_target.fit_transform(target_df)
   106
   107 # Combine scaled features and target into one array for sequence creation
   108 # The target column must be present in `scaled_features` if you want the model
   109 # to potentially use past target values as part of its input sequence.
   110 # Assuming 'Distillation - Temperature (C)' is the last column in feature_columns for simplicity
   111 scaled_data = np.hstack((scaled_features, scaled_target[:, -1:])) # Ensure target is also included as feature
   112
   113 # Replace the target column with the correctly scaled target in scaled_data
   114 # This is a bit tricky if target_column is already in feature_columns.
   115 # A simpler approach for combined scaling for sequence creation:
   116 # Just make sure config.feature_columns correctly orders the data for `scaled_features`
   117 # and then pick the last column of scaled_features for target.
   118
   119 # Let's adjust create_sequences to explicitly take features and targets separately after scaling.
   120 X_scaled = scaler_features.fit_transform(features_df)
   121 y_scaled = scaler_target.fit_transform(target_df)
   122
   123 # We need to construct sequences where the LAST column of X is the temperature,
   124 # and y is the *next* temperature.
   125 # Let's modify create_sequences to take X and y.
   126
   127 def create_sequences_v2(features, targets, sequence_length):
   128     xs, ys = [], []
   129     for i in range(len(features) - sequence_length):
   130         ### YOUR CODE HERE ###
   131         # x_seq should be 'sequence_length' steps of 'features'
   132         # y_val should be the 'targets' value at the step immediately following the sequence
   133         # (i.e., at index 'i + sequence_length')
   134         ### END YOUR CODE ###
   135         pass # Remove this 'pass'
   136     return np.array(xs), np.array(ys)
   137
   138 X_sequences, y_targets = create_sequences_v2(X_scaled, y_scaled, config.sequence_length)
   139
   140 # Convert to PyTorch tensors
   141 X_tensor = torch.tensor(X_sequences, dtype=torch.float32)
   142 y_tensor = torch.tensor(y_targets, dtype=torch.float32)
   143
   144 # Calculate split indices
   145 total_samples = len(X_tensor)
   146 train_size = int(total_samples * config.train_split_ratio)
   147 val_size = int(total_samples * config.validation_split_ratio)
   148 test_size = total_samples - train_size - val_size
   149
   150 # Split data into training, validation, and test sets (chronologically)
   151 X_train, y_train = X_tensor[:train_size], y_tensor[:train_size]
   152 X_val, y_val = X_tensor[train_size:train_size + val_size], y_tensor[train_size:train_size + val_size]
   153 X_test, y_test = X_tensor[train_size + val_size:], y_tensor[train_size + val_size:]
   154
   155 # Create PyTorch Dataset class
   156 class TimeSeriesDataset(Dataset):
   157     def __init__(self, X, y):
   158         self.X = X
   159         self.y = y
   160
   161     def __len__(self):
   162         return len(self.X)
   163
   164     def __getitem__(self, idx):
   165         return self.X[idx], self.y[idx]
   166
   167 train_dataset = TimeSeriesDataset(X_train, y_train)
   168 val_dataset = TimeSeriesDataset(X_val, y_val)
   169 test_dataset = TimeeriesDataset(X_test, y_test) # Typo fixed from 'TimeSeriesDataset' to 'test_dataset'
   170
   171 # Create DataLoaders
   172 train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
   173 val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)
   174 test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)
   175
   176
   177 # --- 2. GRU Model Definition ---
   178 class GRUModel(nn.Module):
   179     def __init__(self, input_size, hidden_size, num_layers, output_size):
   180         super(GRUModel, self).__init__()
   181         self.hidden_size = hidden_size
   182         self.num_layers = num_layers
   183
   184         ### YOUR CODE HERE ###
   185         # Define the GRU layer.
   186         # Use nn.GRU. Remember to set 'batch_first=True'.
   187         # Hint: input_size, hidden_size, num_layers are provided in config.
   188
   189         # Define a fully connected layer to map the GRU's output
   190         # (which has 'hidden_size' dimensions) to your desired 'output_size'
   191         # (which is 1 for predicting a single temperature value).
   192         ### END YOUR CODE ###
   193
   194     def forward(self, x):
   195         # x shape: (batch_size, sequence_length, input_size)
   196
   197         ### YOUR CODE HERE ###
   198         # Initialize the hidden state for the GRU.
   199         # It should be a tensor of zeros with shape (num_layers, batch_size, hidden_size).
   200         # Ensure it's on the correct device (config.device).
   201
   202         # Pass the input 'x' and the initial hidden state through the GRU layer.
   203         # The GRU returns two outputs: output and hidden_state. You primarily need 'output'.
   204
   205         # Take the output from the last time step of the GRU's output.
   206         # If batch_first=True, output shape is (batch_size, seq_len, hidden_size).
   207         # You want the features from the last sequence element: output[:, -1, :]
   208
   209         # Pass this last time step's output through the fully connected layer.
   210         ### END YOUR CODE ###
   211         pass # Remove this 'pass'
   212
   213 # Instantiate the model
   214 model = GRUModel(config.input_size, config.hidden_size, config.num_layers, config.output_size).to(config.device)
   215
   216 # --- 3. Loss Function and Optimizer ---
   217 criterion = nn.MSELoss() # Mean Squared Error is a good default for regression
   218 optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
   219
   220 # --- 4. Training Function ---
   221 def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs, device):
   222     best_val_loss = float('inf')
   223
   224     for epoch in range(num_epochs):
   225         model.train() # Set model to training mode
   226         train_loss = 0
   227         for batch_idx, (X_batch, y_batch) in enumerate(train_loader):
   228             X_batch, y_batch = X_batch.to(device), y_batch.to(device)
   229
   230             ### YOUR CODE HERE ###
   231             # 1. Zero the gradients.
   232
   233             # 2. Forward pass: Get predictions from the model.
   234
   235             # 3. Calculate the loss.
   236
   237             # 4. Backward pass: Compute gradients.
   238
   239             # 5. Optimizer step: Update model weights.
   240             ### END YOUR CODE ###
   241             train_loss += loss.item()
   242
   243         avg_train_loss = train_loss / len(train_loader)
   244
   245         # Validation phase
   246         model.eval() # Set model to evaluation mode
   247         val_loss = 0
   248         with torch.no_grad(): # Disable gradient calculations during validation
   249             for X_batch, y_batch in val_loader:
   250                 X_batch, y_batch = X_batch.to(device), y_batch.to(device)
   251
   252                 ### YOUR CODE HERE ###
   253                 # 1. Forward pass: Get predictions.
   254
   255                 # 2. Calculate the loss.
   256                 ### END YOUR CODE ###
   257                 val_loss += loss.item()
   258
   259         avg_val_loss = val_loss / len(val_loader)
   260
   261         print(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}')
   262
   263         # Save the best model
   264         if avg_val_loss < best_val_loss:
   265             best_val_loss = avg_val_loss
   266             torch.save(model.state_dict(), 'best_gru_model.pth')
   267             print(f"--> Saved best model with validation loss: {best_val_loss:.4f}")
   268
   269 # --- 5. Main Execution ---
   270 if __name__ == "__main__":
   271     print("Starting GRU model training...")
   272     train_model(model, train_loader, val_loader, criterion, optimizer, config.num_epochs, config.device)
   273     print("Training complete.")
   274
   275     # --- 6. Evaluation on Test Set ---
   276     # Load the best model
   277     model.load_state_dict(torch.load('best_gru_model.pth'))
   278     model.eval() # Set to evaluation mode
   279
   280     test_loss = 0
   281     predictions = []
   282     actuals = []
   283
   284     with torch.no_grad():
   285         for X_batch, y_batch in test_loader:
   286             X_batch, y_batch = X_batch.to(config.device), y_batch.to(config.device)
   287             outputs = model(X_batch)
   288             loss = criterion(outputs, y_batch)
   289             test_loss += loss.item()
   290
   291             predictions.extend(outputs.cpu().numpy())
   292             actuals.extend(y_batch.cpu().numpy())
   293
   294     avg_test_loss = test_loss / len(test_loader)
   295     print(f'Test Loss: {avg_test_loss:.4f}')
   296
   297     # Optionally, inverse transform the predictions and actuals to original scale
   298     # and plot them to visualize performance.
   299     # Note: scaler_target was fitted on the entire target_df, consider refitting only on train_target_df
   300     # For plotting:
   301     # predictions_orig = scaler_target.inverse_transform(np.array(predictions).reshape(-1, 1))
   302     # actuals_orig = scaler_target.inverse_transform(np.array(actuals).reshape(-1, 1))
   303
   304     # print("\nExample Predictions vs Actuals (scaled):")
   305     # for i in range(10):
   306     #     print(f"Predicted: {predictions[i][0]:.4f}, Actual: {actuals[i][0]:.4f}")
