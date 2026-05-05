import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# Reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Load data
exercise_df = pd.read_csv("exercise.csv")
calories_df = pd.read_csv("calories.csv")

# Merge datasets
df = pd.merge(exercise_df, calories_df, on="User_ID")

# Convert gender to numbers
df["Gender"] = df["Gender"].map({"male": 0, "female": 1})

# Remove missing values
df = df.dropna()

# Input features and target
features = ["Gender", "Age", "Height", "Weight", "Duration", "Heart_Rate", "Body_Temp"]
X = df[features]
y = df["Calories"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert to tensors
X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)

y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)
y_test_tensor = torch.tensor(y_test.values, dtype=torch.float32).view(-1, 1)


# Large DNN with 4 hidden layers
class CaloriesDNN(nn.Module):
    def __init__(self, dropout_rate=0.0):
        super(CaloriesDNN, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(7, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.model(x)


def calculate_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return mse, rmse, r2


def train_and_evaluate(model_name, dropout_rate=0.0, weight_decay=0.0, lr=0.01, epochs=800):
    torch.manual_seed(42)

    model = CaloriesDNN(dropout_rate=dropout_rate)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )

    print("\n" + "=" * 60)
    print(model_name)
    print("=" * 60)

    for epoch in range(epochs):
        model.train()

        predictions = model(X_train_tensor)
        loss = criterion(predictions, y_train_tensor)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 100 == 0:
            print(f"Epoch [{epoch + 1}/{epochs}], Training Loss: {loss.item():.4f}")

    # Evaluation
    model.eval()
    with torch.no_grad():
        train_pred = model(X_train_tensor).numpy()
        test_pred = model(X_test_tensor).numpy()

    train_mse, train_rmse, train_r2 = calculate_metrics(y_train.values, train_pred)
    test_mse, test_rmse, test_r2 = calculate_metrics(y_test.values, test_pred)

    print("\nFinal Results")
    print(f"Train MSE:  {train_mse:.4f}")
    print(f"Train RMSE: {train_rmse:.4f}")
    print(f"Train R²:   {train_r2:.4f}")
    print()
    print(f"Test MSE:   {test_mse:.4f}")
    print(f"Test RMSE:  {test_rmse:.4f}")
    print(f"Test R²:    {test_r2:.4f}")

    return model, train_rmse, test_rmse, test_r2


# --------------------------------------------------
# Experiment 1: Regularization Comparison
# --------------------------------------------------

results = []

model_1, train_rmse_1, test_rmse_1, test_r2_1 = train_and_evaluate(
    model_name="Experiment 1A: Large DNN Only",
    dropout_rate=0.0,
    weight_decay=0.0,
    lr=0.01,
    epochs=800
)
results.append(["Large DNN Only", train_rmse_1, test_rmse_1, test_r2_1])

model_2, train_rmse_2, test_rmse_2, test_r2_2 = train_and_evaluate(
    model_name="Experiment 1B: Large DNN + Dropout",
    dropout_rate=0.15,
    weight_decay=0.0,
    lr=0.01,
    epochs=800
)
results.append(["Large DNN + Dropout", train_rmse_2, test_rmse_2, test_r2_2])

model_3, train_rmse_3, test_rmse_3, test_r2_3 = train_and_evaluate(
    model_name="Experiment 1C: Large DNN + Dropout + Weight Decay",
    dropout_rate=0.15,
    weight_decay=0.0001,
    lr=0.01,
    epochs=800
)
results.append(["Large DNN + Dropout + Weight Decay", train_rmse_3, test_rmse_3, test_r2_3])


# Automatically choose the best model based on lowest test RMSE
models = [
    ("Large DNN Only", model_1, test_rmse_1, test_r2_1),
    ("Large DNN + Dropout", model_2, test_rmse_2, test_r2_2),
    ("Large DNN + Dropout + Weight Decay", model_3, test_rmse_3, test_r2_3)
]

best_name, best_model, best_rmse, best_r2 = min(models, key=lambda x: x[2])

print("\n" + "=" * 60)
print(f"Best model chosen for robustness analysis: {best_name}")
print(f"Best Test RMSE: {best_rmse:.4f}")
print(f"Best Test R²:   {best_r2:.4f}")
print("=" * 60)


# Save Experiment 1 results
experiment_1_df = pd.DataFrame(
    results,
    columns=["Model", "Train RMSE", "Test RMSE", "Test R²"]
)

experiment_1_df.to_csv("experiment_1_regularization_results.csv", index=False)


# --------------------------------------------------
# Experiment 2: Robustness Analysis
# --------------------------------------------------

def test_with_noise(model, noise_feature=None, noise_std=0.0):
    X_noisy = X_test.copy()

    if noise_feature is not None:
        noise = np.random.normal(0, noise_std, size=X_noisy.shape[0])
        X_noisy[noise_feature] = X_noisy[noise_feature] + noise

    X_noisy_scaled = scaler.transform(X_noisy)
    X_noisy_tensor = torch.tensor(X_noisy_scaled, dtype=torch.float32)

    model.eval()
    with torch.no_grad():
        predictions = model(X_noisy_tensor).numpy()

    mse, rmse, r2 = calculate_metrics(y_test.values, predictions)
    return mse, rmse, r2


robustness_tests = [
    ("Normal Test Set", None, 0.0),
    ("Heart Rate Noise", "Heart_Rate", 5.0),
    ("Duration Noise", "Duration", 2.0),
    ("Body Temperature Noise", "Body_Temp", 0.2),
]

print("\n" + "=" * 60)
print("Experiment 2: Robustness Analysis")
print("=" * 60)

robustness_results = []

for test_name, feature, std in robustness_tests:
    mse, rmse, r2 = test_with_noise(best_model, feature, std)

    print(f"\n{test_name}")
    print(f"MSE:  {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R²:   {r2:.4f}")

    robustness_results.append([test_name, mse, rmse, r2])


# Combined noise test
X_combined = X_test.copy()

X_combined["Heart_Rate"] += np.random.normal(0, 5.0, size=X_combined.shape[0])
X_combined["Duration"] += np.random.normal(0, 2.0, size=X_combined.shape[0])
X_combined["Body_Temp"] += np.random.normal(0, 0.2, size=X_combined.shape[0])

X_combined_scaled = scaler.transform(X_combined)
X_combined_tensor = torch.tensor(X_combined_scaled, dtype=torch.float32)

best_model.eval()
with torch.no_grad():
    combined_predictions = best_model(X_combined_tensor).numpy()

combined_mse, combined_rmse, combined_r2 = calculate_metrics(
    y_test.values,
    combined_predictions
)

print("\nCombined Noise")
print(f"MSE:  {combined_mse:.4f}")
print(f"RMSE: {combined_rmse:.4f}")
print(f"R²:   {combined_r2:.4f}")

robustness_results.append(["Combined Noise", combined_mse, combined_rmse, combined_r2])


# Save Experiment 2 results
experiment_2_df = pd.DataFrame(
    robustness_results,
    columns=["Test Type", "MSE", "RMSE", "R²"]
)

experiment_2_df.to_csv("experiment_2_robustness_results.csv", index=False)


print("\nSaved results:")
print("experiment_1_regularization_results.csv")
print("experiment_2_robustness_results.csv")