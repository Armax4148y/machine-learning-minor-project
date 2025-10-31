import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# --- Configuration ---
# Filepath to your dataset
FILE_PATH = 'Netflix_stock_data.csv'
# What percentage of data to use for testing
TEST_SIZE = 0.2
# The column we want to predict
TARGET_COLUMN = 'Close'

def load_and_preprocess_data(filepath):
    """
    Loads the CSV, parses dates, sorts, and performs feature engineering.
    """
    print(f"Loading data from {filepath}...")
    # Load data
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        print("Please make sure 'Netflix_stock_data.csv' is in the same directory as this script.")
        return None, None

    # --- Preprocessing ---
    # 1. Convert 'Date' column to datetime objects
    # The format %d-%m-%Y matches dates like '23-05-2002'
    df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y')
    
    # 2. Sort by date. This is CRITICAL for time-series data.
    df.sort_values(by='Date', inplace=True)
    
    # 3. Handle any potential missing values (just in case)
    df.dropna(inplace=True)
    
    # 4. Reset index after sorting and dropping
    df.reset_index(drop=True, inplace=True)

    print("Data loaded and sorted. Starting feature engineering...")

    # --- Feature Engineering ---
    # We will predict today's 'Close' price using:
    # 1. Date components (Year, Month, Day)
    # 2. Lagged features (yesterday's prices)
    
    # 1. Extract Date components
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Day'] = df['Date'].dt.day

    # 2. Create lagged features
    # 'shift(1)' takes the value from the previous row
    features_to_lag = ['Close', 'Open', 'High', 'Low', 'Volume']
    for col in features_to_lag:
        df[f'Prev_{col}'] = df[col].shift(1)

    # The first row will have NaN for 'Prev_' features, so we must drop it.
    df.dropna(inplace=True)
    
    if df.empty:
        print("Error: No data left after preprocessing. Check data file.")
        return None, None
        
    print("Feature engineering complete.")
    
    # --- Define Features (X) and Target (y) ---
    
    # Our features are the date components and the lagged (previous day) values
    feature_list = [
        'Year', 'Month', 'Day',
        'Prev_Close', 'Prev_Open', 'Prev_High', 'Prev_Low', 'Prev_Volume'
    ]
    
    # Our target is the 'Close' price for the *current* day
    X = df[feature_list]
    y = df[TARGET_COLUMN]
    
    return X, y

def train_and_evaluate_model(X, y):
    """
    Splits data, trains a RandomForest model, and evaluates its performance.
    """
    print("Splitting data into training and testing sets...")
    
    # --- Split the Data ---
    # For time-series, we MUST NOT shuffle the data.
    # We train on the past (older data) and test on the future (newer data).
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=TEST_SIZE, 
        shuffle=False
    )

    print(f"Training set size: {len(X_train)} samples")
    print(f"Testing set size: {len(X_test)} samples")

    # --- Train the Model ---
    print("Training the RandomForestRegressor model...")
    # n_estimators=100 means we use 100 "trees" in our forest.
    # random_state=42 ensures our results are reproducible.
    # n_jobs=-1 uses all available CPU cores to speed up training.
    model = RandomForestRegressor(
        n_estimators=100, 
        random_state=42, 
        n_jobs=-1,
        oob_score=True # Use out-of-bag samples to estimate R^2 on unseen data.
    )
    
    model.fit(X_train, y_train)
    print("Model training complete.")
    print(f"Model Out-of-Bag (OOB) Score: {model.oob_score_:.4f}")

    # --- Evaluate the Model ---
    print("Evaluating model on the test set...")
    y_pred = model.predict(X_test)

    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("\n--- Model Evaluation Results ---")
    print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
    print(f"R-squared (R²) Score:           {r2:.4f}")
    print("----------------------------------\n")
    print("RMSE: Lower is better. This is the average error in dollars.")
    print("R²: Closer to 1.0 is better. This means the model explains the variance well.")

    # --- Show Feature Importance ---
    print("\n--- Feature Importance ---")
    importances = model.feature_importances_
    feature_importance_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False)
    
    print(feature_importance_df)
    print("--------------------------\n")
    
    # --- Show Some Predictions ---
    print("--- Sample Predictions (first 15 from test set) ---")
    results_df = pd.DataFrame({
        'Actual_Close': y_test,
        'Predicted_Close': y_pred
    })
    results_df['Error'] = results_df['Actual_Close'] - results_df['Predicted_Close']
    
    print(results_df.head(15).to_string())
    print("-------------------------------------------------")

# --- Main execution ---
if __name__ == "__main__":
    # 1. Load and process data
    X_features, y_target = load_and_preprocess_data(FILE_PATH)
    
    # 2. If data loaded successfully, train and evaluate
    if X_features is not None and y_target is not None:
        train_and_evaluate_model(X_features, y_target)
