import pandas as pd
import numpy as np
import xgboost as xgb
import os

def generate_mock_data():
    """Generates mock retail data if Kaggle data isn't downloaded yet."""
    print("Generating mock retail data...")
    dates = pd.date_range(start='2023-01-01', end='2023-12-31')
    df = pd.DataFrame({'Date': dates})
    df['DayOfWeek'] = df['Date'].dt.dayofweek
    df['Month'] = df['Date'].dt.month
    df['Promo_Depth'] = np.random.choice([0, 10, 20, 30], size=len(df))
    # Base sales + seasonality + promo boost
    df['Sales'] = 5000 + (df['Month'] * 100) + (df['Promo_Depth'] * 150) + np.random.normal(0, 200, len(df))
    return df

def train_model():
    df = generate_mock_data()
    
    # Feature matrix and target
    X = df[['DayOfWeek', 'Month', 'Promo_Depth']]
    y = df['Sales']
    
    # Train XGBoost regressor
    model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5)
    model.fit(X, y)
    
    # Save model
    os.makedirs('model', exist_ok=True)
    model.save_model('model/retail_xgb.json')
    print("Model trained and saved to model/retail_xgb.json")

if __name__ == "__main__":
    train_model()
