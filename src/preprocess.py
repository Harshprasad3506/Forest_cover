import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class DataProcessor:
    def __init__(self):
        self.scaler = StandardScaler()

    def engineer_features(self, df):
        """Production-level feature engineering for spatial data."""
        # Calculate Euclidean distance to Hydrology
        df['Euc_Distance_To_Hydrology'] = np.sqrt(
            df['Horizontal_Distance_To_Hydrology']**2 + 
            df['Vertical_Distance_To_Hydrology']**2
        )
        # Combine Hillshades into an aggregate index
        df['Avg_Hillshade'] = (df['Hillshade_9am'] + df['Hillshade_Noon'] + df['Hillshade_3pm']) / 3
        # Interaction between Elevation and Vertical distance to water
        df['Elevation_Water_Diff'] = df['Elevation'] - df['Vertical_Distance_To_Hydrology']
        return df

    def prepare_data(self, file_path):
        df = pd.read_csv(file_path)
        if 'Id' in df.columns:
            df = df.drop('Id', axis=1)
            
        df = self.engineer_features(df)
        X = df.drop('Cover_Type', axis=1)
        y = df['Cover_Type'] - 1  # Standardize labels to 0-6 for XGBoost
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Numeric columns to scale
        cols_to_scale = [
            'Elevation', 'Aspect', 'Slope', 'Horizontal_Distance_To_Hydrology', 
            'Vertical_Distance_To_Hydrology', 'Horizontal_Distance_To_Roadways',
            'Hillshade_9am', 'Hillshade_Noon', 'Hillshade_3pm', 
            'Horizontal_Distance_To_Fire_Points', 'Euc_Distance_To_Hydrology', 
            'Avg_Hillshade', 'Elevation_Water_Diff'
        ]
        
        X_train[cols_to_scale] = self.scaler.fit_transform(X_train[cols_to_scale])
        X_test[cols_to_scale] = self.scaler.transform(X_test[cols_to_scale])
        
        return X_train, X_test, y_train, y_test
