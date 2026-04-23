import tensorflow as tf
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


class TrafficPredictor:
    """Neural Network for traffic flow prediction."""
    
    def __init__(self, input_features=3):
        """Initialize the traffic prediction model.
        
        Args:
            input_features: Number of input features (default: 3)
        """
        self.model = None
        self.X_test = None
        self.y_test = None
        self.predicted_traffic = None
        self.build_model()
    
    def build_model(self):
        """Build the neural network architecture."""
        self.model = tf.keras.Sequential([
            tf.keras.layers.Dense(16, activation='relu', input_shape=(3,)),
            tf.keras.layers.Dense(8, activation='relu'),
            tf.keras.layers.Dense(1)
        ])
        
        self.model.compile(optimizer='adam', loss='mse')
        print("Neural Network model built successfully!")
    
    def load_data(self, csv_path):
        """Load and preprocess traffic dataset.
        
        Args:
            csv_path: Path to the traffic dataset CSV file
            
        Returns:
            X_train, X_test, y_train, y_test: Training and test sets
        """
        data = pd.read_csv(csv_path)
        
        # Features: vehicle_count, avg_speed, queue_length
        X = data[["vehicle_count", "avg_speed", "queue_length"]].values
        
        # Target: next vehicle count (with forward fill for NaN)
        y = data["vehicle_count"].shift(-1).fillna(method='ffill').values
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        self.X_test = X_test
        self.y_test = y_test
        
        print(f"Data loaded! Training samples: {len(X_train)}, Test samples: {len(X_test)}")
        return X_train, X_test, y_train, y_test
    
    def train(self, X_train, y_train, epochs=20, verbose=1):
        """Train the neural network.
        
        Args:
            X_train: Training features
            y_train: Training targets
            epochs: Number of training epochs
            verbose: Verbosity level
        """
        self.model.fit(X_train, y_train, epochs=epochs, verbose=verbose, batch_size=32)
        print("Model training completed!")
    
    def predict(self, X_test):
        """Make predictions on test data.
        
        Args:
            X_test: Test features
            
        Returns:
            predicted_traffic: Predicted traffic flow values
        """
        self.predicted_traffic = self.model.predict(X_test, verbose=0)
        return self.predicted_traffic
    
    def get_mean_prediction(self):
        """Get mean predicted traffic flow.
        
        Returns:
            Mean of predictions
        """
        if self.predicted_traffic is None:
            raise ValueError("No predictions available. Call predict() first.")
        return float(self.predicted_traffic.mean())


if __name__ == "__main__":
    # Example usage
    predictor = TrafficPredictor()
    X_train, X_test, y_train, y_test = predictor.load_data("../dataset/traffic_dataset.csv")
    predictor.train(X_train, y_train, epochs=20)
    predictor.predict(X_test)
    print(f"Mean predicted traffic: {predictor.get_mean_prediction():.2f} vehicles")
