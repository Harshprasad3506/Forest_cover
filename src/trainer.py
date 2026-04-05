import logging
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

class ForestTrainer:
    def __init__(self):
        # Production hyper-parameters for high-dimensional tabular data
        self.model = XGBClassifier(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=10,
            subsample=0.8,
            colsample_bytree=0.8,
            objective='multi:softmax',
            num_class=7,
            tree_method='hist',
            n_jobs=-1,
            random_state=42
        )

    def train(self, X_train, y_train):
        logging.info("Training Forest Cover model (XGBoost)...")
        self.model.fit(X_train, y_train)
        logging.info("Model training complete.")

    def evaluate(self, X_test, y_test):
        preds = self.model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        report = classification_report(y_test, preds)
        return acc, report

    def save(self, path):
        joblib.dump(self.model, path)
        logging.info(f"Artifact saved to {path}")
