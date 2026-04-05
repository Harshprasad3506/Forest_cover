import os
import logging
from preprocess import DataProcessor
from trainer import ForestTrainer

# Set up logging to both console and file
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler("logs/system.log"),
        logging.StreamHandler()
    ]
)

def run_production_pipeline():
    DATA_PATH = "data/train.csv"
    MODEL_SAVE_PATH = "models/forest_model_v1.pkl"

    if not os.path.exists(DATA_PATH):
        logging.error(f"Data file not found at {DATA_PATH}. Please upload train.csv to data/ folder.")
        return

    try:
        # Initialize components
        processor = DataProcessor()
        trainer = ForestTrainer()

        # Step 1: Preprocess
        logging.info("Step 1: Preprocessing Data...")
        X_train, X_test, y_train, y_test = processor.prepare_data(DATA_PATH)

        # Step 2: Train
        logging.info("Step 2: Training Model...")
        trainer.train(X_train, y_train)

        # Step 3: Evaluate
        logging.info("Step 3: Evaluating Performance...")
        accuracy, report = trainer.evaluate(X_test, y_test)
        logging.info(f"Final Accuracy: {accuracy:.4f}")
        print("\nDetailed Classification Report:\n", report)

        # Step 4: Save
        trainer.save(MODEL_SAVE_PATH)
        logging.info("Pipeline executed successfully.")

    except Exception as e:
        logging.error(f"Pipeline crashed: {e}", exc_info=True)

if __name__ == "__main__":
    run_production_pipeline()
