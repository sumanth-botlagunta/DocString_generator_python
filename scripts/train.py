import os
import sys
import logging

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.trainer import ModelTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    try:
        logger.info("Starting model training pipeline...")

        # Initialize trainer
        logger.info("Initializing ModelTrainer...")
        trainer = ModelTrainer(config_path="configs/default_config.yaml")

        # Load datasets
        logger.info("Loading datasets...")
        trainer.load_datasets()
        logger.info("Datasets loaded successfully.")

        # Load model
        logger.info("Loading pre-trained model...")
        trainer.load_model()
        logger.info("Model loaded successfully.")

        # Build trainer
        logger.info("Building Seq2SeqTrainer...")
        trainer.build_trainer()
        logger.info("Trainer built successfully.")

        # Start training
        logger.info("Starting training...")
        trainer.train()
        logger.info("Training completed successfully.")

        # Save model
        logger.info("Saving trained model...")
        trainer.save_model()
        logger.info("Model saved successfully.")

        logger.info("Training pipeline completed!")

    except Exception as e:
        logger.error(f"Error during training: {str(e)}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
