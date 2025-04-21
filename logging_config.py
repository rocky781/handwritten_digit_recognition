import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)

def log_training_start(epochs, batch_size):
    logger.info(f"Starting training with epochs={epochs}, batch_size={batch_size}")

def log_training_end(accuracy):
    logger.info(f"Training completed with accuracy={accuracy:.4f}")

def log_prediction(digit, confidence):
    logger.info(f"Predicted digit={digit}, confidence={confidence:.4f}")
