import runpod
from src.vllm_handler import VLLMHandler
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize the handler
try:
    handler = VLLMHandler()
    logger.info("vLLM Handler initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize handler: {e}")
    raise

# Start the serverless worker
if __name__ == "__main__":
    runpod.serverless.start({"handler": handler.handle_request})