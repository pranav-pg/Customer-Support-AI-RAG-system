
from src.logger import setup_logger
from src.config import settings

logger = setup_logger()

logger.info("RAG application initialized.")
logger.warning("This is a sample warning.")
logger.error("This is a sample error.")

print("Application:", settings.app_name)
print("Embedding model:", settings.embedding_model_name)
print("Knowledge base:", settings.knowledge_base_directory)
