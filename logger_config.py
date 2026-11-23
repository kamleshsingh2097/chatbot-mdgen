import logging
import os

LOG_PATH=os.path.dirname(os.path.abspath(__file__))

def get_logger(name: str):
    logger = logging.getLogger(name)

    
    if not logger.handlers:
        logger.setLevel(logging.DEBUG)

        file_handler = logging.FileHandler(LOG_PATH+"/ai_logger.log")

        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )

        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
