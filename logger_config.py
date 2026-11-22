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

r'''
docker build -t rag-knowledge-assistant .

docker run -d \
  --name rag-assistant \
  -p 8001:8000 \
  -e GEMINI_API_KEY="" \
  -v /Users/kamleshsingh/Desktop/python-ai/session27_28/ai_knowledge_assistant/data:/app/data \
  rag-knowledge-assistant
 
docker rm -f rag-assistant               

docker logs -f rag-assistant
'''

r'''
LOCAL UVICORN
localhost:8000
      ↓
Python running directly on Mac


DOCKER
localhost:8001
      ↓
Docker
      ↓
container:8000
      ↓
Uvicorn

That's why you have:

localhost:8000 → your local Uvicorn
localhost:8001 → Docker → container:8000

The container's 8000 is an internal container network port. 
Docker exposes it to your Mac through whatever host port you choose.

'''