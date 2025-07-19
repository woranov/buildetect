import os

import dotenv

dotenv.load_dotenv()


LABELSTUDIO_HOST = "http://localhost:8080"
LABELSTUDIO_API_KEY = os.environ["LABELSTUDIO_API_KEY"]
