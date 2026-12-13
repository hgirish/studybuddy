import os
from pathlib import Path
from dotenv import load_dotenv

# .parent is 'api/', .parent.parent is your root directory
env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(env_path)


POSTGRES_URL = os.getenv("POSTGRES_URL")
print(f"POSTGRES_URL: {POSTGRES_URL}")
