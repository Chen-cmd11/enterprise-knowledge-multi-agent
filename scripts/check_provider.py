import sys
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.llm_client import get_client


def main():
    load_dotenv()
    client = get_client()
    models = client.models.list().data
    print("OK, provider reachable.")
    if models:
        print("sample_model:", models[0].id)


if __name__ == "__main__":
    main()
