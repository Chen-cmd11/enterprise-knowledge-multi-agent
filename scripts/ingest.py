import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ingest_service import rebuild_from_data_dir


def main():
    result = rebuild_from_data_dir()
    print(f"Done. Files={result['indexed_files']}, Chunks={result['indexed_chunks']}")
    for d in result["details"]:
        print(f"Indexed {d['file']}: {d['chunks']} chunks, acl_roles={d['acl_roles']}, acl_depts={d['acl_depts']}")


if __name__ == "__main__":
    main()
