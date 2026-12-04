"""Export the FastAPI OpenAPI schema to contracts/openapi.json."""
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
API_DIR = os.path.join(PROJECT_ROOT, "apps", "api")
CONTRACTS_DIR = os.path.join(PROJECT_ROOT, "contracts")

sys.path.insert(0, API_DIR)

from app.main import app  # noqa: E402


def main() -> None:
    os.makedirs(CONTRACTS_DIR, exist_ok=True)
    schema = app.openapi()
    out_path = os.path.join(CONTRACTS_DIR, "openapi.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2)
    print(f"Exported OpenAPI schema ({len(schema.get('paths', {}))} paths) -> {out_path}")


if __name__ == "__main__":
    main()
