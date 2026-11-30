import json
import sys
from dotenv import load_dotenv
from langfuse import get_client

if len(sys.argv) != 3:
    sys.exit("usage: python evals/upload_dataset.py <dataset.jsonl> <dataset-name>")
PATH, DATASET = sys.argv[1], sys.argv[2]

load_dotenv()
langfuse = get_client()

langfuse.create_dataset(
    name=DATASET,
    description="Visa dispute classification: 4 codes + OTHER",
    metadata={"version": "v1", "codes": ["10.4", "12.6", "13.1", "13.3", "OTHER"]},
)

with open(PATH) as f:
    rows = [json.loads(line) for line in f]

for row in rows:
    langfuse.create_dataset_item(
        dataset_name=DATASET,
        id=row["id"],
        input={"complaint": row["complaint"]},
        expected_output={"reason_code": row["expected"]},
        metadata={"category": row["category"], "notes": row["notes"]},
    )

print(f"Uploaded {len(rows)} items to {DATASET}") 
langfuse.flush()