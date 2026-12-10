"""Convert the prepared LT-OPD-14K release to OPSA's JSONL manifest."""

import json
import os


def convert_lt(args):
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(args.parquet)
    fields = ["sample_uid", "prompt", "images", "route_query", "answer"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".jsonl.tmp")
    if args.output.exists():
        raise FileExistsError(args.output)
    count = 0
    try:
        with temporary.open("x", encoding="utf-8") as dest:
            for batch in parquet.iter_batches(columns=fields):
                for row in batch.to_pylist():
                    image, = row["images"]
                    image_path = args.parquet.resolve().parent / image["path"]
                    if not image_path.is_file():
                        raise FileNotFoundError(f"Prepare the verified image shards first: {image_path}")
                    raw, = row["prompt"]
                    before, after = raw["content"].split("<image>")
                    content = [{"type": "text", "text": before}] if before.strip() else []
                    content += [{"type": "image"}, {"type": "text", "text": after.lstrip("\n")}]
                    sample = {
                        "id": row["sample_uid"],
                        "image": os.path.relpath(image_path, args.output.resolve().parent),
                        "query": row["route_query"]["canonical_text"],
                        "messages": [{"role": raw["role"], "content": content}],
                        "assistant_prefix": "<answer>",
                        "answer": row["answer"] + "</answer>",
                    }
                    dest.write(json.dumps(sample, ensure_ascii=False) + "\n")
                    count += 1
        if count != 14000:
            raise ValueError(f"Expected 14,000 LT-OPD-14K rows, got {count}")
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)
