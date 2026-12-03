"""Read-only source/cache inventory for EXP-02; does not load models.

Run: python scripts/audit_cmp_a_sources.py --output <inventory.json>
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def audit_sources(root=ROOT):
    records = []
    primary_seen = {name: {} for name in ("mmlu", "gsm8k", "hellaswag")}
    files = [("mmlu", f"data/mmlu/{split}.csv", True) for split in ("train", "valid", "test")]
    files += [("gsm8k", f"data/gsm8k/{split}.jsonl", split in {"train", "test"}) for split in ("train", "test", "train_socratic", "test_socratic", "example_model_solutions")]
    files += [("hellaswag", f"data/hellaswag/data/hellaswag_{split}.jsonl", True) for split in ("train", "val", "test")]
    for dataset, relative_path, primary in files:
        path = root / relative_path
        if not path.is_file():
            records.append({"dataset": dataset, "path": relative_path, "status": "missing"})
            continue
        file_hash = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                file_hash.update(chunk)
        count = 0
        unlabeled = 0
        empty_options = []
        invalid_labels = []
        duplicate_content = []
        seen = {}
        repeated_native_ids = 0
        native_ids = set()
        overlaps = {}
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream) if dataset == "mmlu" else (json.loads(line) for line in stream if line.strip())
            fields = None
            for row in rows:
                count += 1
                if fields is None:
                    fields = list(row)
                if dataset == "mmlu":
                    content = {"question": row["prompt"].strip(), "choices": {key: row[key].strip() for key in "ABCD"}}
                    label = row.get("answer")
                    if any(not row[key].strip() for key in "ABCD"):
                        empty_options.append(count + 1)
                    if label is not None and label.strip().upper() not in set("ABCD"):
                        invalid_labels.append(count + 1)
                elif dataset == "gsm8k":
                    content = {"question": row["question"].strip()}
                    label = row.get("answer", row.get("ground_truth"))
                else:
                    content = {"context": row["ctx"].strip(), "choices": [value.strip() for value in row["endings"]]}
                    label = row.get("label")
                    if label is not None and label not in (0, 1, 2, 3):
                        invalid_labels.append(count)
                    native_id = row.get("ind")
                    repeated_native_ids += native_id in native_ids
                    native_ids.add(native_id)
                if label is None or label == "":
                    unlabeled += 1
                fingerprint = digest(content)
                if fingerprint in seen:
                    duplicate_content.append(count)
                seen[fingerprint] = count
                if primary:
                    previous = primary_seen[dataset].get(fingerprint)
                    if previous and previous != relative_path:
                        overlaps[previous] = overlaps.get(previous, 0) + 1
                    else:
                        primary_seen[dataset][fingerprint] = relative_path
        records.append({
            "dataset": dataset, "path": relative_path, "status": "present",
            "sha256": file_hash.hexdigest(), "bytes": path.stat().st_size,
            "rows": count, "fields": fields, "primary_source": primary,
            "labeled_rows": count - unlabeled, "unlabeled_rows": unlabeled,
            "unique_content": len(seen), "duplicate_content_rows": duplicate_content,
            "cross_source_duplicate_counts": overlaps,
            "empty_option_csv_rows": empty_options, "invalid_label_rows": invalid_labels,
            "repeated_native_ind_rows": repeated_native_ids,
        })
    cache = root / "cache"
    return {
        "inventory_version": "cmp-a-sources-v1", "files": records,
        "cache_files": [str(path.relative_to(root)) for path in sorted(cache.rglob("*")) if path.is_file()] if cache.exists() else [],
        "historical_manifest_files": [str(path.relative_to(root)) for path in sorted(root.rglob("*manifest*.json")) if ".git" not in path.parts and "results" not in path.parts],
        "minimum_unique_labeled_samples_per_dataset": 4075,
        "source_revision_status": "Upstream dataset revisions unavailable; local file SHA256 identifies this inventory",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inventory = audit_sources()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(inventory, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    for source in inventory["files"]:
        print(f"{source['path']}: {source.get('rows', 'missing')} rows, {source.get('labeled_rows', 0)} labeled")
    print(f"cache files: {len(inventory['cache_files'])}; wrote {args.output}")


if __name__ == "__main__":
    main()
