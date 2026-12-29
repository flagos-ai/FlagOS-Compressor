"""Extract pinned code/math training shards into attributed calibration pools."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

parser = argparse.ArgumentParser(__doc__)
parser.add_argument("--source-dir", type=Path, required=True)
parser.add_argument("--source-manifest", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
r = args.source_dir
out = args.output
out.mkdir(parents=True, exist_ok=False)
sources = {
    source["domain"]: source
    for source in json.loads(args.source_manifest.read_text())["sources"]
}
for domain, source in sources.items():
    file = r / (domain + "-" + Path(source["file"]).name)
    hasher = hashlib.sha256()
    with file.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            hasher.update(chunk)
    digest = hasher.hexdigest()
    if file.stat().st_size != source["bytes"] or digest != source["sha256"]:
        raise ValueError("Source shard identity mismatch: " + domain)


def python_rows():
    with gzip.open(r / "python-file-000000000001.json.gz", "rt") as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            yield index, row["content"], {
                k: row[k] for k in ("repo_name", "path", "license")
            }


def math_rows():
    index = 0
    for batch in pq.ParquetFile(
        r / "math-train-00000-of-00114-5a023365406cb9c4.parquet"
    ).iter_batches(batch_size=1024, columns=["text", "url"]):
        for row in batch.to_pylist():
            yield index, row["text"], {"url": row["url"]}
            index += 1


for domain, iterator in [("python", python_rows()), ("math", math_rows())]:
    selected = []
    seen = set()
    for index, text, source in iterator:
        if not 512 <= len(text) <= 200000:
            continue
        digest = hashlib.sha256(text.encode()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        selected.append(
            dict(
                text=text,
                source_row=index,
                text_sha256=digest,
                source=source,
                domain=domain,
            )
        )
        if len(selected) == 4096:
            break
    if len(selected) != 4096:
        raise ValueError("Fewer than 4096 eligible source records: " + domain)
    target = out / (domain + "-pool.jsonl")
    with target.open("x") as stream:
        for row in selected:
            stream.write(json.dumps(row, ensure_ascii=True) + "\n")
    with (out / (domain + "-pool-manifest.json")).open("x") as stream:
        json.dump(
            dict(
                source=sources[domain],
                selection="First 4096 unique source records with 512..200000 Unicode characters; preserve source row and attribution; token sampling is a separate step",
                records=len(selected),
                file=target.name,
                sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
            ),
            stream,
            indent=2,
        )
        stream.write("\n")
    print(
        json.dumps(
            {
                "domain": domain,
                "records": len(selected),
                "bytes": target.stat().st_size,
                "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            }
        ),
        flush=True,
    )
