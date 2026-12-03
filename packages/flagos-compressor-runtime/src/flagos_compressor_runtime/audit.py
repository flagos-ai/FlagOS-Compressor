import json
import os
from pathlib import Path
import time


def emit(event, **fields):
    directory = os.getenv("FLAGOS_COMPRESSOR_AUDIT_DIR")
    if directory:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        with (path / f"runtime-{os.getpid()}.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    {"event": event, "pid": os.getpid(), "time": time.time(), **fields}
                )
                + "\n"
            )
