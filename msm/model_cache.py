"""Check the actual safetensor shards and tokenizer files, without loading a model."""

import json
import struct
from pathlib import Path


def verify_cached_model(repo, revision, *, adapter=False):
    from huggingface_hub import try_to_load_from_cache

    def required(name):
        cached = try_to_load_from_cache(repo, name, revision=revision)
        # The Hub can return a sentinel for a known-absent file, not just None.
        if not isinstance(cached, str) or not Path(cached).is_file():
            raise ValueError(f"Missing cached file: {repo}@{revision}/{name}")
        path = Path(cached)
        if path.stat().st_size == 0:
            raise ValueError(f"Empty cached file: {path}")
        return path

    required("adapter_config.json" if adapter else "config.json")
    required("tokenizer_config.json")
    required("tokenizer.json")
    if adapter:
        names = ["adapter_model.safetensors"]
    else:
        index = try_to_load_from_cache(repo, "model.safetensors.index.json", revision=revision)
        if isinstance(index, str) and Path(index).is_file():
            weights = json.loads(Path(index).read_text())["weight_map"]
            names = sorted(set(weights.values()))
            if not names:
                raise ValueError(f"Empty weight index for {repo}")
        else:
            names = ["model.safetensors"]

    total_bytes = 0
    for name in names:
        path = required(name)
        size = path.stat().st_size
        with path.open("rb") as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                raise ValueError(f"Truncated safetensor header: {path}")
            header_size = struct.unpack("<Q", prefix)[0]
            if not 0 < header_size <= min(size - 8, 100_000_000):
                raise ValueError(f"Invalid safetensor header length: {path}")
            header = json.loads(handle.read(header_size))
        ends = [entry["data_offsets"][1] for key, entry in header.items() if key != "__metadata__"]
        if not ends or 8 + header_size + max(ends) != size:
            raise ValueError(f"Incomplete safetensor data: {path}")
        total_bytes += size
    return {"shards": len(names), "bytes": total_bytes}
