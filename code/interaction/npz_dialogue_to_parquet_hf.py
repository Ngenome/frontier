"""Convert synthetic dialogue NPZ files to Parquet shards and upload to HF.

Each row contains two Hugging Face Audio-compatible columns:
`track_a` and `track_b`, stored as structs with WAV bytes and a null path.
The `sample_rate` column is also written explicitly so consumers that bypass
HF Audio decoding still know the source rate.

Usage:
  python npz_dialogue_to_parquet_hf.py convert --limit 100 --rows-per-shard 50
  python npz_dialogue_to_parquet_hf.py upload
  python npz_dialogue_to_parquet_hf.py convert-upload
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfApi, create_repo


DEFAULT_REPO_ID = "InterstellarCG/frontier-synth-dialogue-llm"
DEFAULT_DATA_DIR = Path("/home/ubuntu/frontier-research/data/synth_dialogue_llm")
DEFAULT_OUT_DIR = Path("/home/ubuntu/frontier-research/data/synth_dialogue_llm_parquet")
SAMPLE_RATE = 24_000

COMPLETE_RE = re.compile(r"dialogue_(\d+)\.npz$")
TMP_RE = re.compile(r"dialogue_(\d+)\.npz\.tmp\.npz$")

AUDIO_STRUCT = pa.struct(
    [
        pa.field("bytes", pa.binary()),
        pa.field("path", pa.string()),
    ]
)

SCHEMA = pa.schema(
    [
        pa.field("id", pa.string()),
        pa.field("sample_rate", pa.int32()),
        pa.field("num_samples", pa.int32()),
        pa.field("track_a", AUDIO_STRUCT),
        pa.field("track_b", AUDIO_STRUCT),
        pa.field("transcript", pa.string()),
        pa.field("timing", pa.string()),
        pa.field("source_file", pa.string()),
    ]
)


def dialogue_sort_key(path: Path) -> tuple[int, str]:
    match = COMPLETE_RE.match(path.name) or TMP_RE.match(path.name)
    if not match:
        return (10**12, path.name)
    return (int(match.group(1)), path.name)


def wav_bytes(audio: np.ndarray) -> bytes:
    audio = np.asarray(audio)
    if audio.dtype != np.int16:
        audio = (audio.astype(np.float32) * 32767).clip(-32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    sf.write(buf, audio, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def scalar_string(npz: np.lib.npyio.NpzFile, key: str) -> str:
    if key not in npz.files:
        return ""
    value = npz[key]
    if getattr(value, "shape", None) == ():
        return str(value.item())
    return str(value)


def row_from_npz(path: Path) -> dict[str, object]:
    with np.load(path, allow_pickle=True) as npz:
        track_a = np.asarray(npz["track_a"])
        track_b = np.asarray(npz["track_b"])
        if len(track_a) != len(track_b):
            raise ValueError(f"track length mismatch: {len(track_a)} != {len(track_b)}")
        return {
            "id": path.stem.removesuffix(".tmp"),
            "sample_rate": SAMPLE_RATE,
            "num_samples": int(len(track_a)),
            "track_a": {"bytes": wav_bytes(track_a), "path": None},
            "track_b": {"bytes": wav_bytes(track_b), "path": None},
            "transcript": scalar_string(npz, "transcript"),
            "timing": scalar_string(npz, "timing"),
            "source_file": path.name,
        }


def write_shard(rows: list[dict[str, object]], out_path: Path) -> None:
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    table = pa.Table.from_pylist(rows, schema=SCHEMA)
    pq.write_table(table, tmp_path, compression="zstd")
    os.replace(tmp_path, out_path)


def iter_npz_files(data_dir: Path, include_tmp: bool) -> list[Path]:
    files = [p for p in data_dir.glob("dialogue_*.npz") if COMPLETE_RE.match(p.name)]
    if include_tmp:
        files.extend(p for p in data_dir.glob("dialogue_*.npz.tmp.npz") if TMP_RE.match(p.name))
    return sorted(files, key=dialogue_sort_key)


def convert(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = iter_npz_files(data_dir, args.include_tmp)
    if args.limit:
        files = files[: args.limit]

    manifest_path = out_dir / "manifest.jsonl"
    converted = 0
    t0 = time.time()

    for shard_id, start in enumerate(range(0, len(files), args.rows_per_shard)):
        out_path = out_dir / f"train-{shard_id:05d}.parquet"
        if out_path.exists():
            print(f"[convert] skip existing {out_path.name}", flush=True)
            continue

        rows: list[dict[str, object]] = []
        shard_files = files[start : start + args.rows_per_shard]
        for path in shard_files:
            try:
                rows.append(row_from_npz(path))
            except Exception as exc:
                print(f"[convert] skip {path.name}: {exc}", flush=True)
                continue

        if not rows:
            continue

        write_shard(rows, out_path)
        with manifest_path.open("a") as f:
            f.write(json.dumps({"shard": out_path.name, "rows": len(rows)}) + "\n")
        converted += len(rows)
        elapsed = max(time.time() - t0, 1e-6)
        print(
            f"[convert] wrote {out_path.name}: {len(rows)} rows "
            f"({converted} total, {converted / elapsed:.2f} rows/s)",
            flush=True,
        )

    print(f"[convert] done: {converted} rows into {out_dir}", flush=True)


def hf_api(args: argparse.Namespace) -> HfApi:
    token_path = Path(os.path.expanduser("~/.cache/huggingface/token"))
    token = token_path.read_text().strip() if token_path.exists() else None
    create_repo(args.repo_id, repo_type="dataset", private=args.private, token=token, exist_ok=True)
    return HfApi(token=token)


def upload_one(api: HfApi, local_path: Path, repo_id: str, path_in_repo: str) -> None:
    for attempt in range(1, 101):
        try:
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=path_in_repo,
                repo_id=repo_id,
                repo_type="dataset",
            )
            return
        except Exception as exc:
            message = str(exc)
            wait_s = min(300, 10 * attempt * attempt)
            if "repository commits" in message or "128 per hour" in message:
                wait_s = 3600
            print(
                f"[upload] {local_path.name} failed on attempt {attempt}: {exc}; "
                f"retrying in {wait_s}s",
                flush=True,
            )
            time.sleep(wait_s)
    raise RuntimeError(f"failed to upload {local_path}")


def upload(args: argparse.Namespace) -> None:
    api = hf_api(args)
    print(f"[upload] repo ready: {args.repo_id}", flush=True)

    api.upload_large_folder(
        folder_path=str(Path(args.out_dir)),
        repo_id=args.repo_id,
        repo_type="dataset",
    )
    print(f"[upload] done: {args.repo_id}", flush=True)


def convert_upload(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    api = hf_api(args)
    remote_files = set(api.list_repo_files(args.repo_id, repo_type="dataset"))
    print(f"[convert-upload] repo ready: {args.repo_id}", flush=True)

    files = iter_npz_files(data_dir, args.include_tmp)
    if args.start_index:
        files = files[args.start_index :]
    if args.limit:
        files = files[: args.limit]

    converted = 0
    uploaded = 0
    t0 = time.time()
    for offset_shard_id, start in enumerate(range(0, len(files), args.rows_per_shard)):
        shard_id = args.start_shard_id + offset_shard_id
        out_path = out_dir / f"{args.shard_name_prefix}-{shard_id:05d}.parquet"
        path_in_repo = f"{args.path_prefix.strip('/')}/{out_path.name}"

        if path_in_repo in remote_files:
            print(f"[convert-upload] skip remote {path_in_repo}", flush=True)
            continue

        if not out_path.exists():
            rows: list[dict[str, object]] = []
            for path in files[start : start + args.rows_per_shard]:
                try:
                    rows.append(row_from_npz(path))
                except Exception as exc:
                    print(f"[convert-upload] skip {path.name}: {exc}", flush=True)
            if not rows:
                continue
            write_shard(rows, out_path)
            converted += len(rows)
            elapsed = max(time.time() - t0, 1e-6)
            print(
                f"[convert-upload] wrote {out_path.name}: {len(rows)} rows "
                f"({converted / elapsed:.2f} rows/s)",
                flush=True,
            )

        upload_one(api, out_path, args.repo_id, path_in_repo)
        uploaded += 1
        remote_files.add(path_in_repo)
        print(f"[convert-upload] uploaded {path_in_repo}", flush=True)
        if args.delete_after_upload:
            out_path.unlink(missing_ok=True)

    print(f"[convert-upload] done: uploaded {uploaded} shards", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["convert", "upload", "convert-upload"])
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--rows-per-shard", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--include-tmp", action="store_true")
    parser.add_argument("--private", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--path-prefix", default="data")
    parser.add_argument("--shard-name-prefix", default="train")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--start-shard-id", type=int, default=0)
    parser.add_argument("--delete-after-upload", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "convert":
        convert(args)
    elif args.command == "upload":
        upload(args)
    elif args.command == "convert-upload":
        convert_upload(args)


if __name__ == "__main__":
    main()
