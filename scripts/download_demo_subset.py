"""Fetch demo replay arrays and available success labels via HTTP range reads (no images).

Requires h5py, fsspec, aiohttp, huggingface_hub. Source: official LIBERO dataset.
"""

import argparse
import json
from pathlib import Path

import fsspec
import h5py
from huggingface_hub import HfApi, hf_hub_url


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--demos-per-task", type=int, default=10)
    args = ap.parse_args()
    if args.demos_per_task < 1:
        ap.error("--demos-per-task must be positive")
    repo = "yifengzhu-hf/LIBERO-datasets"
    api = HfApi()
    revision = api.repo_info(repo, repo_type="dataset").sha
    files = [p for p in api.list_repo_tree(repo, path_in_repo="libero_10", repo_type="dataset", revision=revision)
             if p.path.endswith(".hdf5")]
    if len(files) != 10:
        raise ValueError(f"Expected 10 task files, found {len(files)}")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = dict(repo=repo, revision=revision, demos_per_task=args.demos_per_task, files=[])
    for item in files:
        dest = args.out / Path(item.path).name
        if dest.exists():
            raise FileExistsError(f"Use a fresh output directory: {dest}")
        url = hf_hub_url(repo, item.path, repo_type="dataset", revision=revision)
        print("Reading", item.path, flush=True)
        temp = dest.with_suffix(".partial")
        with fsspec.open(url, block_size=1024 * 1024, cache_type="blockcache") as remote:
            with h5py.File(remote, "r") as source, h5py.File(temp, "w") as target:
                data = target.create_group("data")
                for key, value in source["data"].attrs.items():
                    data.attrs[key] = value
                keys = sorted(source["data"], key=lambda k: int(k.rsplit("_", 1)[-1]))[:args.demos_per_task]
                if len(keys) != args.demos_per_task:
                    raise ValueError(f"Not enough demos in {item.path}")
                for key in keys:
                    group = data.create_group(key)
                    for name in ["actions", "states", "rewards", "dones"]:
                        if name not in source["data"][key]:
                            continue
                        group.create_dataset(name, data=source["data"][key][name][:], compression="gzip")
                    for name, value in source["data"][key].attrs.items():
                        group.attrs[name] = value
                    print(" ", key, group["actions"].shape, flush=True)
                data.attrs["num_demos"] = len(keys)
                data.attrs["total"] = sum(len(data[key]["actions"]) for key in keys)
                target.attrs["subset_only"] = True
                target.attrs["source_repo"] = repo
                target.attrs["source_revision"] = revision
                target.attrs["source_path"] = item.path
        temp.replace(dest)
        manifest["files"].append(dict(source_path=item.path, local_name=dest.name, demos=keys))
        (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
