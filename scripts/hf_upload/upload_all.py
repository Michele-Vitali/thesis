import argparse
import os
import subprocess
import sys


# ============================================================
# CONFIGURATION
# ============================================================

# Enable high-performance Xet transfers before uploading
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"

from pathlib import Path
from huggingface_hub import HfApi

HF_USERNAME = "therealscara"

LORA_REPO = f"{HF_USERNAME}/prob3-openvla-lora"
DATASET_REPO = f"{HF_USERNAME}/prob3-robot-datasets"

# Project root: two levels above this script
BASE_DIR = Path(__file__).resolve().parents[2]

LORA_ROOT = BASE_DIR / "scripts" / "hf_upload" / "adapters"
HDF5_ROOT = BASE_DIR / "scripts" / "hf_upload" / "hdf5"
RLDS_ROOT = BASE_DIR / "scripts" / "hf_upload" / "rlds"

# ============================================================
# UPLOAD CONFIGURATION
# ============================================================

UPLOADS = [
    {
        "name": "LoRA adapters",
        "repo_id": LORA_REPO,
        "repo_type": "model",
        "root": LORA_ROOT,
        "path_in_repo": "",
    },
    {
        "name": "HDF5 datasets",
        "repo_id": DATASET_REPO,
        "repo_type": "dataset",
        "root": HDF5_ROOT,
        "path_in_repo": "hdf5",
    },
    {
        "name": "RLDS datasets",
        "repo_id": DATASET_REPO,
        "repo_type": "dataset",
        "root": RLDS_ROOT,
        "path_in_repo": "rlds"
    },
]


# ============================================================
# VALIDATION
# ============================================================

def validate_paths():
    for upload in UPLOADS:
        root = upload["root"]

        if not isinstance(root, Path):
            raise TypeError(
                f"{upload['name']}: root must be a pathlib.Path"
            )

        if not root.exists():
            raise FileNotFoundError(
                f"Directory not found: {root}"
            )

        if not root.is_dir():
            raise NotADirectoryError(
                f"Not a directory: {root}"
            )

        files = [p for p in root.rglob("*") if p.is_file()]

        if not files:
            raise RuntimeError(
                f"No files found in {upload['name']}: {root}"
            )

        total_size = sum(p.stat().st_size for p in files)

        print(f"\n{upload['name']}")
        print(f"  Path: {root}")
        print(f"  Files: {len(files)}")
        print(f"  Size: {total_size / (1024**3):.2f} GB")


# ============================================================
# REPOSITORY CREATION
# ============================================================

def create_repositories(api: HfApi):
    for upload in UPLOADS:
        print(f"\nChecking repository: {upload['repo_id']}")

        api.create_repo(
            repo_id=upload["repo_id"],
            repo_type=upload["repo_type"],
            private=False,
            exist_ok=True,
        )

        print("  Repository ready.")


# ============================================================
# UPLOAD
# ============================================================

def upload_directory(api: HfApi, upload: dict):
    name = upload["name"]
    root: Path = upload["root"]
    repo_id = upload["repo_id"]
    repo_type = upload["repo_type"]

    print(f"\n{'=' * 60}")
    print(f"Uploading: {name}")
    print(f"Source: {root}")
    print(f"Repository: {repo_id}")
    print(f"{'=' * 60}", flush=True)

    result = api.upload_folder(
        folder_path=str(root),
        repo_id=repo_id,
        repo_type=repo_type,
        path_in_repo=upload["path_in_repo"],
        commit_message=f"Upload {name}",
    )

    if result is None:
        raise RuntimeError(f"Upload result missing: {name}")

    print(f"[OK] {name} uploaded successfully!")
    print(f"Commit: {result.commit_url}")


# ============================================================
# SHUTDOWN
# ============================================================

def shutdown_linux():
    print("\nAll uploads completed successfully.")
    print("Requesting Linux shutdown...")

    try:
        subprocess.run(
            ["sudo", "-n", "shutdown", "-h", "+1"],
            check=True,
        )

        print("Shutdown scheduled in 1 minute.")

    except subprocess.CalledProcessError:
        print(
            "\nWARNING: Uploads completed, but automatic shutdown "
            "could not be scheduled."
        )
        print(
            "Check sudo permissions or run: "
            "sudo shutdown -h +1"
        )


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Upload OpenVLA adapters and datasets to Hugging Face."
    )

    parser.add_argument(
        "--shutdown",
        action="store_true",
        help="Shutdown Linux after all uploads complete successfully.",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("HUGGING FACE UPLOAD")
    print("=" * 60)

    print("\nValidating directories...")
    validate_paths()

    api = HfApi()

    print("\nChecking Hugging Face authentication...")
    user = api.whoami()
    print(f"Authenticated as: {user['name']}")

    print("\nPreparing repositories...")
    create_repositories(api)

    print("\nStarting uploads...")

    for upload in UPLOADS:
        upload_directory(api, upload)

    print("\n" + "=" * 60)
    print("ALL UPLOADS COMPLETED SUCCESSFULLY!")
    print("=" * 60)

    if args.shutdown:
        shutdown_linux()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nFATAL ERROR: {error}", file=sys.stderr)
        print("Automatic shutdown cancelled.", file=sys.stderr)
        sys.exit(1)
