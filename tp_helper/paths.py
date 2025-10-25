import subprocess
from pathlib import Path

RESOURCES_PATH = Path("/sc/projects/sci-herbrich/chair/lora-bp/valentin.teutschbein")


def get_dataset_path() -> Path:
    return RESOURCES_PATH / "datasets"


def get_adapters_path() -> Path:
    return RESOURCES_PATH / "adapters"


def get_merged_adapter_path() -> Path:
    return RESOURCES_PATH / "merged"


def fix_permissions(path):
    subprocess.check_call(
        [RESOURCES_PATH.parent / "fixing-dirs.sh", str(path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT
    )
