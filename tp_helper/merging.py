import re
import os


def get_next_versioned_folder(base_name: str, parent_dir: str) -> str:
    pattern = re.compile(rf"^{re.escape(base_name)}_v(\d+)$")

    max_version = -1
    if os.path.exists(parent_dir):
        for entry in os.listdir(parent_dir):
            match = pattern.match(entry)
            if match:
                version = int(match.group(1))
                max_version = max(max_version, version)

    next_version = max_version + 1
    return f"{base_name}_v{next_version}"
