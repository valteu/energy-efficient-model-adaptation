from __future__ import annotations

import os
import json
import logging
from copy import deepcopy
import time
from typing import Dict, List, Union, Any
from itertools import product
from abc import ABC, abstractmethod
import argparse
import shutil
import subprocess
import hashlib

_FINISHED_SUFFIX = "_[finished]"

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def get_slurm_jobs():
    """Retrieve all Slurm jobs for the current user."""
    result = subprocess.run("squeue -u $USER -o '%i %j'", capture_output=True, text=True, shell=True)
    jobs = []
    lines = result.stdout.strip().split("\n")[1:]  # Skip header
    for line in lines:
        job_id, job_name = line.split(maxsplit=1)
        jobs.append((job_id, job_name))

    return jobs


def consistent_hash(value: str, char_count=5) -> str:
    return hashlib.sha256(value.encode()).hexdigest()[:char_count]


def build_name(
    prefix: str = "",
    truncate: bool = True,
    max_length: int = 255,
    **kwargs
) -> str:
    """
    Constructs a name string from keyword arguments, optionally truncating it to a maximum length.

    Args:
        truncate (bool): Whether to truncate the final string to `max_length`. Default is True.
        prefix (str): Optional prefix to add at the beginning of the name.
        max_length (int): The maximum allowed length of the resulting string.
        **kwargs: Arbitrary keyword arguments to include in the name.

    Returns:
        str: The constructed (and possibly truncated) name.
    """
    # Normalize keys and values into a sorted string for consistency
    parts = [f"{key}={str(value).replace(' ', '_').replace('/', '_')}" for key, value in sorted(kwargs.items())]
    base = f"{prefix.strip('-_')}-" if prefix else ""
    name = base + "-".join(parts)

    if truncate and len(name) > max_length:
        name = name[:max_length]

    return name


class RunArgumentsFrame:
    def __init__(self, arguments: Dict[str, List[Union[str, int, float]]]) -> None:
        self.arguments = arguments
        self._assert_args(self.arguments)

    @staticmethod
    def _assert_args(arguments: Dict[str, List[Union[str, int, float]]]) -> None:
        if not arguments:
            return

        longest = max(len(values) for values in arguments.values())

        for arg, values in arguments.items():
            if len(values) != longest:
                raise ValueError(
                    f"Arguments must have the same instance count. Got '{arg}={values}': len {len(values)} (longest: {longest}). Consider using args-meta cross-product mode"
                )

    @classmethod
    def from_config(cls, config: Dict) -> "RunArgumentsFrame":
        args = config["EXPERIMENT"]["run"]["args"]
        cross_product = False
        if (args_meta := config["EXPERIMENT"]["run"].get("args-meta")) is not None:
            cross_product = args_meta.get("cross-product", False)
        return cls(cls.normalize_args(args, cross_product=cross_product))

    @staticmethod
    def normalize_args(arguments: Dict[str, Union[List[Union[str, int, float]], Union[str, int, float]]], cross_product: bool = False) -> Dict[str, List[Union[str, int, float]]]:
        if not arguments:
            return {}

        for arg, values in arguments.items():
            if not isinstance(values, list):
                arguments[arg] = [values]

        longest = max(len(values) for values in arguments.values())

        if cross_product:
            return RunArgumentsFrame.cross_product_dict(arguments)

        for arg, values in arguments.items():
            if len(values) == 1:
                arguments[arg] = values * longest

        return arguments

    def frame_width(self) -> int:
        return len(next(iter(self.arguments.values()))) if self.arguments else 0

    def get_row(self, index: int) -> Dict[str, Union[str, int, float]]:
        return {arg: values[index] for arg, values in self.arguments.items()}

    @staticmethod
    def cross_product_dict(param_dict: Dict[str, List[Any]]) -> Dict[str, List[Any]]:
        """
        Creates the cross product of a dictionary of lists, returning a dictionary
        where each key maps to a list containing all combinations for that key.

        Args:
            param_dict: Dictionary where keys are parameter names and values are lists of possible values

        Returns:
            Dictionary where each key maps to a list of all combinations for that parameter

        Example:
            Input: {'a': [1, 2], 'b': [2, 3]}
            Output: {'a': [1, 1, 2, 2], 'b': [2, 3, 2, 3]}
        """
        if not param_dict:
            return {}

        # Get keys and values in consistent order
        keys = list(param_dict.keys())
        values = [param_dict[key] for key in keys]

        # Create all combinations using itertools.product
        combinations = list(product(*values))

        if not combinations:
            return {key: [] for key in keys}

        # Transpose the combinations to get separate lists for each key
        # combinations = [(1,2), (1,3), (2,2), (2,3)]
        # transposed = ([1,1,2,2], [2,3,2,3])
        transposed = list(zip(*combinations))

        # Create result dictionary mapping keys to their combination lists
        result = {}
        for i, key in enumerate(keys):
            result[key] = list(transposed[i])

        return result


class MetaJob:
    def __init__(self, config: Dict, result_dir_path: str, overwrite_meta_job_dir: bool = False, overwrite_slurm_only: bool = False, rerun_enroot_mode: bool = False, rerun_container_format: str = None, rerun_container_start: int = 1, name: str = None) -> None:
        self.config = config
        self.name = config["META"]["name"] or name
        self.result_dir_path = result_dir_path
        self.meta_job_path = os.path.join(result_dir_path, self.name)
        self.overwrite_meta_job_dir = overwrite_meta_job_dir
        self.overwrite_slurm_only = overwrite_slurm_only
        self.identifier = consistent_hash(self.meta_job_path)
        self.rerun_enroot_mode = rerun_enroot_mode
        self.rerun_container_format = rerun_container_format
        self.rerun_container_start = rerun_container_start
        self.rerun_container_end = None  # Relevant for documentation

        logging.info(f"Initializing MetaJob: {self.name}")

        self.run_args_frame = RunArgumentsFrame.from_config(config)
        self.job_count = self.run_args_frame.frame_width()
        self.job_data = self._create_job_data()

        assert len(set(job.name for job in self.job_data)) == len(self.job_data), "Job names must be unique. Check job-name-format in config."

        if self.rerun_enroot_mode:
            if (container_range := self.config["EXPERIMENT"]["run"].get("container-range")) is not None:
                self.rerun_container_format = self.rerun_container_format or container_range["format"]
                self.rerun_container_start = self.rerun_container_start or container_range["start"]
                self.rerun_container_end = self.rerun_container_end or container_range["end"]
            else:
                assert self.rerun_container_format is not None, "Rerun enroot mode requires a container format. Please provide it via 'container-range' in the config."
                assert self.rerun_container_start is not None, "Rerun enroot mode requires a container start index. Please provide it via 'container-range' in the config."
                assert self.rerun_container_end is not None, "Rerun enroot mode requires a container end index. Please provide it via 'container-range' in the config."
                self.rerun_container_end = self.rerun_container_start + self.job_count - 1

            assert self.rerun_container_end - self.rerun_container_start + 1 == self.job_count, f"Inconsistent container range: '{self.rerun_container_start} - {self.rerun_container_end}'. Found {self.job_count} jobs!"

    def prepare(self) -> None:
        logging.info("Preparing jobs...")
        logging.info(f"Job count: {self.job_count}")
        logging.info(f"Meta job directory: {self.meta_job_path}")
        self._pre_checks()
        self._create_job_dirs()
        self._create_sbatch_files()
        self._create_run_files()
        logging.info(f"Preparation complete for {len(self.job_data)} jobs.")

    def run_all(self) -> None:
        logging.info("Running all jobs...")
        for job in self.job_data:
            job.run()

            # TODO: This is just a workaround to prevent too many jobs running at once, causing errors in python environment
            if not self.rerun_enroot_mode:
                time.sleep(5)
        logging.info("All jobs started.")

    def _pre_checks(self) -> None:
        if not os.path.exists(self.meta_job_path):
            os.makedirs(self.meta_job_path)
            logging.info(f"Created job meta directory: {self.meta_job_path}")
        elif not self.overwrite_meta_job_dir:
            raise FileExistsError(f"Meta job directory already exists at '{self.meta_job_path}'")
        else:
            # Check if jobs are running
            jobs = get_slurm_jobs()
            if len(jobs) > 0:
                logging.info("Killing running jobs...")
                for job_id, job_name in jobs:
                    if not self.identifier in job_name:
                        continue
                    os.system(f"scancel {job_id}")
                    logging.info(f"Killed job: {job_id}: '{job_name}'")
                logging.info("Jobs killed.")

            # Clean directory
            if not self.overwrite_slurm_only:
                logging.info(f"Cleaning meta job directory...")
                shutil.rmtree(self.meta_job_path)
                os.makedirs(self.meta_job_path)

    def _create_job_data(self) -> List[JobData]:
        job_data = []
        for i in range(self.job_count):
            job_name_format = self.config["SLURM"]["parameters"]["dynamic"]["job-name-format"]
            job_data.append(
                JobData(
                    run_args=self.run_args_frame.get_row(i),
                    format=job_name_format,
                    base_path=self.meta_job_path,
                )
            )
        return job_data

    def _create_job_dirs(self) -> None:
        for job in self.job_data:
            job.create_dir()

    def _create_sbatch_files(self) -> None:
        sbatch_writer = SbatchWriter(self.config, rerun_enroot_mode=self.rerun_enroot_mode, rerun_container_format=self.rerun_container_format, rerun_container_start=self.rerun_container_start)
        for i, job in enumerate(self.job_data):
            job.write(sbatch_writer, meta_job_id=self.identifier, container_nr=i + 1)

    def _create_run_files(self) -> None:
        run_writer = RunWriter(self.config)
        for job in self.job_data:
            job.write(run_writer)

    @classmethod
    def from_config_path(cls, path: str, **kwargs) -> MetaJob:
        assert os.path.exists(path), f"Config file not found at {path}"

        with open(path, "r") as f:
            config = json.load(f)

        config_name = os.path.basename(path).replace(".json", "")

        return cls(config, name=config_name, **kwargs)


class JobData:
    RUNTIME_DIR = "runtime"

    def __init__(self, run_args: Dict[str, Union[str, int, float]], format: str, base_path: str) -> None:
        self.run_args = run_args
        self.name = self.name_from_format_string(format)
        self.path = os.path.join(base_path, self.name)
        self.path_runtime = os.path.join(self.path, self.RUNTIME_DIR)

        assert _FINISHED_SUFFIX not in self.name, "Job name must not contain the finished suffix. This is reserved for marking finished jobs."

    def name_from_format_string(self, format: str) -> str:
        if format is None:
            job_name = build_name(prefix="job", **self.run_args)
            # Add searchable id
            return f"({consistent_hash(job_name)})-{job_name}"
        return format.format(**self.run_args)

    def create_dir(self) -> None:
        # Make sure job directory wont be shown as finished
        if os.path.exists(self.path + _FINISHED_SUFFIX):
            unmark_job_finished(self.path + _FINISHED_SUFFIX)

        os.makedirs(self.path, exist_ok=True)
        os.makedirs(self.path_runtime, exist_ok=True)
        logging.info(f"Created job directory: {self.name}")

    def write(self, writer: Writer, **kwargs) -> None:
        writer.write(self, self.path, **kwargs)

    def run(self) -> None:
        logging.info(f"Running job in: {os.path.basename(self.path)}")
        result = os.system(f"cd {self.path} && bash ./{RunWriter.FILE_NAME}")
        assert result != 32512, "Job execution failed. SLURM commands were not found. You're probably inside a container or virtual environment without SLURM installed. Please run the job outside of the container or virtual environment."
        assert result == 0, f"Job execution failed with exit code {result}."


class Writer(ABC):
    @abstractmethod
    def write(self, *args, **kwargs) -> None:
        raise NotImplementedError("Method 'write' must be implemented in subclass")


class SbatchWriter(Writer):
    FILE_NAME = "_job.sbatch.sh"

    def __init__(self, config: Dict, rerun_enroot_mode: bool = False, rerun_container_format: str = None, rerun_container_start: int = 1) -> None:
        self.config = config
        self.rerun_enroot_mode = rerun_enroot_mode
        self.rerun_container_format = rerun_container_format
        self.rerun_container_start = rerun_container_start

    def write(self, job_data: JobData, dir_path: str, meta_job_id: str, container_nr: int = None) -> None:
        sbatch_args = deepcopy(self.config["SLURM"]["parameters"]["static"])
        experiment_prerun_cmds = self.config["EXPERIMENT"]["prerun"]["commands"]
        experiment_run_cmd = self.config["EXPERIMENT"]["run"]["exec"]["command"]
        experiment_run_target = self.config["EXPERIMENT"]["run"]["exec"]["target"]

        # Build the formatted run arguments (same logic as before)
        experiment_run_args_formatted = " ".join(
            [
                (f"--{arg}" if value is True else f"--{arg} {value}")
                for arg, value in job_data.run_args.items()
                if value is not False
            ]
        )
        run_command_full = (
            f"{experiment_run_cmd.format(**sbatch_args)} "
            f"{experiment_run_target.format(**sbatch_args)} "
            f"{experiment_run_args_formatted}"
        ).strip()

        # Insert runtime dir into prerun commands
        special_prerun_vars = {"job_runtime_dir": job_data.path_runtime}
        experiment_prerun_cmds = [cmd.format(**special_prerun_vars) for cmd in experiment_prerun_cmds]

        # Make output path absolute inside job dir
        if "output" in sbatch_args:
            sbatch_args["output"] = os.path.join(dir_path, "logs", sbatch_args["output"])

        # Start building file content (note: we intentionally avoid -e in shebang so retry loop can work)
        file_content = "#!/bin/bash -ux\n\n"

        # job name header
        container_name = None
        if self.rerun_enroot_mode:
            assert container_nr is not None, "Container number must be provided in rerun enroot mode."
            container_nr_norm = container_nr + self.rerun_container_start - 1
            container_name = self.rerun_container_format.format(container_nr_norm)
            file_content += f"#SBATCH --job-name=(c{container_nr_norm})-{job_data.name}-({meta_job_id})-({container_name})\n"
        else:
            file_content += f"#SBATCH --job-name={job_data.name}-({meta_job_id})\n"

        # add static sbatch args
        for arg, value in sbatch_args.items():
            if value is True:
                file_content += f"#SBATCH --{arg}\n"
            else:
                file_content += f"#SBATCH --{arg} {value}\n"
        file_content += "\n"

        # If rerun enroot mode is active, keep existing behaviour (unchanged)
        if self.rerun_enroot_mode:
            # Keep original enroot rerun implementation you had before
            enroot_config_path = "$HOME/lora-bp/repo/misc/cluster/enroot-config.sh"
            max_reruns = 200

            inner_cmds = []
            inner_cmds.extend(experiment_prerun_cmds)
            if len(experiment_run_cmd) > 0:
                inner_cmds.append(run_command_full)
            inner_chain = " && ".join(inner_cmds) if inner_cmds else "bash"

            file_content += f"""
JOB_UUID=$(uuidgen)
USE_GROUP_SHARE=true
export USE_GROUP_SHARE

SCRIPT_IN_CONTAINER=\"{inner_chain}\"
export SCRIPT_IN_CONTAINER

ENROOT_CONFIG="{enroot_config_path}"
CONTAINER_NAME="{container_name}"
EXIT_CODE_FILE="$HOME/lora-bp/.tmp/clusterfuck/exit_codes/ext-$JOB_UUID.log"
export EXIT_CODE_FILE

MAX_RERUNS={max_reruns}
CURR_RERUN=0

while true; do
    echo "=== Running script in container at $(date) ==="
    enroot start --rw \\
        -c "$ENROOT_CONFIG" \\
        -m "/sc:/sc" \\
        "$CONTAINER_NAME"
    EXIT_CODE=$(cat "$EXIT_CODE_FILE" 2>/dev/null || echo 0)
    echo "=== Script exited with code $EXIT_CODE ==="

    if [ "$EXIT_CODE" -eq 0 ]; then
        echo "Script finished successfully!"
        break
    else
        echo "Script failed with code $EXIT_CODE. Retrying in 1 second..."
        CURR_RERUN=$((CURR_RERUN + 1))
        if [ "$CURR_RERUN" -ge "$MAX_RERUNS" ]; then
            echo "Maximum reruns reached ($MAX_RERUNS). Exiting with failure."
            exit 1
        fi
        echo "Rerun $CURR_RERUN of $MAX_RERUNS"
        echo "Waiting 1 second before rerun..."
        sleep 1
    fi
done
"""
        else:
            # --- SIMPLE RETRY WRAPPER (applies when not using rerun_enroot_mode) ---
            # Retries everything (prerun + run) up to MAX_RESTARTS times on any non-zero exit code.
            MAX_RESTARTS = 200
            RESTART_DELAY = 1
            # small random initial jitter to avoid thundering herd
            file_content += f"MAX_RESTARTS={MAX_RESTARTS}\nRESTART_DELAY={RESTART_DELAY}\nSLEEP_RANDOM_MAX=420\n\n"
            file_content += "sleep $((RANDOM % SLEEP_RANDOM_MAX + 1))\n\n"

            # Compose the inner sequence of commands to run each attempt.
            inner_cmds = []
            inner_cmds.extend(experiment_prerun_cmds)
            if len(run_command_full) > 0:
                inner_cmds.append(run_command_full)

            # Build the attempt loop: run inner commands in a subshell; if exit code 0 -> success & exit.
            file_content += "ATTEMPT=1\n"
            file_content += f"while [ $ATTEMPT -le $MAX_RESTARTS ]; do\n"
            file_content += "  echo \"===== Full-run attempt ${ATTEMPT}/${MAX_RESTARTS} =====\"\n"
            # Run inner commands in a subshell so failures don't kill the outer loop.
            file_content += "  (\n"
            # Put each command on its own line inside the subshell
            for cmd in inner_cmds:
                # ensure any embedded newlines trimmed
                safe_cmd = cmd.replace("\n", " ; ")
                file_content += f"    {safe_cmd}\n"
            file_content += "  )\n"
            file_content += "  RC=$?\n"
            file_content += "  if [ $RC -eq 0 ]; then\n"
            file_content += "    echo \"Run finished successfully. Exiting with 0.\"\n"
            file_content += "    exit 0\n"
            file_content += "  else\n"
            file_content += "    echo \"Run failed with exit code $RC.\"\n"
            file_content += "    ATTEMPT=$((ATTEMPT + 1))\n"
            file_content += "    if [ $ATTEMPT -gt $MAX_RESTARTS ]; then\n"
            file_content += "      echo \"Exceeded maximum attempts (${MAX_RESTARTS}). Exiting with last rc=$RC.\"\n"
            file_content += "      exit $RC\n"
            file_content += "    fi\n"
            file_content += "    echo \"Retrying in ${RESTART_DELAY}s (attempt ${ATTEMPT}/${MAX_RESTARTS})...\"\n"
            file_content += "    sleep ${RESTART_DELAY}\n"
            file_content += "  fi\n"
            file_content += "done\n"

        # write file
        path = os.path.join(dir_path, self.FILE_NAME)
        with open(path, "w") as f:
            f.write(file_content)

        logging.info(f"Written sbatch file: {os.path.join(os.path.basename(dir_path), self.FILE_NAME)}")


class RunWriter(Writer):
    FILE_NAME = "run.sh"

    def __init__(self, config: Dict) -> None:
        self.config = config

    def write(self, job_data: JobData, dir_path: str) -> None:
        slurm_prerun_commands = self.config["SLURM"]["prerun"]["commands"]

        file_content = "#!/bin/bash -eu\n"
        file_content += "\n"

        for cmd in slurm_prerun_commands:
            file_content += f"{cmd}\n"
        if len(slurm_prerun_commands) > 0:
            file_content += "\n"

        file_content += f"sbatch ./{SbatchWriter.FILE_NAME}\n"

        path = os.path.join(dir_path, self.FILE_NAME)
        with open(path, "w") as f:
            f.write(file_content)
        os.chmod(path, 0o755)

        logging.info(f"Written run file: {os.path.join(os.path.basename(dir_path), self.FILE_NAME)}")


def mark_job_finished(job_dir: str, suffix: str = _FINISHED_SUFFIX) -> str:
    base_dir = os.path.abspath(job_dir)
    parent, name = os.path.split(base_dir)
    finished_dir = os.path.join(parent, name + suffix)
    if not os.path.isdir(base_dir):
        raise FileNotFoundError(f"'{base_dir}' does not exist")
    if os.path.exists(finished_dir):
        raise FileExistsError(f"'{finished_dir}' already exists")
    os.rename(base_dir, finished_dir)
    return finished_dir


def unmark_job_finished(job_dir: str, suffix: str = _FINISHED_SUFFIX) -> str:
    path = os.path.abspath(job_dir)
    parent, name = os.path.split(path)

    if name.endswith(suffix):
        base_name = name[:-len(suffix)]
        base_dir = os.path.join(parent, base_name)
        if not os.path.isdir(path):
            raise FileNotFoundError(path)
        if os.path.exists(base_dir):
            raise FileExistsError(base_dir)
        os.rename(path, base_dir)
        return base_dir

    base_dir = path
    finished_dir = os.path.join(parent, name + suffix)
    if os.path.isdir(finished_dir) and not os.path.exists(base_dir):
        os.rename(finished_dir, base_dir)
        return base_dir
    if os.path.isdir(base_dir):
        return base_dir
    raise FileNotFoundError(f"{base_dir} or {finished_dir} not found")


# TODO: container name could be used to reuse containers
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Automate batch job creation")
    parser.add_argument("--config", type=str, help="Path to the configuration file", required=True)
    parser.add_argument(
        "--result-dir", type=str, help="Path to the result directory",
        default=os.path.join("/sc", "projects", "sci-herbrich", "chair", "lora-bp", "jobs")
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite the result directory. Will also kill jobs if still running related to meta job", default=False)
    parser.add_argument("--run-all-jobs", action="store_true", help="Run the jobs", default=False)
    parser.add_argument("--watch-queue", action="store_true", help="Watch the queue", default=False)
    parser.add_argument("--overwrite-slurm-only", action="store_true", help="Only overwrite slurm files", default=False)
    parser.add_argument("--rerun-enroot-mode", action="store_true", help="Run jobs in enroot rerun mode. Will rerun enroot start container if exit code is non-zero", default=False)
    parser.add_argument("--rerun-container-format", type=str, help="Base name format of the enroot containers to use for reruns")
    parser.add_argument("--rerun-container-start", type=int, help="Start index for the rerun containers", default=1)

    args = parser.parse_args()

    # if args.rerun_enroot_mode:
    #     # Possibly required for energy measurements. Same container causes crashes
    #     # TODO: Assert that there are actually enough containers for the job count
    #     assert args.rerun_container_format is not None, "Rerun enroot mode requires a container format. Please provide it via --rerun-container-format."

    # TODO: temp
    # args.config = os.path.join("misc", "jobs", "config.json")

    # Prepare jobs
    m_job = MetaJob.from_config_path(
        path=args.config,
        result_dir_path=args.result_dir,
        overwrite_meta_job_dir=args.overwrite,
        overwrite_slurm_only=args.overwrite_slurm_only,
        rerun_enroot_mode=args.rerun_enroot_mode,
        rerun_container_format=args.rerun_container_format,
        rerun_container_start=args.rerun_container_start
    )
    m_job.prepare()

    # Copy config file to result directory
    shutil.copy(args.config, os.path.join(m_job.meta_job_path, "meta_job_config.json"))

    # Run all jobs
    if args.run_all_jobs:
        m_job.run_all()

        if args.watch_queue:
            os.system(f"watch -n1 'squeue --format=\"%.18i %.9P %.50j %.8u %.2t %.10M %.6D %R\" -u $USER'")
        else:
            os.system(f"squeue --format=\"%.18i %.9P %.50j %.8u %.2t %.10M %.6D %R\" -u $USER")
