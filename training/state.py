from dataclasses import dataclass, field
from typing import Literal
from datetime import datetime
from pathlib import Path


@dataclass
class State:
    step: int = field(default=0)
    epoch: int = field(default=0)
    logs: list = field(default_factory=list)
    amount_steps: int | None = field(default=None)
    verbose: bool = field(default=True)
    logging_steps: int = field(default=10)
    cache_dir: str = field(default=None)
    cache_file: str = field(default=None)
    resume_mode: bool = field(default=False)

    def __post_init__(self):
        if self.cache_dir:
            self.cache_dir = Path(self.cache_dir) if isinstance(self.cache_dir, str) else self.cache_dir

            if not self.cache_file:
                self.cache_file = self.cache_dir / "logs.jsonl"
            else:
                self.cache_file = Path(self.cache_file) if isinstance(self.cache_file, str) else self.cache_file

            if self.resume_mode and self.cache_file.exists():
                pass
            elif self.cache_file.exists() and not self.resume_mode:
                cache_files = list(self.cache_dir.glob("logs*.jsonl"))
                version = len(cache_files)
                self.cache_file = self.cache_dir / f"logs_{version}.jsonl"
                with open(self.cache_file, "w") as f:
                    f.write("")
            elif not self.cache_file.exists():
                with open(self.cache_file, "w") as f:
                    f.write("")

    def add_event_log(self, type: Literal["info", "loss", "mc", "rouge", "flops"], content: dict | int | float | str):
        log_entry = {
            "type": type,
            "content": content,
            "timestamp": str(datetime.now()),
            "step": self.step,
            "epoch": self.epoch
        }

        self.logs.append(log_entry)

        if self.verbose and self.step % self.logging_steps == 0 and type != "flops":
            print(f"[{self.step}/{self.amount_steps}] {type}: {content} at {log_entry['timestamp']}")

        if self.cache_dir and self.cache_file:
            with open(self.cache_file, "a") as f:
                f.write(f"{log_entry}\n")

    def load_existing_logs(self, checkpoint_step: int = None):
        """
        Load existing logs from cache file and optionally truncate after checkpoint_step.
        """
        if not self.cache_file or not self.cache_file.exists():
            return

        loaded_logs = []
        checkpoint_log_idx = -1

        with open(self.cache_file, 'r') as f:
            for line_idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue

                try:
                    log_entry = eval(line)
                    loaded_logs.append(log_entry)

                    if checkpoint_step is not None:
                        if (log_entry.get('type') == 'info' and
                            isinstance(log_entry.get('content'), str) and
                            f'Checkpoint saved at step {checkpoint_step}' in log_entry.get('content', '') and
                                log_entry.get('step') == checkpoint_step):
                            checkpoint_log_idx = len(loaded_logs) - 1

                except (SyntaxError, ValueError) as e:
                    print(f"Warning: Could not parse log line {line_idx}: {line}")
                    continue

        if checkpoint_step is not None and checkpoint_log_idx >= 0:
            loaded_logs = loaded_logs[:checkpoint_log_idx + 1]
            print(f"Truncated logs after checkpoint step {checkpoint_step}. Loaded {len(loaded_logs)} log entries.")
            # Move old logs to a new file
            old_cache_file = self.cache_file.with_name(f"logs_before_checkpoint_{checkpoint_step}.jsonl")
            self.cache_file.rename(old_cache_file)

            with open(self.cache_file, 'w') as f:
                for log_entry in loaded_logs:
                    f.write(f"{log_entry}\n")

        self.logs = loaded_logs

        if loaded_logs:
            last_log = loaded_logs[-1]
            self.step = last_log.get('step', 0)
            self.epoch = last_log.get('epoch', 0)
            print(f"Loaded {len(loaded_logs)} log entries. Current step: {self.step}, epoch: {self.epoch}")

    def set_resume_mode(self, resume: bool):
        """Enable or disable resume mode."""
        self.resume_mode = resume
