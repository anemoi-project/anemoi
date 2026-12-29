"""Detached supervisor for one prepared H3 run; never replaces an existing run."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--supervise", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--nsys", type=Path, help="capture the explicitly requested native call in a new Nsight report")
    args = parser.parse_args()
    output = args.experiment.resolve(strict=True)
    launch = json.loads((output / "native_launch.json").read_text())
    if not args.supervise:
        # Exclusive creation prevents two invocations from launching the same run.
        supervisor_source = Path(__file__).read_bytes()
        with (output / "native_launch_claim.json").open("x") as claim:
            json.dump({"request_pid": os.getpid(), "time_unix": time.time(),
                       "supervisor_sha256": hashlib.sha256(supervisor_source).hexdigest()}, claim)
        frozen_supervisor = output / "native_supervisor.py"
        with frozen_supervisor.open("xb") as source:
            source.write(supervisor_source)
        with (output / "supervisor.log").open("x") as log:
            command = [sys.executable, str(frozen_supervisor), "--experiment", str(output), "--supervise"]
            if args.nsys:
                command += ["--nsys", str(args.nsys.resolve(strict=True))]
            child = subprocess.Popen(
                command,
                cwd=output, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        print(json.dumps({"supervisor_pid": child.pid, "experiment": str(output)}))
        return
    code = None
    result = {}
    try:
        occupancy = subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,name,memory.free,utilization.gpu", "--format=csv,noheader",
        ], text=True)
        (output / "gpu_occupancy_before_launch.txt").write_text(occupancy)
        (output / "launcher.json").write_text(json.dumps({
            "supervisor_pid": os.getpid(), "started_unix": time.time(), "experiment": str(output),
            "scope": "shared-load exploration; formal speedup requires uncontended repetition",
        }, indent=2) + "\n")
        env = os.environ.copy()
        env.update(launch["env"])
        command = launch["argv"]
        if args.nsys:
            if "--profile-native-call" not in command:
                raise ValueError("Nsight launch requires an explicit warmed native-call capture")
            command = [str(args.nsys), "profile", "--trace=cuda,nvtx", "--capture-range=cudaProfilerApi",
                       "--capture-range-end=stop", "--output=" + str(output / "native_sparse"), *command]
        (output / "executed_command.json").write_text(json.dumps(command, indent=2) + "\n")
        with (output / "model_run.log").open("x") as log:
            child = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=output)
            (output / "worker_launcher.json").write_text(json.dumps({"torchrun_pid": child.pid}) + "\n")
            code = child.wait()
    except BaseException as error:
        result.update(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        result.update(returncode=code, finished_unix=time.time())
        (output / "native_exit.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
