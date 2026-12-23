# Copyright 2026 Cirquar Technologies
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Launch an example: check Ray, then run the training process.

    bash train.sh [--config NAME] [--check-config] [Hydra overrides...]

``train.sh`` sets up the runtime environment (``scripts/runtime_env.sh``),
moves to the repository root and runs this module. Everything that depends on
the example is read from the composed config, never from the example's name.

Ray: with ``RAY_ADDRESS`` set, the training process attaches to that cluster
once it shows the example's ``cluster.num_nodes``; it is never stopped.
Without it, a one-node example's training process starts a cluster of its own
that stops with it; a multi-node example needs a cluster started on all of
its nodes.

The training process is ``rehearsal.cli.train``; it validates the config.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

from rehearsal.examples import EXAMPLES, ROOT, compose_example, example_names

DEFAULT_RECIPE = "robodojo/toy"


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="train.sh",
        description=__doc__.split("\n\n")[0],
        epilog=f"Examples: {', '.join(example_names())}.",
    )
    parser.add_argument(
        "--config",
        dest="recipe",
        default=DEFAULT_RECIPE,
        help=f"example (default {DEFAULT_RECIPE})",
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="resolve and print the YAML config without loading assets or starting Ray",
    )
    parser.add_argument("overrides", nargs="*", help="Hydra overrides (key=value)")
    args = parser.parse_args(argv)
    for token in args.overrides:
        if "=" not in token and not token.startswith("~"):
            parser.error(
                f"{token!r} is not an override; name the example with --config "
                "and give overrides as key=value."
            )
    return args


def run_training(recipe: str, overrides: list[str], log_dir: Path) -> int:
    """Run the training process, recording its command, its output and the
    environment it ran in under ``log_dir``."""
    from rehearsal.utils.environment import describe_environment

    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "environment.json").write_text(
        json.dumps(describe_environment(ROOT), indent=2) + "\n"
    )
    command = [
        sys.executable,
        "-m",
        "rehearsal.cli.train",
        "--config-dir",
        str(EXAMPLES),
        "--config-name",
        recipe,
        *overrides,
        # Taken once here, so that its timestamp does not change in the run.
        f"runner.logger.log_path={log_dir}",
    ]
    (log_dir / "command.sh").write_text(shlex.join(command) + "\n")
    with open(log_dir / "run.log", "wb") as log:
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        try:
            for chunk in iter(lambda: process.stdout.read1(65536), b""):
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
                log.write(chunk)
                log.flush()
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait()
    return process.returncode


def _raise_exit(signum: int, _frame: Any) -> None:
    raise SystemExit(128 + signum)


def check_config(cfg: Any) -> int:
    """Resolve each embodiment in its own scope, without importing the runtime."""
    from omegaconf import OmegaConf
    from omegaconf.errors import OmegaConfBaseException

    from rehearsal.embodiment_config import resolve_config

    try:
        cfg = resolve_config(cfg)
        missing = OmegaConf.missing_keys(cfg)
        if missing:
            print(
                f"Missing config values: {', '.join(sorted(missing))}", file=sys.stderr
            )
            return 2
        print(OmegaConf.to_yaml(cfg), end="")
    except (OmegaConfBaseException, ValueError) as error:
        print(error, file=sys.stderr)
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.recipe not in example_names():
        print(
            f"Unknown example: {args.recipe}. Expected one of {', '.join(example_names())}.",
            file=sys.stderr,
        )
        return 2
    cfg = compose_example(args.recipe, args.overrides)
    if args.check_config:
        return check_config(cfg)

    from rehearsal.cli.ray_session import RayError, require_external_cluster

    nodes = cfg.cluster.num_nodes
    log_dir = Path(cfg.runner.logger.log_path).absolute()
    signal.signal(signal.SIGTERM, _raise_exit)
    try:
        if os.environ.get("RAY_ADDRESS"):
            print(f"Using externally managed Ray cluster: {os.environ['RAY_ADDRESS']}")
            require_external_cluster(
                Path(sys.executable).with_name("ray"), os.environ["RAY_ADDRESS"], nodes
            )
        elif nodes != 1:
            raise RayError(
                f"{args.recipe} requires {nodes} Ray nodes. Start a Ray cluster on "
                "all of them (`ray start --head` on the head node, `ray start "
                "--address=<head>` on the others), export RAY_ADDRESS on the head, "
                "then run train.sh once there."
            )
        print(f"Launching {args.recipe}", flush=True)
        return run_training(args.recipe, args.overrides, log_dir)
    except RayError as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
