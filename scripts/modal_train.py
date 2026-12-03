"""Continue the portable training run on a Modal GPU (https://modal.com).

The run lives on Hugging Face (see "A portable run" in the README): this
downloads it, trains for --hours on a Modal GPU, saving back after every
iteration, and publishes better networks like the Kaggle notebook does.

One-time setup:

    pip install modal
    modal setup                       # log in (opens the browser)

    In the Modal dashboard: Secrets -> Create new secret -> Custom, name it "qzero":
        HF_TOKEN        your Hugging Face write token (required)
        QZ_GITHUB_TOKEN your GitHub token, to publish better networks (optional)

Train (the run keeps going after you close the terminal with --detach):

    modal run --detach scripts/modal_train.py --hours 8
    modal run --detach scripts/modal_train.py --hours 8 --gpu T4
    modal run --detach scripts/modal_train.py --hours 8 --take-over   # after another trainer vanished

Follow it in the Modal dashboard (Apps -> qzero-train) or with `modal app logs qzero-train`.
Stop early without losing anything: edit control/STOP on GitHub (it finishes the
iteration, saves and stops), as for Kaggle. `modal app stop qzero-train` stops at
once; only the iteration in progress is lost, and the next start then needs
--take-over (or about an hour's wait).

Cost on Modal's standard prices (modal.com/pricing): about $1.00/hour on an L4
(the default) or $0.81/hour on a T4, including 3 CPU cores and 16 GiB memory.
Modal's free plan includes $30 of compute a month.
"""

from __future__ import annotations

import modal

REPO = "nattichai42/quoridor-zero"  # code, and where networks are published
HUB_REPO = "nattichai/qzero-selfplay"  # Hugging Face dataset holding the run
RUN_NAME = "main"
STOP_URL = f"https://raw.githubusercontent.com/{REPO}/main/control/STOP"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "git", "build-essential")
    .run_commands("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal")
    .env({"PATH": "/root/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"})
    .pip_install("torch", "numpy", "huggingface_hub", "maturin", "nvidia-ml-py", "onnx", "onnxscript")
)
app = modal.App("qzero-train", image=image)


def trainer_command(python: str, hours: float, take_over: bool, publish: bool) -> list[str]:
    cmd = [python, "-m", "qzero.train", "--run", f"/root/runs/{RUN_NAME}", "--hub", HUB_REPO, "--sync",
           "--max-hours", str(hours), "--prune-data", "--stop-url", STOP_URL]
    if publish:
        cmd += ["--publish-repo", REPO]
    if take_over:
        cmd += ["--take-over"]
    return cmd


@app.function(gpu="L4", cpu=3.0, memory=16384, timeout=24 * 3600, secrets=[modal.Secret.from_name("qzero")],
              retries=modal.Retries(max_retries=2, initial_delay=30.0))
def train(hours: float, take_over: bool = False, ref: str = "main", publish: bool = True) -> str:
    import os
    import signal
    import subprocess
    import sys

    def run(cmd: list[str]) -> None:
        print("$", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)

    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("The Modal secret 'qzero' needs HF_TOKEN (your Hugging Face write token).")
    # Same trainer name if Modal restarts this job (e.g. the machine was reclaimed), so
    # the restarted job is not refused as "someone else is training the run".
    os.environ["QZ_RUN_OWNER"] = f"modal-{modal.current_function_call_id()}"

    src = "/root/qzero-src"
    if not os.path.exists(src):
        run(["git", "clone", "--quiet", f"https://github.com/{REPO}.git", src])
    run(["git", "-C", src, "fetch", "--quiet", "origin", ref])
    run(["git", "-C", src, "checkout", "--quiet", "FETCH_HEAD"])
    run(["git", "-C", src, "log", "--oneline", "-1"])
    run([sys.executable, "-m", "pip", "install", "--quiet", src])
    run([sys.executable, "-m", "qzero.portable", "status", "--hub", HUB_REPO, "--run", f"/root/runs/{RUN_NAME}"])
    check = subprocess.run(
        [sys.executable, "-c",
         "import sys; from pathlib import Path; from qzero.hub import open_hub; from qzero.portable import RunSync; "
         f"sys.exit(0 if RunSync(open_hub({HUB_REPO!r}), Path('/root/runs/{RUN_NAME}')).remote_state() else 1)"])
    if check.returncode != 0:
        raise SystemExit(f"Run '{RUN_NAME}' is not on {HUB_REPO}; put it there first (see the README). "
                         "This launcher does not start new runs.")

    publish = publish and bool(os.environ.get("QZ_GITHUB_TOKEN"))
    # Own process group, so a stop request reaches the trainer once, through `forward` below.
    proc = subprocess.Popen(trainer_command(sys.executable, hours, take_over, publish), start_new_session=True)

    # If Modal asks this job to stop, let the trainer finish its iteration and save.
    def forward(signum, frame):
        proc.send_signal(signal.SIGINT)

    signal.signal(signal.SIGINT, forward)
    signal.signal(signal.SIGTERM, forward)
    code = proc.wait()
    if code != 0:
        raise RuntimeError(f"trainer exited with code {code}")
    return f"Training session finished (run '{RUN_NAME}' is saved on {HUB_REPO})."


@app.local_entrypoint()
def main(hours: float = 8.0, gpu: str = "L4", take_over: bool = False, ref: str = "main", publish: bool = True):
    if not 0 < hours <= 22:
        raise SystemExit("--hours must be between 0 and 22 (Modal jobs run at most 24 hours, incl. setup)")
    timeout = int(hours * 3600 + 3600)  # setup, the final save, and a margin
    print(f"Training run '{RUN_NAME}' from {HUB_REPO} on a Modal {gpu} for {hours} h ...")
    print(train.with_options(gpu=gpu, timeout=timeout).remote(hours, take_over, ref, publish))
