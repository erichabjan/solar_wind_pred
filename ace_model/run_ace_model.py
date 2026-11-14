#!/usr/bin/env python3
"""Launch the ACE-only spherical LSTM on GPU.

All training/model CLI options are forwarded to train_ace_rnn.py. Defaults use
solar_wind_teacher in the same W&B entity as the teacher, with ACE/LSTM tags.
Override --wandb-project or WANDB_ENTITY explicitly for another destination.

Compare val_model/S_final, rmse_mean, trmse_mean and bias_mean on matching
validation issue times. train/surrogate_loss is a different objective from the
teacher's train/loss; train/running_S_kms is only a training-population estimate.
--help and --self-test do not require a GPU; all actual training, including
--smoke, fails before loading data if JAX cannot use a GPU.
"""
import os
import sys

DEFAULT_PROJECT = "solar_wind_teacher"
DEFAULT_ENTITY = "erichabjan-northeastern-university"


def require_gpu():
    import jax
    try:
        devices = jax.devices("gpu")
    except RuntimeError as exc:
        raise RuntimeError("ACE RNN training requires a JAX GPU; run inside a GPU allocation") from exc
    if not devices or jax.default_backend() != "gpu":
        raise RuntimeError("JAX must use GPU as its default backend; check JAX_PLATFORMS and the CUDA environment")
    print(f"JAX {jax.__version__}: {devices}", flush=True)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not any(arg in ("--help", "-h", "--self-test") for arg in args):
        require_gpu()
    os.environ.setdefault("WANDB_ENTITY", DEFAULT_ENTITY)
    tags = [tag.strip() for tag in os.environ.get("WANDB_TAGS", "").split(",") if tag.strip()]
    os.environ["WANDB_TAGS"] = ",".join(dict.fromkeys([*tags, "ace-only", "lstm", "spherical-memory"]))
    if __package__:
        from . import train_ace_rnn as trainer
    else:
        import train_ace_rnn as trainer
    # Put defaults first so explicit CLI values take precedence in argparse.
    forwarded = ["--wandb-project", DEFAULT_PROJECT, "--run-name", "ace_rnn_timse", *args]
    original_argv = sys.argv
    try:
        sys.argv = [sys.argv[0], *forwarded]
        trainer.main()
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    main()
