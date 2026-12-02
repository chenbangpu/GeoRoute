"""Explicit, version-pinned custom-mean-loss accumulation correction.

Transformers5.3.0 Trainer divides a custom sample-mean loss by the actual GA.
Accelerate1.12.0 then divides it again. This instance-local adapter cancels only
the latter division, without changing reported loss, sync policy or data cursor.
Opt-in only: never mutate a running Trainer or silently reinterpret old runs.
"""

from importlib.metadata import version
from types import MethodType


NORMALIZATION = "trainer_once_v1"


def use_trainer_mean_loss_normalization(trainer):
    if version("transformers") != "5.3.0" or version("accelerate") != "1.12.0":
        raise ValueError(
            "Revalidate mean-loss scaling for this Trainer/Accelerate version"
        )
    if (
        trainer.model_accepts_loss_kwargs is not False
        or trainer.compute_loss_func is not None
    ):
        raise ValueError("Adapter requires Trainer-normalized custom mean loss")
    if trainer.is_deepspeed_enabled:
        raise ValueError("Do not change DeepSpeed loss normalization")
    accelerator = trainer.accelerator
    if (
        accelerator.gradient_accumulation_steps
        != trainer.args.gradient_accumulation_steps
    ):
        raise ValueError("Trainer and Accelerator accumulation settings disagree")
    if getattr(trainer, "_eurekasi_loss_normalization", None) is not None:
        raise ValueError("Mean-loss normalization adapter already installed")
    original = accelerator.backward

    def backward_once(instance, loss, **kwargs):
        # Trainer already divided by current_gradient_accumulation_steps. Keep
        # that handling (including partial tails); cancel Accelerator's extra
        # configured-GA divisor, not Trainer's per-update divisor.
        return original(loss * instance.gradient_accumulation_steps, **kwargs)

    accelerator.backward = MethodType(backward_once, accelerator)
    trainer._eurekasi_loss_normalization = NORMALIZATION
