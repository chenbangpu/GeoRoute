"""Opt-in Trainer FSDP1/HSDP integration for the validated Torch 2.7 stack.

No process group, CUDA context or environment variable is created on import.
Legacy DDP/DeepSpeed and running snapshots remain untouched.
"""

from contextlib import contextmanager
import copy
import json
import os
from pathlib import Path
import socket


def configuration(value):
    if not isinstance(value, dict) or value.get("backend") != "fsdp":
        raise ValueError("Expected an explicit distributed backend=fsdp")
    allowed = {
        "backend",
        "version",
        "sharding",
        "nodes",
        "processes_per_node",
        "transformer_layer_cls_to_wrap",
        "activation_checkpointing",
    }
    if set(value) - allowed:
        raise ValueError("Unknown FSDP settings: " + str(sorted(set(value) - allowed)))
    result = dict(
        backend="fsdp",
        version=1,
        sharding="hybrid_shard",
        nodes=2,
        processes_per_node=8,
        activation_checkpointing=True,
    )
    result.update(copy.deepcopy(value))
    for key in ("version", "nodes", "processes_per_node"):
        if type(result[key]) is not int or result[key] < 1:
            raise ValueError(key + " must be a positive integer")
    if result["version"] != 1:
        raise ValueError(
            "This adapter targets FSDP1; FSDP2 requires a separate validated adapter"
        )
    if result["nodes"] * result["processes_per_node"] < 2:
        raise ValueError(
            "FSDP requires at least two ranks; single-rank fallback is not sharded training"
        )
    if result["sharding"] not in ("full_shard", "hybrid_shard"):
        raise ValueError("Supported FSDP sharding: full_shard, hybrid_shard")
    if result["sharding"] == "hybrid_shard" and result["nodes"] < 2:
        raise ValueError("hybrid_shard requires at least two nodes")
    layers = result.get("transformer_layer_cls_to_wrap")
    if (
        not isinstance(layers, list)
        or not layers
        or any(not isinstance(x, str) or not x for x in layers)
    ):
        raise ValueError("Explicit transformer_layer_cls_to_wrap list required")
    if (
        len(layers) != len(set(layers))
        or type(result["activation_checkpointing"]) is not bool
    ):
        raise ValueError(
            "Duplicate wrap classes or nonboolean activation_checkpointing"
        )
    return result


def topology(settings, micro, global_batch=64, environ=None):
    settings = configuration(settings)
    env = os.environ if environ is None else environ
    world = int(env.get("WORLD_SIZE", 1))
    local_world = int(env.get("LOCAL_WORLD_SIZE", 1))
    rank = int(env.get("RANK", 0))
    local_rank = int(env.get("LOCAL_RANK", 0))
    expected = settings["nodes"] * settings["processes_per_node"]
    if world != expected or local_world != settings["processes_per_node"]:
        raise ValueError("torchrun world/local-world do not match the FSDP topology")
    if (
        not 0 <= rank < world
        or not 0 <= local_rank < local_world
        or rank % local_world != local_rank
    ):
        raise ValueError("Expected homogeneous, contiguous node-local rank placement")
    if type(micro) is not int or micro < 1 or global_batch % (world * micro):
        raise ValueError("global_batch must be divisible by world*micro")
    return dict(
        world=world,
        local_world=local_world,
        nodes=settings["nodes"],
        shard_size=local_world if settings["sharding"] == "hybrid_shard" else world,
        replicas=settings["nodes"] if settings["sharding"] == "hybrid_shard" else 1,
        micro=micro,
        global_batch=global_batch,
        ga=global_batch // (world * micro),
    )


def trainer_arguments(settings):
    settings = configuration(settings)
    return dict(
        fsdp=settings["sharding"] + " auto_wrap",
        fsdp_config=dict(
            version=1,
            transformer_layer_cls_to_wrap=settings["transformer_layer_cls_to_wrap"],
            use_orig_params=True,
            sync_module_states=True,
            cpu_ram_efficient_loading=False,
            forward_prefetch=False,
            backward_prefetch="BACKWARD_PRE",
            limit_all_gathers=True,
            activation_checkpointing=settings["activation_checkpointing"],
        ),
        gradient_checkpointing=False,
        ddp_find_unused_parameters=None,
    )


def validate_model(model, settings):
    settings = configuration(settings)
    actual = {type(m).__name__ for m in model.modules()}
    missing = set(settings["transformer_layer_cls_to_wrap"]) - actual
    if missing:
        raise ValueError("FSDP wrap classes absent from model: " + str(sorted(missing)))
    # Shared parameters must remain at the root or in their original tied unit.
    # Routing modules called by vision-merger hooks deliberately stay root-owned.
    if any(
        x in settings["transformer_layer_cls_to_wrap"]
        for x in ("GeoRoute", "SparseTransportBlock", "Qwen3VLVisionPatchMerger")
    ):
        raise ValueError("Do not auto-wrap hook-owned GeoRoute/merger modules")


def configure_trainer(trainer, settings):
    """Called after Trainer construction, BEFORE its first prepare()/update."""
    import torch
    from torch.distributed.fsdp import MixedPrecision

    settings = configuration(settings)
    if not trainer.is_fsdp_enabled or trainer.is_deepspeed_enabled:
        raise ValueError("Trainer must have FSDP enabled and DeepSpeed disabled")
    plugin = trainer.accelerator.state.fsdp_plugin
    if plugin.fsdp_version != 1 or not plugin.use_orig_params:
        raise ValueError(
            "FSDP1 use_orig_params=True is required for custom module audits"
        )
    strategy = plugin.sharding_strategy or plugin.reshard_after_forward
    if getattr(strategy, "name", str(strategy)).lower() != settings["sharding"]:
        raise ValueError(
            "Trainer sharding strategy differs from the requested topology"
        )
    plugin.state_dict_config = plugin.optim_state_dict_config = None
    plugin.set_state_dict_type("SHARDED_STATE_DICT")
    # Do not BF16-cast Qwen's nonpersistent FP32 rotary buffers. Reduce gradients
    # in FP32; low-precision forward is still BF16, like the existing SFT recipe.
    plugin.mixed_precision_policy = MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        buffer_dtype=torch.float32,
    )
    validate_model(trainer.model, settings)
    dist = torch.distributed
    if not dist.is_initialized():
        raise ValueError("FSDP process group is not initialized")
    record = dict(
        rank=dist.get_rank(),
        local_rank=int(os.environ["LOCAL_RANK"]),
        local_world=int(os.environ["LOCAL_WORLD_SIZE"]),
        host=socket.gethostname(),
        devices=torch.cuda.device_count(),
        device_identity=str(
            getattr(
                torch.cuda.get_device_properties(int(os.environ["LOCAL_RANK"])),
                "uuid",
                "",
            )
        ),
    )
    records = [None] * dist.get_world_size()
    dist.all_gather_object(records, record)
    local = settings["processes_per_node"]
    for start in range(0, len(records), local):
        node = records[start : start + local]
        if len({r["host"] for r in node}) != 1 or any(
            r["devices"] != local or r["local_world"] != local for r in node
        ):
            raise ValueError(
                "FSDP requires exactly one visible GPU per local rank and contiguous node placement"
            )
        if [r["local_rank"] for r in node] != list(range(local)):
            raise ValueError("Invalid local rank order")
    if len({r["host"] for r in records}) != settings["nodes"]:
        raise ValueError(
            "Physical node count does not match the requested FSDP allocation"
        )
    if any(not r["device_identity"] for r in records) or len(
        {r["device_identity"] for r in records}
    ) != len(records):
        raise ValueError(
            "GPU uniqueness across ranks was not established; refuse overlapping allocations"
        )
    # Accelerate 1.12 builds its load request from a fresh optimizer.state_dict().
    # Adam initializes moments lazily, so that request has no state entries: DCP
    # loads param_groups but silently omits the saved moments and step counters.
    # Keep the fix local to this opt-in Trainer, not a process-global monkeypatch.
    from types import MethodType

    trainer._load_optimizer_and_scheduler = MethodType(
        restore_trainer_optimizer_and_scheduler, trainer
    )


def load_fsdp_optimizer_checkpoint(plugin, accelerator, optimizer, model, checkpoint):
    """Allocate saved named optimizer state before loading an FSDP1 DCP.

    PyTorch's state-dict API initializes Adam's lazy moments and builds a named
    template using the model's actual shard groups before DCP fills it. Its
    counterpart then maps that state onto this allocation's parameters.
    """
    from torch.distributed.checkpoint import FileSystemReader, load
    from torch.distributed.checkpoint.state_dict import (
        get_optimizer_state_dict,
        set_optimizer_state_dict,
        StateDictOptions,
    )
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, StateDictType

    if (
        plugin.fsdp_version != 1
        or plugin.state_dict_type != StateDictType.SHARDED_STATE_DICT
    ):
        raise ValueError(
            "Optimizer resume requires the validated FSDP1 sharded checkpoint policy"
        )
    accelerator.wait_for_everyone()
    with FSDP.state_dict_type(
        model,
        plugin.state_dict_type,
        plugin.state_dict_config,
        plugin.optim_state_dict_config,
    ):
        # Use the MODEL's native shard group, not a flat WORLD_SIZE chunking.
        # With HSDP those differ: independently slicing moments across all ranks
        # silently assigns wrong optimizer slices to the replicated parameters.
        raw_optimizer = getattr(optimizer, "optimizer", optimizer)
        options = StateDictOptions(full_state_dict=False, cpu_offload=True)
        saved = get_optimizer_state_dict(model, raw_optimizer, options=options)
        state = {"optimizer": saved}
        load(state, storage_reader=FileSystemReader(Path(checkpoint) / "optimizer_0"))
        saved = state["optimizer"]
        if not saved.get("state"):
            raise ValueError(
                "Saved optimizer has no states; refuse a weights-only resume"
            )
        set_optimizer_state_dict(model, raw_optimizer, saved, options=options)


def restore_trainer_optimizer_and_scheduler(trainer, checkpoint):
    """Instance-bound replacement for Trainer's FSDP1 resume path only."""
    if checkpoint is None:
        return
    import torch

    plugin = trainer.accelerator.state.fsdp_plugin
    load_fsdp_optimizer_checkpoint(
        plugin, trainer.accelerator, trainer.optimizer, trainer.model, checkpoint
    )
    trainer.lr_scheduler.load_state_dict(
        torch.load(
            Path(checkpoint) / "scheduler.pt", map_location="cpu", weights_only=True
        )
    )


def logical_name(name):
    return ".".join(
        p
        for p in name.split(".")
        if p not in ("_fsdp_wrapped_module", "_checkpoint_wrapped_module")
    )


@contextmanager
def full_parameters(model):
    """All ranks enter; callback-only probes, never per-microbatch gathering."""
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    if FSDP.fsdp_modules(model):
        with FSDP.summon_full_params(
            model, recurse=True, writeback=False, rank0_only=False
        ):
            yield
    else:
        yield


def export_trainer_model(trainer, destination):
    """Collective full HF export; resumable periodic checkpoints stay sharded."""
    if not trainer.is_fsdp_enabled:
        trainer.save_model(str(destination))
        return
    plugin = trainer.accelerator.state.fsdp_plugin
    old = (
        plugin.state_dict_type,
        plugin.state_dict_config,
        plugin.optim_state_dict_config,
    )
    try:
        plugin.state_dict_config = plugin.optim_state_dict_config = None
        plugin.set_state_dict_type("FULL_STATE_DICT")
        trainer.save_model(str(destination))
    finally:
        (
            plugin.state_dict_type,
            plugin.state_dict_config,
            plugin.optim_state_dict_config,
        ) = old
