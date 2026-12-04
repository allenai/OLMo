import os
from datetime import timedelta
from pathlib import Path
from typing import Tuple

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from olmo.checkpoint import FullCheckpointer
from olmo.config import OptimizerConfig, OptimizerType, TrainConfig
from olmo.exceptions import OLMoCheckpointError
from olmo.optim import Optimizer, build_optimizer
from olmo.util import wait_for


def opt_at(opt, idx, key):
    return list(opt.state.values())[idx][key]


def _init_model_and_optim(config: TrainConfig) -> Tuple[DDP, Optimizer]:
    model = DDP(torch.nn.Linear(4, 4).cuda(dist.get_rank()), find_unused_parameters=False)
    optim = build_optimizer(config, model)

    # update model
    model(torch.rand(4, 4).cuda(dist.get_rank())).sum().backward()
    optim.step()

    return model, optim


def _run_local_unsharded_checkpointer(rank: int, world_size: int, tmp_path: Path):
    # Set up world pg
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)

    # Initialize the process group
    dist.init_process_group("cpu:gloo,cuda:nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

    # init train config
    train_config = TrainConfig(
        optimizer=OptimizerConfig(name=OptimizerType.adamw, learning_rate=0.1, weight_decay=0.1)
    )

    # init model and optim
    model_1, optim_1 = _init_model_and_optim(train_config)

    # checkpoint
    checkpointer = FullCheckpointer(train_config)
    checkpoint_dir = tmp_path / "checkpoint"
    checkpointer.save_checkpoint(checkpoint_dir, model_1, optim_1, {})

    # init new model and optim state
    # assert the model weights, optim states are different
    model_2, optim_2 = _init_model_and_optim(train_config)

    # load from checkpoint into new model
    checkpointer.restore_checkpoint(checkpoint_dir, model_2, optim_2)

    # assert loaded model and optim state are same
    for key, val in model_1.state_dict().items():
        torch.testing.assert_close(torch.abs(model_2.state_dict()[key] - val).sum().item(), 0.0)

    torch.testing.assert_close(opt_at(optim_1, 0, "exp_avg"), opt_at(optim_2, 0, "exp_avg"))
    torch.testing.assert_close(opt_at(optim_1, 0, "exp_avg_sq"), opt_at(optim_2, 0, "exp_avg_sq"))

    # Shut down world pg
    dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires 2 or more CUDA devices")
def test_local_sharded_checkpointer(tmp_path: Path):
    world_size = torch.cuda.device_count()
    mp.spawn(
        _run_local_unsharded_checkpointer,
        args=(world_size, tmp_path),
        nprocs=world_size,
        join=True,
    )


def _run_full_checkpoint_write_failure(rank: int, tmp_path: Path, filename: str):
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["LOCAL_WORLD_SIZE"] = "2"
    os.environ["FS_LOCAL_RANK"] = str(rank)
    dist.init_process_group(
        "gloo",
        init_method=(tmp_path / "rendezvous").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=10),
    )
    try:
        config = TrainConfig(save_overwrite=False)
        model = DDP(torch.nn.Linear(4, 4))
        optim = build_optimizer(config, model)
        checkpointer = FullCheckpointer(config)
        checkpoint_dir = tmp_path / "checkpoint"
        if rank == 0:

            def create_conflicting_file(*args):
                (tmp_path / "checkpoint-tmp" / filename).touch()

            register_hook = (
                model.module.register_state_dict_pre_hook
                if filename == "model.pt"
                else optim.register_state_dict_pre_hook
            )
            hook = register_hook(create_conflicting_file)

        error_type = FileExistsError if rank == 0 else OLMoCheckpointError
        with pytest.raises(error_type, match=filename):
            checkpointer.save_checkpoint(checkpoint_dir, model, optim, {})

        (tmp_path / f"rank{rank}-handled").touch()
        wait_for(
            lambda: (tmp_path / f"rank{1 - rank}-handled").exists(),
            "Waiting for peer to observe the checkpoint failure",
            timeout=15.0,
        )
        if rank == 0:
            hook.remove()
        checkpointer.save_checkpoint(checkpoint_dir, model, optim, {})
        assert (checkpoint_dir / "model.pt").is_file()
        assert (checkpoint_dir / "optim.pt").is_file()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires the Gloo backend")
@pytest.mark.parametrize("filename", ["model.pt", "optim.pt"])
def test_full_checkpoint_write_failure_reaches_all_ranks(tmp_path: Path, filename: str):
    mp.spawn(_run_full_checkpoint_write_failure, args=(tmp_path, filename), nprocs=2)
