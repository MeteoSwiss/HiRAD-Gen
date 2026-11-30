# SPDX-FileCopyrightText: Copyright (c) 2023 - 2024 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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

from contextlib import nullcontext
import random

import torch
import numpy as np
import warnings
import mlflow
from omegaconf import DictConfig, OmegaConf
import os
import psutil
import time

from hirad.distributed import DistributedManager
from hirad.utils.env_info import get_env_info, flatten_dict

# Define safe CUDA profiler tools that fallback to no-ops when CUDA is not available
def cuda_profiler():
    if torch.cuda.is_available():
        return torch.cuda.profiler.profile()
    else:
        return nullcontext()


def cuda_profiler_start():
    if torch.cuda.is_available():
        torch.cuda.profiler.start()


def cuda_profiler_stop():
    if torch.cuda.is_available():
        torch.cuda.profiler.stop()


def profiler_emit_nvtx():
    if torch.cuda.is_available():
        return torch.autograd.profiler.emit_nvtx()
    else:
        return nullcontext()


def set_patch_shape(img_shape, patch_shape):
    img_shape_y, img_shape_x = img_shape
    patch_shape_y, patch_shape_x = patch_shape
    if (patch_shape_x is None) or (patch_shape_x > img_shape_x):
        patch_shape_x = img_shape_x
    if (patch_shape_y is None) or (patch_shape_y > img_shape_y):
        patch_shape_y = img_shape_y
    if patch_shape_x == img_shape_x and patch_shape_y == img_shape_y:
        use_patching = False
    else:
        use_patching = True
    if use_patching:
        if patch_shape_x != patch_shape_y:
            warnings.warn(
                f"You are using rectangular patches "
                f"of shape {(patch_shape_y, patch_shape_x)}, "
                f"which are an experimental feature."
            )
            raise NotImplementedError("Rectangular patch not supported yet")
        if patch_shape_x % 32 != 0 or patch_shape_y % 32 != 0:
            raise ValueError("Patch shape needs to be a multiple of 32")
    return use_patching, (img_shape_y, img_shape_x), (patch_shape_y, patch_shape_x)


def calculate_patch_per_iter(patch_num, max_patch_per_gpu, batch_size_per_gpu):
    if max_patch_per_gpu:
        if max_patch_per_gpu // batch_size_per_gpu < 1:
            raise ValueError(
                f"max_patch_per_gpu ({max_patch_per_gpu}) must be greater or equal to batch_size_per_gpu ({batch_size_per_gpu})."
            )
        max_patch_num_per_iter = min(
            patch_num, (max_patch_per_gpu // batch_size_per_gpu)
        )
        patch_iterations = (
            patch_num + max_patch_num_per_iter - 1
        ) // max_patch_num_per_iter
        patch_nums_iter = [
            min(max_patch_num_per_iter, patch_num - i * max_patch_num_per_iter)
            for i in range(patch_iterations)
        ]
    else:
        patch_nums_iter = [patch_num]
    return patch_nums_iter


def set_seed(rank):
    """
    Set seeds for Python's random (patch positions are drawn from it), NumPy and PyTorch to
    ensure reproducibility in distributed settings
    """
    random.seed(rank % (1 << 31))
    np.random.seed(rank % (1 << 31))
    torch.manual_seed(np.random.randint(1 << 31))


def configure_cuda_for_consistent_precision():
    """
    Configures CUDA and cuDNN settings to ensure consistent precision by
    disabling TensorFloat-32 (TF32) and reduced precision settings.
    """
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False


def compute_num_accumulation_rounds(total_batch_size, batch_size_per_gpu, world_size):
    """
    Calculate the total batch size per GPU in a distributed setting, log the batch size per GPU, ensure it's within valid limits,
    determine the number of accumulation rounds, and validate that the global batch size matches the expected value.
    """
    batch_gpu_total = total_batch_size // world_size
    batch_size_per_gpu = batch_size_per_gpu
    if batch_size_per_gpu is None or batch_size_per_gpu > batch_gpu_total:
        batch_size_per_gpu = batch_gpu_total
    num_accumulation_rounds = batch_gpu_total // batch_size_per_gpu
    if total_batch_size != batch_size_per_gpu * num_accumulation_rounds * world_size:
        raise ValueError(
            "total_batch_size must be equal to batch_size_per_gpu * num_accumulation_rounds * world_size"
        )
    return batch_gpu_total, num_accumulation_rounds


def update_learning_rate(optimizer, lr, lr_rampup, lr_decay, lr_decay_rate, cur_nimg):
    """Set every parameter group's learning rate for ``cur_nimg`` and return it.

    The rate is computed from ``lr`` at every call: a linear ramp-up over ``lr_rampup`` images,
    then a factor ``lr_decay`` every ``lr_decay_rate`` images after the ramp-up. It never builds
    on the optimizer's current value (which a resume restores from the checkpoint).
    """
    current_lr = lr
    if lr_rampup > 0:
        current_lr = lr * min(cur_nimg / lr_rampup, 1)
    if cur_nimg >= lr_rampup:
        current_lr *= lr_decay ** ((cur_nimg - lr_rampup) // lr_decay_rate)
    for g in optimizer.param_groups:
        g["lr"] = current_lr
    return current_lr


def handle_and_clip_gradients(model, grad_clip_threshold=None):
    """
    Handles NaNs and infinities in the gradients and optionally clips the gradients.

    Parameters:
    - model (torch.nn.Module): The model whose gradients need to be processed.
    - grad_clip_threshold (float, optional): The threshold for gradient clipping. If None, no clipping is performed.
    """
    # Replace NaNs and infinities in gradients
    for param in model.parameters():
        if param.grad is not None:
            torch.nan_to_num(
                param.grad, nan=0.0, posinf=1e5, neginf=-1e5, out=param.grad
            )

    # Clip gradients if a threshold is provided
    if grad_clip_threshold is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_threshold)


def check_model_health(model, step, logger):
    for name, param in model.named_parameters():
        # Check weights
        if not torch.isfinite(param).all():
            logger.warning(f"!!! Weights in {name} went NaN at step {step}")
            return False
        
        # Check gradients
        if param.grad is not None:
            if not torch.isfinite(param.grad).all():
                logger.warning(f"!!! Gradients in {name} went NaN at step {step}")
                return False
    return True


def is_time_for_periodic_task(
    cur_nimg, freq, done, batch_size, rank, rank_0_only=False
):
    """Should we perform a task that is done every `freq` samples?"""
    if rank_0_only and rank != 0:
        return False
    elif done:  # Run periodic tasks also at the end of training
        return True
    else:
        return cur_nimg % freq < batch_size

#TODO: When mlflow is working locally on a multi-node job, it runs into issue with writing
# to the same SQLite file. The current workaround is to only log system metrics from the
# main process. Find a workaround to log system metrics from all processes without causing 
# conflicts in the SQLite file, such as using separate files for each process or using 
# a different backend for mlflow tracking.
def init_mlflow(cfg: DictConfig, dist: DistributedManager, write_dir: str=".") -> None:
    if dist.rank==0:
        print("Started activating initial mlflow run")
        if cfg.logging.uri is not None:
            mlflow.set_tracking_uri(cfg.logging.uri)
        mlflow.set_experiment(experiment_name=cfg.logging.experiment_name)
        run_id = None
        if os.path.isfile(os.path.join(write_dir, 'run_id.txt')):
            with open(os.path.join(write_dir, 'run_id.txt'),'r') as f:
                run_id = f.read()
        if dist.world_size<=4 or cfg.logging.uri is None:
            mlflow.system_metrics.set_system_metrics_node_id("node-0")
        if run_id:
            mlflow.start_run(run_id=run_id, log_system_metrics=False if dist.world_size>4 else True)
        else:
            mlflow.start_run(run_name=cfg.logging.run_name, log_system_metrics=False if dist.world_size>4 else True)
        if run_id is None:
            run = mlflow.active_run()
            with open(os.path.join(write_dir, "run_id.txt"), 'w') as f:
                f.write(run.info.run_id)
            # log environment info if run is not continuing from previous checkpoint
            mlflow.log_params(flatten_dict(OmegaConf.to_object(cfg)))
        python_environment, git_diff = get_env_info(exclude_prefixes=['hirad', '__mp_main__'])
        mlflow.log_dict(python_environment, "environment.json")
        if git_diff:
            mlflow.log_text(git_diff, "git_diff.txt")
        mlflow.log_dict(cfg, "config.json")

    if dist.world_size > 4:
        torch.distributed.barrier()

    if cfg.logging.uri is not None:
        if (dist.rank!=0 and dist._local_rank==0) or (dist.rank==1 and dist.world_size>4):
            print("Started actvating sub mlflow run.")
            
            mlflow.set_tracking_uri(cfg.logging.uri)
            mlflow.system_metrics.set_system_metrics_node_id(f"node-{(dist.rank//4)}" 
                                                            if dist.rank!=1
                                                            else "node-0")
            mlflow.set_experiment(experiment_name=cfg.logging.experiment_name)
            with open(os.path.join(write_dir, "run_id.txt"), 'r') as f:
                run_id = f.read()
            mlflow.start_run(run_id=run_id, log_system_metrics=True)


def log_training_progress(logger0, logging_method, dist, cur_nimg, tick_start_nimg, tick_start_time,
                          tick_read_time, start_time, average_loss, average_loss_running_mean,
                          current_lr):
    """Log training progress metrics."""
    torch.cuda.synchronize()
    tick_end_time = time.time()
    fields = [
        f"samples {cur_nimg:<9.1f}",
        f"training_loss {average_loss:<7.2f}",
        f"training_loss_running_mean {average_loss_running_mean:<7.2f}",
        f"learning_rate {current_lr:<7.8f}",
        f"sec_per_tick {(tick_end_time - tick_start_time):<7.1f}",
        f"sec_per_sample {((tick_end_time - tick_start_time) / (cur_nimg - tick_start_nimg)):<7.4f}",
        f"sec_for_reading {tick_read_time:<7.4f}",
        f"total_sec {(tick_end_time - start_time):<7.1f}",
        f"cpu_mem_gb {(psutil.Process(os.getpid()).memory_info().rss / 2**30):<6.2f}",
    ]
    if torch.cuda.is_available():
        fields.append(f"peak_gpu_mem_gb {(torch.cuda.max_memory_allocated(dist.device) / 2**30):<6.2f}")
        fields.append(f"peak_gpu_mem_reserved_gb {(torch.cuda.max_memory_reserved(dist.device) / 2**30):<6.2f}")
        torch.cuda.reset_peak_memory_stats()
    logger0.info(" ".join(fields))

    if logging_method == "mlflow":
        mlflow.log_metric("training_loss", average_loss, cur_nimg)
        mlflow.log_metric("training_loss_running_mean", average_loss_running_mean, cur_nimg)
        mlflow.log_metric("learning_rate", current_lr, cur_nimg)
