import torch
import math
import random
import numpy as np
import os
from datetime import datetime
from config.config import Config


def set_seed(seed):
    """
    Set random seeds for reproducibility (NOTE: in some cases the reproducibility is limited even with fixed seed)
    """
    random.seed(seed)  
    np.random.seed(seed)   
    torch.manual_seed(seed)   
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  
    torch.backends.cudnn.deterministic = True  
    torch.backends.cudnn.benchmark = False


def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    num_cycles: float = 0.5,
    last_epoch: int = -1,):
    """
    Code taken from pytorch library: https://docs.pytorch.org/torchtune/0.2/_modules/torchtune/modules/lr_schedulers.html#get_cosine_schedule_with_warmup
    """

    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return current_step / max(1, num_warmup_steps)

        progress = (current_step - num_warmup_steps) / max(
            1, num_training_steps - num_warmup_steps
        )

        cosine_lr_multiple = 0.5 * (
            1.0 + math.cos(math.pi * num_cycles * 2.0 * progress)
        )
        return max(0.0, cosine_lr_multiple)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda, last_epoch)


def save_experiment_info(config: Config, output_dir: str, experiment_type: str = "training"):
    """
    Saves the configuration and a timestamp for the experiment.
    
    Args:
        config: Configuration object
        output_dir: Directory to save experiment info
        experiment_type: Type of experiment ("training" or "pretrain")
    """
    os.makedirs(output_dir, exist_ok=True)
    
    config_file = os.path.join(output_dir, f"{experiment_type}_config.json")
    config.save_json(config_file)
    
    timestamp_file = os.path.join(output_dir, "timestamp.txt")
    with open(timestamp_file, 'w') as f:
        f.write(f"{experiment_type.capitalize()} Experiment: {config.experiment_name}\n")
        f.write(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Output Directory: {output_dir}\n")
        
        if experiment_type == "pretrain":
            f.write(f"WandB Project: {config.pretrain.project}\n")
            f.write(f"Epochs: {config.pretrain.epochs}\n")
            f.write(f"Learning Rate: {config.pretrain.lr}\n")
        else:
            f.write(f"WandB Project: {config.wandb.project}\n")
            f.write(f"Epochs: {config.wandb.hyperparameters.get('epochs', 'unknown')}\n")
            f.write(f"Learning Rate: {config.wandb.hyperparameters.get('lr', 'unknown')}\n")