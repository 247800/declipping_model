import torch


def get_checkpoints(run_dir, training_run, wandb_run_id):
    checkpoints_dir = run_dir / "checkpoints"
    if not checkpoints_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoints_dir}")
    checkpoints = {
        'best-avg': checkpoints_dir / f"{training_run}_{wandb_run_id}_best-avg.pt",
        'best-delta': checkpoints_dir / f"{training_run}_{wandb_run_id}_best-delta.pt",
        'epoch010': checkpoints_dir / f"{training_run}_{wandb_run_id}_epoch010.pt",
        'epoch020': checkpoints_dir / f"{training_run}_{wandb_run_id}_epoch020.pt",
        'epoch030': checkpoints_dir / f"{training_run}_{wandb_run_id}_epoch030.pt",
        'epoch040': checkpoints_dir / f"{training_run}_{wandb_run_id}_epoch040.pt",
        'epoch050': checkpoints_dir / f"{training_run}_{wandb_run_id}_epoch050.pt",
        'epoch060': checkpoints_dir / f"{training_run}_{wandb_run_id}_epoch060.pt",
        'epoch070': checkpoints_dir / f"{training_run}_{wandb_run_id}_epoch070.pt",
        'epoch080': checkpoints_dir / f"{training_run}_{wandb_run_id}_epoch080.pt",
        'epoch090': checkpoints_dir / f"{training_run}_{wandb_run_id}_epoch090.pt",
        'epoch100': checkpoints_dir / f"{training_run}_{wandb_run_id}_epoch100.pt",
        'last': checkpoints_dir / f"{training_run}_{wandb_run_id}_last.pt",
        'final': checkpoints_dir / f"{training_run}_{wandb_run_id}_final.pt",
    }
    for name, checkpoint_path in checkpoints.items():
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint '{name}' not found: {checkpoint_path}")
    return checkpoints

def load_checkpoint(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if "model_state_dict" in checkpoint:
        return (checkpoint["model_state_dict"], checkpoint.get("config", {}), checkpoint.get("epoch"))
    return checkpoint, {}, None


if __name__ == "__main__":
    checkpoints_dir = "checkpoints"