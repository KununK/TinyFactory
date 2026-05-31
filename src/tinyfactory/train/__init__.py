from tinyfactory.config import ModelConfig, TrainConfig
from tinyfactory.train.pt import run_pt
from tinyfactory.train.sft import run_sft


def run_train(model_config: ModelConfig, train_config: TrainConfig) -> None:
    if train_config.stage == "sft":
        return run_sft(model_config, train_config)
    if train_config.stage == "pt":
        return run_pt(model_config, train_config)
    raise ValueError(f"unsupported train stage: {train_config.stage}")


__all__ = ["run_train", "run_sft", "run_pt"]
