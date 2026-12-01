"""pi0.5 training configs for CALVIN, registered into openpi's config registry at import time of `register()`.

Configs (``<variant>`` is chosen at registration from the LeRobot repo id, default ``calvin/task_ABC_D``):

* ``pi05_calvin``       full fine-tune from pi05_base (openpi: > 70 GB GPU memory)
* ``pi05_calvin_lora``  LoRA fine-tune (gemma_2b_lora + gemma_300m_lora; openpi: > 22.5 GB)

CALVIN's ``rel_actions`` are already relative and scaled to [-1, 1] (gripper in {-1, 1}), so unlike some
openpi examples no DeltaActions transform is applied.
"""

import dataclasses
import pathlib

from typing_extensions import override

import openpi.models.model as _model
import openpi.models.pi0_config as pi0_config
import openpi.training.config as _config
import openpi.training.optimizer as _optimizer
import openpi.training.weight_loaders as weight_loaders
import openpi.transforms as _transforms

from . import calvin_policy

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "assets" / "openpi"
CHECKPOINT_DIR = REPO_ROOT / "checkpoints" / "openpi"
DEFAULT_REPO_ID = "calvin/task_ABC_D"
PI05_BASE = "gs://openpi-assets/checkpoints/pi05_base"
ACTION_HORIZON = 10


@dataclasses.dataclass(frozen=True)
class LeRobotCalvinDataConfig(_config.DataConfigFactory):
    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> _config.DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/image": "image",
                        "observation/wrist_image": "wrist_image",
                        "observation/state": "state",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )
        data_transforms = _transforms.Group(
            inputs=[calvin_policy.CalvinInputs(model_type=model_config.model_type)],
            outputs=[calvin_policy.CalvinOutputs()],
        )
        model_transforms = _config.ModelTransformFactory()(model_config)
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


def make_configs(repo_id: str = DEFAULT_REPO_ID) -> list[_config.TrainConfig]:
    data = LeRobotCalvinDataConfig(repo_id=repo_id, base_config=_config.DataConfig(prompt_from_task=True))
    common = dict(
        data=data,
        weight_loader=weight_loaders.CheckpointWeightLoader(f"{PI05_BASE}/params"),
        assets_base_dir=str(ASSETS_DIR),
        checkpoint_base_dir=str(CHECKPOINT_DIR),
        wandb_enabled=False,
    )
    lora_model = pi0_config.Pi0Config(
        pi05=True,
        action_horizon=ACTION_HORIZON,
        discrete_state_input=False,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
    )
    return [
        _config.TrainConfig(
            name="pi05_calvin",
            model=pi0_config.Pi0Config(pi05=True, action_horizon=ACTION_HORIZON, discrete_state_input=False),
            batch_size=256,
            lr_schedule=_optimizer.CosineDecaySchedule(
                warmup_steps=10_000, peak_lr=5e-5, decay_steps=1_000_000, decay_lr=5e-5
            ),
            optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
            ema_decay=0.999,
            num_train_steps=30_000,
            **common,
        ),
        _config.TrainConfig(
            name="pi05_calvin_lora",
            model=lora_model,
            batch_size=32,
            freeze_filter=lora_model.get_freeze_filter(),
            ema_decay=None,
            num_train_steps=30_000,
            **common,
        ),
    ]


def register(repo_id: str = DEFAULT_REPO_ID) -> None:
    """Adds (or replaces) the CALVIN configs in openpi's registry so its CLIs accept them by name."""
    for cfg in make_configs(repo_id):
        _config._CONFIGS_DICT[cfg.name] = cfg
        _config._CONFIGS[:] = [c for c in _config._CONFIGS if c.name != cfg.name] + [cfg]
