# Diffusion-model training entry point (Stage-2 / ControlLDM).
#
# Restored from DiffBIR v1 (PyTorch Lightning architecture), which matches the
# `lightning.trainer` / `BIRDataModule` / `model.callbacks.*` configs already
# present under diffusion_stage/configs/. Source:
#   https://github.com/xpixelgroup/DiffBIR  (commit f7544730, "first commit")
#
# Launch from inside diffusion_stage/, e.g.:
#   python train.py --config configs/train_cldm_full.yaml
from argparse import ArgumentParser

import pytorch_lightning as pl
from omegaconf import OmegaConf
import torch

from utils.common import instantiate_from_config, load_state_dict


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    pl.seed_everything(config.lightning.seed, workers=True)

    data_module = instantiate_from_config(config.data)
    model = instantiate_from_config(OmegaConf.load(config.model.config))
    # TODO: resume states saved in checkpoint.
    if config.model.get("resume"):
        load_state_dict(model, torch.load(config.model.resume, map_location="cpu"), strict=True)

    callbacks = []
    for callback_config in config.lightning.callbacks:
        callbacks.append(instantiate_from_config(callback_config))
    trainer = pl.Trainer(callbacks=callbacks, **config.lightning.trainer)
    trainer.fit(model, datamodule=data_module)


if __name__ == "__main__":
    main()
