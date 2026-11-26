# -*- coding: utf-8 -*-
"""TensorBoard support for the active SimLingo training/validation pipeline.

Keep the existing visualisation and per-source validation callbacks, but write
images and metrics through TensorBoard instead of W&B. No remote logging.
"""
from __future__ import annotations

import math
from argparse import Namespace
from collections.abc import Mapping
from pathlib import Path, PurePath
from types import MethodType

import numpy as np
import torch
from PIL import Image
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import Callback
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.utilities import rank_zero_only
from simlingo_training.callbacks.local_validation import LocalValidationMetricsCallback
from simlingo_training.callbacks.visualise import VisualiseCallback, once_per_step
from simlingo_training.models.utils import summarise_losses


def _safe_hparam_value(value, active=None):
    """Return only YAML-safe builtins; never serialize live model/processor objects.

    Lightning 2.4 saves the original hyperparameter dictionary in hparams.yaml
    even when default_hp_metric=False. DrivingModel.save_hyperparameters()
    includes the live HF processor and nested Hydra configuration. Some runtime
    objects implement custom pickle reducers which PyYAML cannot represent.
    Keep the full Hydra config in .hydra/config.yaml and log/args.txt; sanitize
    only the logger's copy, never the model's saved hyperparameters.
    """
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.str_):
        return str(value)
    if isinstance(value, PurePath):
        return str(value)
    if isinstance(value, (torch.dtype, torch.device)):
        return str(value)

    if active is None:
        active = set()
    identity = id(value)
    if identity in active:
        return '<recursive reference>'
    active.add(identity)
    try:
        if OmegaConf.is_config(value):
            # Do not evaluate arbitrary resolvers just to write logging metadata.
            plain = OmegaConf.to_container(value, resolve=False, enum_to_str=True)
            return _safe_hparam_value(plain, active)
        if isinstance(value, Namespace):
            return _safe_hparam_value(vars(value), active)
        if isinstance(value, Mapping):
            safe = {}
            for key, item in value.items():
                if type(key) not in (str, int, float, bool):
                    key = '<{}>'.format(type(key).__name__)
                safe[str(key)] = _safe_hparam_value(item, active)
            return safe
        if isinstance(value, (list, tuple)):
            return [_safe_hparam_value(item, active) for item in value]
        # Unknown runtime objects (e.g. processor/tokenizer/model) are recorded
        # by type only, without invoking their repr, __reduce__ or state export.
        cls = type(value)
        return '<runtime object: {}.{}>'.format(cls.__module__, cls.__qualname__)
    finally:
        active.remove(identity)


class SimLingoTensorBoardLogger(TensorBoardLogger):
    """Support YAML-safe hyperparameters and the legacy log_image interface."""

    @rank_zero_only
    def log_hyperparams(self, params, metrics=None, *args, **kwargs):
        # Sanitize BEFORE TensorBoardLogger stores params in self.hparams.
        # Merely disabling default_hp_metric does not disable hparams.yaml.
        # Forward optional arguments for compatibility with different PL versions.
        safe = _safe_hparam_value(params)
        if not isinstance(safe, dict):
            safe = {'hyperparameters': safe}
        return super().log_hyperparams(safe, metrics, *args, **kwargs)

    @rank_zero_only
    def log_image(self, key, images, step=None, **kwargs):
        del kwargs
        for index, image in enumerate(images):
            if isinstance(image, Image.Image):
                array = np.asarray(image.convert('RGB')).copy()
            else:
                array = np.asarray(image)
            if array.ndim == 2:
                array = np.repeat(array[..., None], 3, axis=2)
            if array.ndim != 3 or array.shape[-1] not in (1, 3, 4):
                raise ValueError(f'Expected HWC image for {key}, got {array.shape}')
            if array.shape[-1] == 4:
                array = array[..., :3]
            self.experiment.add_image(f'{key}/{index}', array, global_step=step, dataformats='HWC')


def make_tensorboard_logger(save_dir='tensorboard', name='train'):
    # Relative to the Hydra run directory; leave .hydra and checkpoint locations
    # unchanged so the closed-loop agent can still find the saved configuration.
    logger = SimLingoTensorBoardLogger(save_dir=str(Path(save_dir).resolve()), name=name,
                                       default_hp_metric=False, log_graph=False)
    return logger


def install_weighted_validation_capture(model):
    """Same single validation forward as the local callback, with actual weights.

    The original wrapper used summarise_losses(loss_dict) without _loss_weights,
    which would incorrectly select the best P0 checkpoint using frozen baseline
    losses and diagnostic-only scalars. Match forward_loss's training objective.
    """
    if getattr(model, '_local_validation_capture_installed', False):
        return

    def validation_step_with_outputs(self, batch, _batch_idx=0, dataloader_idx=0):
        del dataloader_idx
        loss_dict, pred_labels = self.forward_loss(batch, per_sample=True)
        get_weights = getattr(self, '_loss_weights', None)
        weights = get_weights() if callable(get_weights) else None
        output = summarise_losses(loss_dict, weights=weights)
        self.log_training_output(output, 'val')
        self.log('val/loss', output.loss, on_step=False, on_epoch=True,
                 prog_bar=True, logger=True, sync_dist=True,
                 batch_size=int(batch.driving_input.camera_images.shape[0]))
        detached_loss_dict = {k: (v.detach(), n.detach()) for k, (v, n) in loss_dict.items()}
        detached_predictions = {k: v.detach() if isinstance(v, torch.Tensor) else v
                                for k, v in pred_labels.items()}
        return {'loss': output.loss, 'outputs': output,
                'validation_loss_dict': detached_loss_dict,
                'validation_predictions': detached_predictions}

    model.validation_step = MethodType(validation_step_with_outputs, model)
    model._local_validation_capture_installed = True


class TensorBoardValidationMetricsCallback(LocalValidationMetricsCallback):
    """Mirror aggregated driving/LG validation metrics and saved images to TB."""

    def _summarize(self, stats, epoch):
        rows = super()._summarize(stats, epoch)
        self._tensorboard_summary_rows = rows
        return rows

    def on_validation_epoch_end(self, trainer, pl_module):
        self._tensorboard_summary_rows = []
        # Original implementation performs DDP gather, writes JSON/CSV/PNGs and
        # returns on nonzero ranks. Do not bypass its collectives.
        super().on_validation_epoch_end(trainer, pl_module)
        if not trainer.is_global_zero or not self._tensorboard_summary_rows:
            return
        logger = trainer.logger
        if not isinstance(logger, TensorBoardLogger):
            return
        writer = logger.experiment
        epoch = int(trainer.current_epoch)
        for row in self._tensorboard_summary_rows:
            source = str(row.get('source', 'all'))
            for key, value in row.items():
                if key in ('epoch', 'source') or not isinstance(value, (int, float, np.number)):
                    continue
                if math.isfinite(float(value)):
                    writer.add_scalar(f'validation/{source}/{key}', float(value), epoch)
        if self.save_visualizations:
            directory = self.output_dir / 'visualizations' / f'epoch_{epoch:04d}'
            for file in sorted(directory.glob('*.png')):
                with Image.open(file) as image:
                    writer.add_image(f'validation_visuals/{file.stem}',
                                     np.asarray(image.convert('RGB')).copy(), epoch, dataformats='HWC')
        writer.flush()


class OfflinePredictionTensorBoardCallback(Callback):
    """Log waypoint and route errors for the existing single-GPU predict entry."""

    def on_predict_start(self, trainer, pl_module):
        self.totals = {}
        self.batch_step = 0

    def on_predict_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if not trainer.is_global_zero or not isinstance(outputs, (tuple, list)) or len(outputs) < 5:
            return
        logger = trainer.logger
        if not isinstance(logger, TensorBoardLogger):
            return
        for name, pred, target in (('waypoint', outputs[0], outputs[3]), ('route', outputs[1], outputs[4])):
            if not isinstance(pred, torch.Tensor) or not isinstance(target, torch.Tensor) or pred.shape != target.shape:
                continue
            if pred.ndim != 3 or pred.shape[-1] != 2:
                continue
            error = (pred.float() - target.to(pred.device).float()).norm(dim=-1)
            valid = torch.isfinite(error).all(dim=1)
            error = error[valid]
            if not error.numel():
                continue
            for metric, values in ((f'{name}_ade_m', error.mean(dim=1)), (f'{name}_fde_m', error[:, -1])):
                total, count = self.totals.get(metric, (0.0, 0))
                self.totals[metric] = (total + values.sum().item(), count + values.numel())
                logger.experiment.add_scalar(f'predict_batch/{metric}', values.mean().item(), self.batch_step)
        self.batch_step += 1

    def on_predict_end(self, trainer, pl_module):
        if not trainer.is_global_zero or not isinstance(trainer.logger, TensorBoardLogger):
            return
        for name, (total, count) in self.totals.items():
            if count:
                trainer.logger.experiment.add_scalar(f'predict_summary/{name}', total / count, 0)
        trainer.logger.experiment.flush()


class TensorBoardVisualiseCallback(VisualiseCallback):
    """Preserve existing trajectory images, reusing P0 validation predictions."""

    def _visualise_training_examples(self, batch, waypoints, trainer, pl_module, name, language_pred=None):
        # NumPy does not support PyTorch BF16 tensors. This conversion is for
        # display only and never changes the tensors used by loss or control.
        if isinstance(waypoints, torch.Tensor):
            waypoints = waypoints.detach().float()
        label = batch.driving_label
        if label is not None:
            label = label._replace(path=label.path.float(), waypoints=label.waypoints.float())
            batch = batch._replace(driving_label=label)
        return super()._visualise_training_examples(batch, waypoints, trainer, pl_module, name,
                                                    language_pred=language_pred)

    @torch.no_grad()
    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if trainer.global_step % self.val_interval != 0 or batch_idx != 0:
            return
        predictions = outputs.get('validation_predictions', {}) if isinstance(outputs, dict) else {}
        speed, route = predictions.get('speed_wps_prediction'), predictions.get('route_prediction')
        if speed is None or route is None:
            # Legacy models without output capture retain the original forward.
            # Match mixed precision rather than forcing FP16 on BF16 checkpoints.
            precision = str(trainer.precision)
            dtype = torch.bfloat16 if 'bf16' in precision else torch.float16
            with torch.autocast(device_type='cuda', dtype=dtype,
                                enabled=torch.cuda.is_available() and 'mixed' in precision):
                speed, route, _ = pl_module.forward(batch, return_language=False)
        try:
            self._visualise_training_examples(batch, speed, trainer, pl_module, 'val_waypoints')
            self._visualise_training_examples(batch, route, trainer, pl_module, 'val_route')
        except Exception as exc:
            print('visualise_validation_examples', exc, flush=True)
        if hasattr(pl_module, 'clear_cache'):
            pl_module.clear_cache()

    @once_per_step
    @torch.no_grad()
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.global_step % self.interval != 0:
            return
        precision = str(trainer.precision)
        dtype = torch.bfloat16 if 'bf16' in precision else torch.float16
        with torch.autocast(device_type='cuda', dtype=dtype,
                            enabled=torch.cuda.is_available() and 'mixed' in precision):
            speed, route, language = pl_module.forward(batch, return_language=True)
        self._visualise_training_examples(batch, speed, trainer, pl_module, 'waypoints', language_pred=language)
        self._visualise_training_examples(batch, route, trainer, pl_module, 'route', language_pred=language)
        if hasattr(pl_module, 'clear_cache'):
            pl_module.clear_cache()
