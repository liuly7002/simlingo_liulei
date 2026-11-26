# -*- coding: utf-8 -*-
"""第一阶段：保护官方 SimLingo 的驾驶参数与闭环控制路径。

继承当前 DecisionInteractionDrivingModel，保留原有六视角、Q1-Q4、未来世界、
反事实干预和轨迹修正训练逻辑。旧驾驶分支与新增交互分支共享冻结的基础参数，
但闭环控制默认走不包含新增视觉池化、相机身份和交互前缀的前视驾驶分支。

历史前视输入/解码逻辑参考本仓库 commit 2481d8b6cbe14f902bc18807af01b7db9fc7b4bf。
此阶段不将未经验证的交互轨迹修正交给 PID；research 模式供对照实验使用。
"""
from __future__ import annotations

import inspect
import os
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

import torch
from torch import Tensor
from torch.optim import AdamW
from torch.utils.checkpoint import checkpoint

from simlingo_training.models.decision_interaction_driving import (
    DecisionInteractionDrivingModel,
)
from simlingo_training.utils.custom_types import DrivingExample


class PreservedDecisionDrivingModel(DecisionInteractionDrivingModel):
    """只训练新模块；严格检查官方权重覆盖；闭环默认使用前视基准驾驶。"""

    # 白名单：相机身份 embedding 是六视角改造后新增的参数，不属于官方 ViT/MLP1。
    # 不使用「checkpoint missing_keys 全部解冻」：遗漏加载的旧参数不能参与训练。
    _NEW_MODULE_PREFIXES = (
        "interaction_reasoner.",
        "future_interaction_decoder.",
        "trajectory_refinement.",
        "vision_model.image_encoder.camera_identity_embedding.",
    )

    def __init__(self, cfg_data_module, processor, cache_dir, **cfg):
        super().__init__(cfg_data_module=cfg_data_module, processor=processor,
                         cache_dir=cache_dir, **cfg)
        self._pretrained_audit_passed = False
        self._reported_driving_mode = None
        self._original_weights_restored = False
        self._apply_parameter_protection()

    @classmethod
    def _is_new_key(cls, name: str) -> bool:
        return any(name.startswith(prefix) for prefix in cls._NEW_MODULE_PREFIXES)

    def _apply_parameter_protection(self):
        # 先全部冻结，再按名称白名单解冻。共享参数按对象身份判定，防止别名导致误解冻。
        groups = {}
        for name, param in self.named_parameters(remove_duplicate=False):
            groups.setdefault(id(param), (param, []))[1].append(name)
        for param, names in groups.values():
            new_flags = [self._is_new_key(name) for name in names]
            if any(new_flags) and not all(new_flags):
                raise RuntimeError(f"New/old parameter alias conflict: {names}")
            param.requires_grad_(all(new_flags))
            if not param.requires_grad:
                param.grad = None
        for prefix in self._NEW_MODULE_PREFIXES:
            if not any(name.startswith(prefix) for _, names in groups.values()
                       for name in names):
                raise RuntimeError(f"Expected trainable module missing: {prefix}")
        self._enforce_frozen_eval()
        self._assert_parameter_protection()

    def _assert_parameter_protection(self):
        for name, param in self.named_parameters(remove_duplicate=False):
            if bool(param.requires_grad) != self._is_new_key(name):
                raise RuntimeError(f"Unexpected requires_grad for {name}")

    def _enforce_frozen_eval(self):
        # requires_grad=False 不会关闭 dropout；特别是官方已训练的 LoRA dropout。
        # 保留冻结模块的 eval 状态，但不能对联合 Transformer 使用 no_grad：
        # 新交互 token 仍需要通过冻结 Transformer 得到输入梯度。
        self.vision_model.eval()
        self.language_model.eval()
        self.adaptors.eval()
        self.wp_encoder.eval()
        self.vision_model.image_encoder.camera_identity_embedding.train(self.training)

    def train(self, mode: bool = True):
        # Lightning 每次切换 train/eval 都会递归设置子模块的 training 状态。
        super().train(mode)
        if hasattr(self, "_pretrained_audit_passed"):
            self._enforce_frozen_eval()
        return self

    def _protected_tensor_groups(self):
        """旧参数与持久化 buffer 的别名分组；不重复统计共享词表等张量。"""
        groups = {}
        state_keys = set(self.state_dict().keys())
        named_tensors = list(self.named_parameters(remove_duplicate=False))
        named_tensors += list(self.named_buffers(remove_duplicate=False))
        for name, tensor in named_tensors:
            if name not in state_keys or self._is_new_key(name):
                continue
            groups.setdefault(id(tensor), (tensor, []))[1].append(name)
        return groups

    def _audit_original_state(self, state_dict: Mapping[str, Tensor]):
        """要求每个冻结的原始张量至少有一个同名同 shape 的 checkpoint 别名。

        train.py 已过滤不兼容权重，本检查在加载之前执行。不能用总 numel 覆盖率
        代替逐张量检查，否则大体量 LLM 会掩盖少量但关键的 route/query/head 遗漏。
        """
        missing = []
        conflicts = []
        protected = {}
        protected_numel = 0
        for tensor, aliases in self._protected_tensor_groups().values():
            compatible = [name for name in aliases if name in state_dict
                          and isinstance(state_dict[name], Tensor)
                          and tuple(state_dict[name].shape) == tuple(tensor.shape)]
            if not compatible:
                missing.append(" | ".join(aliases))
                continue
            source = state_dict[compatible[0]]
            # 共享参数在 state_dict 中可能有多个名字；若 checkpoint 数值冲突，
            # load_state_dict 的覆盖顺序将不再可控，直接拒绝继续训练。
            for name in compatible[1:]:
                value = state_dict[name]
                if value is not source and not torch.equal(source, value):
                    conflicts.append(f"{compatible[0]} != {name}")
            for name in aliases:
                protected[name] = source
            protected_numel += tensor.numel()
        if missing or conflicts:
            details = "\n".join([f"  [MISSING] {x}" for x in missing]
                                + [f"  [ALIAS_CONFLICT] {x}" for x in conflicts])
            raise RuntimeError(
                "[PRESERVE] Official SimLingo checkpoint cannot fully initialise "
                f"the protected driving branch (missing={len(missing)}, "
                f"conflicts={len(conflicts)}). Do not train with incomplete weights.\n"
                + details
            )
        print(f"[PRESERVE] Original tensor audit passed: "
              f"{len(self._protected_tensor_groups())} unique tensors, "
              f"{protected_numel:,} elements.", flush=True)
        return protected

    def load_state_dict(self, state_dict, strict: bool = True, **kwargs):
        # train.py 对官方 checkpoint 使用 strict=False；闭环 agent 对完整的训练
        # checkpoint 使用 strict=True。两个入口共用此保护类，无需修改 agent。
        self._pretrained_audit_passed = False
        self._original_weights_restored = False
        self._reported_driving_mode = None
        if kwargs.get("assign", False):
            raise ValueError("assign=True is unsupported: preserve shared parameter identities")
        if not strict:
            protected = self._audit_original_state(state_dict)
            # 仅加载官方旧参数，不能让同名但非官方的新模块污染本阶段初始化。
            # 将所有已验证的共享别名补齐，保证同一张量不会因加载顺序被覆盖。
            result = super().load_state_dict(protected, strict=False, **kwargs)
        else:
            # 完整 Stage-1 checkpoint 必须严格加载，包含新增模块和全部旧模块。
            result = super().load_state_dict(state_dict, strict=True, **kwargs)
            # 可选：评估时从原始官方 checkpoint 重新加载冻结分支，避免 ZeRO 导出
            # 或混合精度转换造成的细微舍入差异。仅覆盖原始模块，不覆盖已训练新模块。
            original_path = os.environ.get("SIMLINGO_ORIGINAL_CHECKPOINT", "").strip()
            if original_path:
                path = Path(original_path).expanduser()
                if not path.is_file():
                    raise FileNotFoundError(f"Official checkpoint not found: {path}")
                original = torch.load(str(path), map_location="cpu")
                if isinstance(original, dict) and isinstance(original.get("state_dict"), dict):
                    original = original["state_dict"]
                if not isinstance(original, dict):
                    raise TypeError("Expected official state_dict or Lightning checkpoint")
                protected = self._audit_original_state(original)
                super().load_state_dict(protected, strict=False)
                self._original_weights_restored = True
                print(f"[PRESERVE] Restored original driving tensors from {path}", flush=True)
        self._apply_parameter_protection()
        self._pretrained_audit_passed = True
        return result

    def _report_trainable_parameters(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = 0
        counts = {prefix: 0 for prefix in self._NEW_MODULE_PREFIXES}
        for name, param in self.named_parameters():
            if param.requires_grad:
                trainable += param.numel()
                for prefix in counts:
                    if name.startswith(prefix):
                        counts[prefix] += param.numel()
                        break
        for prefix, count in counts.items():
            print(f"[PRESERVE] TRAINABLE {prefix}: {count:,}", flush=True)
        print(f"[PRESERVE] total={total:,}, frozen={total-trainable:,}, "
              f"trainable={trainable:,}, ratio={100.0*trainable/max(total,1):.4f}%",
              flush=True)

    def configure_optimizers(self):
        if not self._pretrained_audit_passed:
            raise RuntimeError("[PRESERVE] Load and audit the official checkpoint before training.")
        self._assert_parameter_protection()
        self._report_trainable_parameters()
        # 保留 DrivingModel 的 AdamW / OneCycleLR 配置，仅修改优化器参数白名单。
        params = [p for p in self.parameters() if p.requires_grad]
        if not params:
            raise RuntimeError("No trainable parameters in preservation stage")
        optimizer = AdamW(params, lr=self.lr, weight_decay=self.weight_decay, betas=self.betas)
        if self.trainer.max_steps == -1:
            max_steps = self.trainer.estimated_stepping_batches
        else:
            max_steps = self.trainer.max_steps
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=self.lr, total_steps=max_steps,
            pct_start=self.pct_start,
        )
        return {"optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "frequency": 1, "interval": "step"}}

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        self._enforce_frozen_eval()
        self._assert_parameter_protection()

    def _forward_joint_transformer(self, interaction_outputs: Dict[str, Tensor]):
        # 冻结 LLM 保持 eval 后，内部 gradient checkpointing 通常不再生效。
        # 对原联合前向显式使用 non-reentrant checkpoint，仍保留新增 token 的梯度。
        # 完整场景与反事实场景都继承这条路径。
        forward = super()._forward_joint_transformer
        if self.training and torch.is_grad_enabled():
            return checkpoint(forward, interaction_outputs, use_reentrant=False)
        return forward(interaction_outputs)

    @torch.no_grad()
    def _original_front_predictions(self, example: DrivingExample, *, use_kv_cache: bool = False) -> Tuple[Tensor, Tensor, list]:
        """前视基准：两个原始 patch，不池化、不加相机身份、不插入交互 token。

        agent_simlingo.py 当前的前视相机参数、JPEG/Crop、两 patch 预处理及
        question_dict 模板与历史前视代码一致。复用其输入中的前两个 patch，
        将连续 384 个图像占位符恢复为原始 2*256=512 个，再执行原驾驶解码。
        这里用于闭环基准和 P0 训练，不读取任何标签或未来世界预测。
        """
        driving_input = example.driving_input
        pixels = driving_input.camera_images
        label = driving_input.prompt_inference
        if pixels.ndim != 6 or tuple(pixels.shape[1:3]) != (1, 12):
            raise RuntimeError(f"Expected [B,1,12,C,H,W] surround patches, got {tuple(pixels.shape)}")
        if label is None or len(label.placeholder_values) != pixels.shape[0]:
            raise RuntimeError("Protected driving requires original navigation prompt and placeholders")
        # 前视相机在固定六视角顺序中为第一个；每个相机有两个 patch。
        front = pixels[:, 0, :2].contiguous()
        b, patches, c, h, w = front.shape
        visual_model = self.vision_model.image_encoder.model
        visual = visual_model.extract_feature(front.reshape(b * patches, c, h, w))
        if visual.ndim != 3 or visual.shape[0] != b * patches or visual.shape[1] != 256:
            raise RuntimeError(f"Expected original 256 tokens per patch, got {tuple(visual.shape)}")
        visual = visual.reshape(b, patches * 256, visual.shape[-1])
        image_id = self.tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
        tp_id = self.tokenizer.convert_tokens_to_ids("<TARGET_POINT>")
        embedding = self.adaptors.language.embed_tokens
        query = self.adaptors.driving(example, inference=True)["inputs"]
        route, speed_wps, language = [], [], []
        # 兼容训练服务器上尚未增加 use_kv_cache 的旧版 LLM 接口。
        # False 时旧版直接沿用原始完整前缀解码；新版仍显式关闭缓存。
        # True 时必须确认接口支持，避免静默忽略用户的缓存配置。
        greedy_kwargs = {}
        if self.predict_language:
            parameters = inspect.signature(self.language_model.greedy_sample).parameters
            cache_parameter = parameters.get("use_kv_cache")
            if cache_parameter is not None and cache_parameter.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY,
            ):
                greedy_kwargs["use_kv_cache"] = use_kv_cache
            elif use_kv_cache:
                raise RuntimeError(
                    "p0_baseline_use_kv_cache=True requires an LLM greedy_sample "
                    "interface supporting use_kv_cache; set it to false or update llm.py."
                )
        for i in range(b):
            ids = label.phrase_ids[i, label.phrase_valid[i].bool()].long()
            image_pos = torch.where(ids == image_id)[0]
            if image_pos.numel() != 384:
                raise RuntimeError(f"Expected 384 input image placeholders, got {image_pos.numel()}")
            first = int(image_pos[0].item())
            end = int(image_pos[-1].item()) + 1
            if end - first != image_pos.numel():
                raise RuntimeError("Image placeholder block is not contiguous")
            # 原始前视 prompt 的 token 数为 512；其它语言 token 保持不变。
            ids = torch.cat((ids[:first], ids.new_full((visual.shape[1],), image_id), ids[end:]))
            prefix = embedding(ids.clamp(min=0, max=embedding.num_embeddings - 1)).unsqueeze(0)
            prefix[:, first:first + visual.shape[1], :] = visual[i:i + 1].to(prefix.dtype)
            # 精确复用原 WaypointInputAdaptor 的两点坐标编码，而非重新解释导航指令。
            tp_pos = torch.where(ids == tp_id)[0]
            values = label.placeholder_values[i]
            if tp_pos.numel() != 2 or tp_id not in values:
                raise RuntimeError("Protected driving expects two TARGET_POINT placeholders")
            coords = torch.as_tensor(values[tp_id], device=prefix.device,
                                     dtype=self.wp_encoder.mlp[0].weight.dtype)
            if tuple(coords.shape) != (2, 2):
                raise RuntimeError(f"Expected [2,2] target point coordinates, got {tuple(coords.shape)}")
            prefix[:, tp_pos, :] = self.wp_encoder(coords.unsqueeze(0)).to(prefix.dtype)
            mask = torch.ones(prefix.shape[:2], dtype=torch.bool, device=prefix.device)
            if self.predict_language:
                # 历史 SimLingo 使用完整前缀解码，不启用后续新增的 KV cache 优化。
                # 验证性能基线时优先保持原计算过程，而不是追求推理速度。
                if self.language_model.variant == 'OpenGVLab/InternVL2-4B':
                    eos_id = self.tokenizer.added_tokens_encoder['<|end|>']
                elif self.language_model.variant == 'OpenGVLab/InternVL2-2B':
                    eos_id = self.tokenizer.added_tokens_encoder['<|im_end|>']
                else:
                    eos_id = self.tokenizer.eos_token_id
                sampled, generated = self.language_model.greedy_sample(
                    prefix, eos_token_id=eos_id, max_new_tokens=100,
                    input_embed_matrix=embedding.weight,
                    logit_matrix=self.adaptors.language.lm_head.weight,
                    attention_mask=mask, **greedy_kwargs,
                )
                language.append(self.tokenizer.batch_decode(sampled, skip_special_tokens=True)[0])
            else:
                generated = prefix
            driving_query = query[i:i + 1].to(generated.dtype)
            sequence = torch.cat((generated, driving_query), dim=1)
            # 与历史 DrivingModel.forward 一致：生成语言之后直接追加 30 个
            # 原始驾驶 query，使用原预测头解码；不插入新的交互前缀。
            features, logits = self.language_model.forward(sequence)
            count = driving_query.shape[1]
            pred = self.adaptors.driving.get_predictions(features[:, -count:], logits[:, -count:])
            route.append(pred["route"])
            speed_wps.append(pred["speed_wps"])
        route = torch.cat(route, dim=0)
        speed_wps = torch.cat(speed_wps, dim=0)
        if not (torch.isfinite(route).all() and torch.isfinite(speed_wps).all()):
            raise RuntimeError("Non-finite protected driving prediction")
        return speed_wps, route, language

    def forward(self, example: DrivingExample, return_language: Optional[bool] = None,
                prompt_ids: Optional[Tensor] = None):
        # 保留原模型所有离线验证、训练可视化与其他调用行为；只针对目前 agent
        # 显式标记的 Bench2Drive 闭环入口切换控制分支。
        run_ids = getattr(example, "run_id", None)
        is_closed_loop = (getattr(example, "driving_label", None) is None
                          and isinstance(run_ids, (list, tuple))
                          and len(run_ids) > 0
                          and all(x == "bench2drive_eval" for x in run_ids))
        if not is_closed_loop:
            return super().forward(example, return_language=return_language, prompt_ids=prompt_ids)
        if not self._pretrained_audit_passed:
            raise RuntimeError("Protected closed-loop inference requires a loaded checkpoint")
        if self.training:
            raise RuntimeError("Closed-loop model must be in eval mode")
        mode = os.environ.get("SIMLINGO_PRESERVATION_MODE", "baseline").strip().lower()
        if mode not in {"baseline", "research"}:
            raise ValueError("SIMLINGO_PRESERVATION_MODE must be baseline or research")
        if self._reported_driving_mode != mode:
            if mode == "baseline":
                source = "original checkpoint restored" if self._original_weights_restored else "frozen exported checkpoint"
                print(f"[PRESERVE] Closed-loop mode=baseline ({source}); "
                      "original route and speed waypoints only; refinement not deployed.", flush=True)
            else:
                print("[PRESERVE] Closed-loop mode=research: unprotected joint predictions "
                      "are sent to PID; use only for controlled comparison.", flush=True)
            self._reported_driving_mode = mode
        if mode == "research":
            return super().forward(example, return_language=return_language, prompt_ids=prompt_ids)
        # 不运行未部署的新增预测头，避免把它们的诊断结果误标成真实 PID 输入。
        self.future_interaction_logits = None
        self.future_interaction_temporal_logits = None
        self.primary_spatial_attention = None
        self.contextual_interaction_tokens = None
        self.speed_wps, self.route, self.language = self._original_front_predictions(example)
        self.initial_speed_wps = self.speed_wps
        return self.speed_wps, self.route, self.language


# P0 residual model: keep the previous class unchanged for old Hydra checkpoints.
# Import here rather than modifying legacy model/ablation implementations.
import torch.nn.functional as F
from simlingo_training.models.decision_future_interaction import compute_future_interaction_losses
from simlingo_training.models.decision_interaction_reasoning import (
    compute_counterfactual_attention_suppression_loss,
    compute_counterfactual_future_world_losses,
    compute_decision_refinement_losses,
    compute_participant_spatial_attention_losses,
)
from simlingo_training.models.utils import summarise_losses
from simlingo_training.utils.custom_types import LanguageLabel
from simlingo_training.utils.internvl2_utils import get_custom_chat_template


class ResidualPreservedDecisionDrivingModel(PreservedDecisionDrivingModel):
    """P0: protected route + residual ego trajectory around the same frozen policy.

    Training uses an answer-free navigation prompt and actual greedy baseline
    predictions, NOT a teacher-forced driving head. The six-view decision context
    is also formed from this question in both training and deployment. Q1-Q4
    teacher forcing remains an auxiliary language/alignment task; it cannot
    replace the baseline or leak its answers into the refinement input.
    """

    def _original_front_predictions(self, example: DrivingExample):
        # Default is the previously validated full-prefix decoder. An optional
        # cache switch is saved in Hydra and applies equally to train/eval.
        return super()._original_front_predictions(
            example, use_kv_cache=bool(getattr(self, 'p0_baseline_use_kv_cache', False)))

    def _canonical_example(self, example):
        """Construct the ordinary navigation question used by the closed-loop agent.

        Only observed speed, image patches and original target-point coordinates
        are used. Never read the training answer or the future waypoint labels.
        The standard experiment uses target_point navigation and no safety flag.
        """
        inp = example.driving_input
        original = inp.prompt_inference
        if original is None:
            raise RuntimeError('P0 requires a navigation prompt with target points')
        batch_size = inp.camera_images.shape[0]
        tp_id = self.tokenizer.convert_tokens_to_ids('<TARGET_POINT>')
        if len(original.placeholder_values) != batch_size:
            raise RuntimeError('P0 placeholder batch size mismatch')
        speeds = inp.vehicle_speed.detach().float().reshape(batch_size, -1)
        if speeds.shape[1] != 1 or not torch.isfinite(speeds).all():
            raise RuntimeError('P0 expects one finite observed speed per sample')
        conversations = []
        for speed, placeholders in zip(speeds[:, 0].cpu().tolist(), original.placeholder_values):
            if tp_id not in placeholders or torch.as_tensor(placeholders[tp_id]).shape != (2, 2):
                raise RuntimeError('P0 requires two target-point coordinates per sample')
            prompt = (f'Current speed: {round(float(speed), 1)} m/s. '
                      'Target waypoint: <TARGET_POINT><TARGET_POINT>. What should the ego do next?')
            conversations.append([
                {'role': 'user', 'content': [{'type': 'text', 'text': prompt}, {'type': 'image'}]},
                {'role': 'assistant', 'content': [{'type': 'text', 'text': 'Waypoints:'}]},
            ])
        _, question = get_custom_chat_template(
            conversations, self.tokenizer, self.language_model.variant,
            num_image_tokens_total=384,
        )
        device = inp.camera_images.device
        label = LanguageLabel(
            phrase_ids=question['phrase_ids'].to(device),
            phrase_valid=question['phrase_valid'].to(device),
            phrase_mask=question['phrase_mask'].to(device),
            placeholder_values=original.placeholder_values,
            language_string=question['language_string'],
            loss_masking=torch.zeros_like(question['phrase_valid'], dtype=torch.bool, device=device),
        )
        return example._replace(driving_input=inp._replace(prompt=label, prompt_inference=label))

    @staticmethod
    def _is_closed_loop(example):
        run_ids = getattr(example, 'run_id', None)
        return (getattr(example, 'driving_label', None) is None
                and isinstance(run_ids, (list, tuple)) and bool(run_ids)
                and all(x == 'bench2drive_eval' for x in run_ids))

    def _decision_adaptor(self, example, canonical, teacher_adaptor):
        # Reuse the already encoded six-view and target-point features. The
        # existing helper transfers placeholders by token id, not by position.
        transfer = example._replace(driving_input=example.driving_input._replace(
            counterfactual_prompt=canonical.driving_input.prompt_inference))
        return self._build_counterfactual_adaptor_dict(transfer, teacher_adaptor)

    def _decision_context(self, decision):
        # The semantic tokens form a causal prefix. Run this prefix directly
        # in BOTH modes so the residual cannot depend on teacher-forced answers,
        # generated text length, padding or joint driving-query predictions.
        tokens = decision['interaction_tokens'].to(dtype=self._model_dtype())
        mask = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        return self.language_model.forward_features(
            embeddings=tokens, attention_mask=mask, position_ids=None, return_dict=True)

    def _teacher_interaction(self, teacher, decision, batch_slice=slice(None), *, intervened=False):
        """Use the same decision tokens to supervise the original Q1-Q4 text.

        In counterfactual samples copy the already intervened visual features to
        the teacher prompt, so both branches see the SAME removed actor region.
        """
        ids = teacher['language__ids'][batch_slice]
        valid = teacher['language_inputs_mask'][batch_slice].bool()
        features = teacher['language_inputs'][batch_slice]
        answer = teacher.get('language__ids_mask')
        answer = answer[batch_slice].bool() if isinstance(answer, Tensor) else torch.zeros_like(valid)
        if intervened:
            img_id = self.vision_model.image_encoder.img_context_token_id
            target_mask = ids == img_id
            source_mask = decision['language_ids'] == img_id
            if not torch.equal(target_mask.sum(1), source_mask.sum(1)):
                raise RuntimeError('P0 counterfactual image placeholder mismatch')
            features = features.clone()
            features[target_mask] = decision['raw_language_features'][source_mask].to(features.dtype)
        return dict(decision, raw_language_features=features,
                    raw_driving_queries=teacher['driving_inputs'][batch_slice],
                    language_ids=ids, language_valid=valid, answer_mask=answer)

    def _loss_weights(self):
        weights = super()._loss_weights()
        # These are frozen baseline metrics, not optimisation objectives. The
        # final ego loss and CF action losses train the residual; route is never
        # learned again from the changed multimodal context.
        weights.update(route_loss=0.0, speed_wps_loss=0.0,
                       initial_ego_waypoints_aux_loss=0.0,
                       counterfactual_route_invariance_loss=0.0,
                       diagnostic_actor_gate=0.0, diagnostic_raw_delta_m=0.0,
                       diagnostic_applied_delta_m=0.0, diagnostic_max_delta_m=0.0)
        return weights

    @staticmethod
    def _trajectory_metric(pred, target):
        target = target.to(device=pred.device, dtype=torch.float32)
        if target.shape != pred.shape:
            raise RuntimeError(f'P0 trajectory shape mismatch: {pred.shape} vs {target.shape}')
        values = F.smooth_l1_loss(pred.float(), target, reduction='none').sum(-1)
        return values, torch.ones_like(values, dtype=torch.long)

    def _residual_counterfactual_losses(self, example, teacher_adaptor, decision_adaptor,
                                      contextual_tokens, language_features, question_mask,
                                      question_valid, full_prediction, baseline_route,
                                      world_gt, world_valid, actor_status):
        # Preserve the original eligibility, masks, consistency and world losses.
        # The visual intervention acts ONLY on the research branch. In the paired
        # full/removed comparison the factual frozen baseline is held fixed, so
        # the estimated effect is entirely attributable to the residual module.
        b = contextual_tokens.shape[0]
        zero = contextual_tokens.float().sum(dim=(1, 2)) * 0.0
        zero = zero + self.interaction_reasoner.counterfactual_parameter_zero().float()
        zeros = torch.zeros_like(zero)
        names = (
            'counterfactual_visual_suppression_loss', 'counterfactual_language_consistency_loss',
            'counterfactual_action_target_loss', 'counterfactual_action_effect_loss',
            'counterfactual_route_invariance_loss', 'counterfactual_world_primary_removal_loss',
            'counterfactual_world_invariance_loss',
        )
        empty = {name: (zero, zeros) for name in names}
        diagnostics = {'counterfactual_selected': torch.zeros(b, dtype=torch.bool, device=zero.device)}
        if not bool(getattr(self, 'use_counterfactual_intervention_training', False)):
            return empty, diagnostics
        label = example.driving_label
        targets = (label.camera_attention_target, label.camera_attention_valid,
                   label.counterfactual_waypoints, label.counterfactual_waypoints_valid,
                   label.counterfactual_causal_score)
        if not all(isinstance(x, Tensor) for x in targets):
            raise RuntimeError('Counterfactual training requires spatial and replanned waypoint labels')
        spatial, spatial_valid, cf_waypoints, cf_valid, causal_score = targets
        spatial = spatial.to(device=zero.device, dtype=torch.float32)
        spatial_valid = spatial_valid.to(device=zero.device, dtype=torch.bool)
        cf_waypoints = cf_waypoints.to(device=zero.device, dtype=torch.float32)
        cf_valid = cf_valid.to(device=zero.device, dtype=torch.bool)
        causal_score = causal_score.to(device=zero.device, dtype=torch.float32)
        eligible = spatial_valid & cf_valid & (actor_status == 1) & world_valid
        selected = self._select_counterfactual_indices(eligible)
        if selected.numel() == 0:
            return empty, diagnostics
        diagnostics['counterfactual_selected'][selected] = True
        cf_teacher = self._build_counterfactual_adaptor_dict(example, teacher_adaptor)
        cf_decision = self._build_pre_language_interaction(
            decision_adaptor, batch_slice=selected,
            visual_intervention_target=spatial[selected],
            visual_intervention_valid=torch.ones(selected.numel(), dtype=torch.bool, device=zero.device),
        )
        cf_tokens = self._decision_context(cf_decision)
        cf_out = self._teacher_interaction(cf_teacher, cf_decision, selected, intervened=True)
        _, cf_language, _ = self._forward_joint_transformer(cf_out)
        cf_world = self.future_interaction_decoder(cf_tokens)
        cf_refined = self.trajectory_refinement(
            full_prediction['initial_waypoints'][selected], cf_tokens, cf_world['temporal_logits'])
        full_target = label.waypoints.to(device=zero.device, dtype=torch.float32)[selected]
        target_removed = cf_waypoints[selected]
        full_waypoints = full_prediction['final_waypoints'][selected]
        removed_waypoints = cf_refined['final_waypoints']
        if not (full_waypoints.shape == removed_waypoints.shape == full_target.shape == target_removed.shape):
            raise ValueError('Counterfactual and full-scene trajectory shapes differ')
        confidence = causal_score[selected].clamp(min=0.25, max=2.0)

        def smooth(pred, target):
            return F.smooth_l1_loss(pred.float(), target.float(), reduction='none').sum(-1).mean(-1)

        out = {}
        out['counterfactual_action_target_loss'] = (smooth(removed_waypoints, target_removed) * confidence, confidence)
        out['counterfactual_action_effect_loss'] = (
            smooth(full_waypoints - removed_waypoints, full_target - target_removed) * confidence, confidence)
        # Fixed route invariance is exact by construction; keep the old metric
        # key for monitoring against the expert route, but give it zero weight.
        route_error = smooth(baseline_route[selected], label.path.to(zero.device)[selected])
        out['counterfactual_route_invariance_loss'] = (route_error, torch.ones_like(route_error))
        out.update(compute_counterfactual_attention_suppression_loss(
            counterfactual_primary_attention=cf_decision['primary_spatial_attention'],
            intervention_mask=cf_decision['visual_intervention_mask'],
            valid_mask=torch.ones(selected.numel(), dtype=torch.bool, device=zero.device)))
        cf_question_mask, cf_question_valid = self._build_question_span_masks(cf_out['language_ids'], cf_out['answer_mask'])
        consistency_valid = (question_valid[selected] & cf_question_valid).float() * confidence
        out['counterfactual_language_consistency_loss'] = (
            self.interaction_reasoner.compute_counterfactual_language_consistency_loss(
                original_language_features=language_features[selected], counterfactual_language_features=cf_language,
                original_interaction_tokens=contextual_tokens[selected], counterfactual_interaction_tokens=cf_tokens,
                original_question_span_mask=question_mask[selected], counterfactual_question_span_mask=cf_question_mask,
                full_scene_waypoints=full_target, counterfactual_waypoints=target_removed,
                valid_mask=consistency_valid, minimum_change=float(getattr(self, 'counterfactual_language_min_change', 0.02))))
        out.update(compute_counterfactual_future_world_losses(
            counterfactual_logits=cf_world['grid_logits'], full_scene_target=world_gt[selected],
            valid_mask=world_valid[selected]))
        for key in names:
            if key in out:
                v, n = out[key]
                empty[key] = (torch.zeros_like(zero).scatter(0, selected, v.float()),
                              torch.zeros_like(zero).scatter(0, selected, n.float()))
        return empty, diagnostics

    def forward_loss(self, example: DrivingExample, per_sample: bool = False):
        if not self._pretrained_audit_passed:
            raise RuntimeError('P0 requires audited official driving weights')
        canonical = self._canonical_example(example)
        # Frozen baseline, including original front-view image tokens and actual
        # generated language, is identical to the successful baseline evaluator.
        initial, route, _ = self._original_front_predictions(canonical)
        teacher_adaptor = self._replace_multimodal_placeholders(example, inference=False)
        decision_adaptor = self._decision_adaptor(example, canonical, teacher_adaptor)
        decision = self._build_pre_language_interaction(decision_adaptor)
        contextual = self._decision_context(decision)
        teacher = self._teacher_interaction(teacher_adaptor, decision)
        _, language, driving = self._forward_joint_transformer(teacher)
        language_input = {'_ids': teacher['language_ids'], '_ids_mask': teacher['answer_mask']}
        loss_dict = self.adaptors.language.compute_loss(language, None, language_input, example)
        label = example.driving_label
        loss_dict.update(route_loss=self._trajectory_metric(route, label.path),
                         speed_wps_loss=self._trajectory_metric(initial, label.waypoints))
        world = self.future_interaction_decoder(contextual)
        world_target, time_target, valid, status = self._world_targets(example, world)
        refinement = self.trajectory_refinement(initial, contextual, world['temporal_logits'])
        loss_dict.update(compute_decision_refinement_losses(
            initial_waypoints=initial, final_waypoints=refinement['final_waypoints'],
            target_waypoints=label.waypoints, critical_actor_logits=refinement['critical_actor_logits'],
            critical_actor_status=status,
            actor_positive_weight=float(getattr(self, 'critical_actor_positive_weight', 18.0))))
        loss_dict.update(compute_future_interaction_losses(
            prediction_logits=world['grid_logits'], target_grid=world_target, valid_mask=valid,
            positive_weights=tuple(float(x) for x in getattr(self, 'future_interaction_positive_weights', (20., 20., 80.))),
            temporal_logits=world['temporal_logits'], temporal_target=time_target, critical_actor_status=status))
        question_mask, question_valid = self._build_question_span_masks(teacher['language_ids'], teacher['answer_mask'])
        loss_dict['language_interaction_alignment_loss'] = self.interaction_reasoner.compute_language_alignment_loss(
            language_features=language, contextual_interaction_tokens=contextual,
            question_span_mask=question_mask, valid_mask=question_valid,
            temperature=float(getattr(self, 'interaction_alignment_temperature', 0.1)))
        loss_dict['action_interaction_alignment_loss'] = self.interaction_reasoner.compute_action_alignment_loss(
            driving_features=driving, contextual_interaction_tokens=contextual)
        if bool(getattr(self, 'use_participant_spatial_attention_supervision', False)):
            spatial_gt, spatial_valid = label.camera_attention_target, label.camera_attention_valid
            if spatial_gt is None or spatial_valid is None:
                raise RuntimeError('Spatial supervision enabled without spatial targets')
            spatial_valid = spatial_valid.to(contextual.device).bool() & valid & (status == 1)
            loss_dict.update(compute_participant_spatial_attention_losses(
                primary_attention=decision['primary_spatial_attention'], target_attention=spatial_gt,
                valid_mask=spatial_valid))
        cf_losses, cf_diagnostics = self._residual_counterfactual_losses(
            example, teacher_adaptor, decision_adaptor, contextual, language, question_mask,
            question_valid, refinement, route, world_target, valid, status)
        loss_dict.update(cf_losses)
        only_losses = {k: v for k, v in loss_dict.items() if k.endswith('loss')}
        # Log the quantities that distinguish weak actor gating from weak residuals.
        # As zero-weight metrics they are available in both train and validation.
        delta = refinement['trajectory_delta'].detach().float().norm(dim=-1).mean(1)
        displacement = (refinement['final_waypoints'].detach().float() - initial.float()).norm(dim=-1)
        gate = refinement['interaction_gate'].detach().float()
        for key, values in {'diagnostic_actor_gate': gate, 'diagnostic_raw_delta_m': delta,
                            'diagnostic_applied_delta_m': displacement.mean(1),
                            'diagnostic_max_delta_m': displacement.amax(1)}.items():
            only_losses[key] = (values, torch.ones_like(values))
        if per_sample:
            predictions = {k: v for k, v in loss_dict.items() if not k.endswith('loss') and not k.endswith('log')}
            predictions.update(route_prediction=route.detach(), route_label=label.path,
                               speed_wps_label=label.waypoints,
                               speed_wps_initial_prediction=initial.detach(),
                               speed_wps_prediction=refinement['final_waypoints'].detach(),
                               final_ego_waypoints_prediction=refinement['final_waypoints'].detach(),
                               critical_actor_probability=torch.sigmoid(refinement['critical_actor_logits']).detach(),
                               critical_actor_status=status.detach(),
                               primary_spatial_attention=decision['primary_spatial_attention'].detach(),
                               language_alignment_valid=question_valid.detach(),
                               interaction_token_norms=contextual.detach().float().norm(dim=-1))
            predictions.update(cf_diagnostics)
            self._add_target_point_metadata(pred_labels=predictions, adaptor_dict=teacher_adaptor, example=example)
            return only_losses, predictions
        return summarise_losses(only_losses, weights=self._loss_weights()), {}

    @torch.no_grad()
    def forward(self, example: DrivingExample, return_language: Optional[bool] = None,
                prompt_ids: Optional[Tensor] = None):
        del prompt_ids
        closed = self._is_closed_loop(example)
        if closed:
            if not self._pretrained_audit_passed or self.training:
                raise RuntimeError('P0 closed-loop requires an audited checkpoint in eval mode')
            mode = os.environ.get('SIMLINGO_PRESERVATION_MODE', 'baseline').strip().lower()
            if mode not in {'baseline', 'research'}:
                raise ValueError('SIMLINGO_PRESERVATION_MODE must be baseline or research')
        else:
            # Offline validation/visualisation must evaluate the residual model
            # that is trained, not the old joint driving predictions.
            mode = 'research'
        # In closed loop use the original agent question exactly (including any
        # explicit user instruction). Standard training uses the same navigation
        # question constructed from observed speed and target-point coordinates.
        canonical = example if closed else self._canonical_example(example)
        self.initial_speed_wps, self.route, baseline_language = self._original_front_predictions(canonical)
        self.speed_wps = self.initial_speed_wps
        self.language = baseline_language
        self.future_interaction_logits = None
        self.future_interaction_temporal_logits = None
        self.primary_spatial_attention = None
        self.contextual_interaction_tokens = None
        if closed and self._reported_driving_mode != mode:
            print(f'[P0] Closed-loop mode={mode}; route=original SimLingo; '
                  f'ego={"original SimLingo" if mode == "baseline" else "baseline + learned residual"}', flush=True)
            self._reported_driving_mode = mode
        if mode == 'baseline':
            return self.speed_wps, self.route, self.language
        adaptor = self._replace_multimodal_placeholders(canonical, inference=True)
        decision = self._build_pre_language_interaction(adaptor)
        contextual = self._decision_context(decision)
        world = self.future_interaction_decoder(contextual)
        refined = self.trajectory_refinement(self.initial_speed_wps, contextual, world['temporal_logits'])
        self.speed_wps = refined['final_waypoints']
        if not torch.isfinite(self.speed_wps).all():
            raise RuntimeError('Non-finite P0 residual trajectory; refusing to send it to PID')
        self.future_interaction_logits = world['grid_logits']
        self.future_interaction_temporal_logits = world['temporal_logits']
        self.primary_spatial_attention = decision['primary_spatial_attention']
        self.contextual_interaction_tokens = contextual
        # Optional research-language generation is diagnostic only; it cannot
        # affect the baseline or the already computed residual. Keep the original
        # Q1-Q4 supervision path in forward_loss.
        if self.predict_language and (return_language is not False):
            self.language = []
            # For offline Q1-Q4/visualisation, retain the original question for
            # the language-only output. The decision prefix is always the
            # canonical navigation prefix and the driving outputs are fixed.
            language_adaptor = adaptor
            if not closed:
                transfer = example._replace(driving_input=example.driving_input._replace(
                    counterfactual_prompt=example.driving_input.prompt_inference))
                language_adaptor = self._build_counterfactual_adaptor_dict(transfer, adaptor)
            for i in range(self.route.shape[0]):
                valid = language_adaptor['language_inputs_mask'][i].bool()
                prompt = language_adaptor['language_inputs'][i, valid].unsqueeze(0)
                prefix = torch.cat((decision['interaction_tokens'][i:i+1], prompt), dim=1).to(self._model_dtype())
                mask = torch.ones(prefix.shape[:2], dtype=torch.bool, device=prefix.device)
                sampled, _ = self.language_model.greedy_sample(
                    prefix, eos_token_id=self._eos_token_id(), max_new_tokens=100,
                    input_embed_matrix=self.adaptors.language.embed_tokens.weight,
                    logit_matrix=self.adaptors.language.lm_head.weight, attention_mask=mask)
                self.language.append(self.tokenizer.batch_decode(sampled, skip_special_tokens=True)[0])
        # Existing offline predict_step uses NumPy for route interpolation;
        # convert the presentation outputs only (NumPy cannot handle BF16).
        if not closed:
            return self.speed_wps.float(), self.route.float(), self.language
        return self.speed_wps, self.route, self.language
