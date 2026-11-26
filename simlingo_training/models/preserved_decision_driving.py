# -*- coding: utf-8 -*-
"""第一阶段：保护官方 SimLingo 的驾驶参数与闭环控制路径。

继承当前 DecisionInteractionDrivingModel，保留原有六视角、Q1-Q4、未来世界、
反事实干预和轨迹修正训练逻辑。旧驾驶分支与新增交互分支共享冻结的基础参数，
但闭环控制默认走不包含新增视觉池化、相机身份和交互前缀的前视驾驶分支。

历史前视输入/解码逻辑参考本仓库 commit 2481d8b6cbe14f902bc18807af01b7db9fc7b4bf。
此阶段不将未经验证的交互轨迹修正交给 PID；research 模式供对照实验使用。
"""
from __future__ import annotations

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
    def _original_front_predictions(self, example: DrivingExample) -> Tuple[Tensor, Tensor, list]:
        """前视基准：两个原始 patch，不池化、不加相机身份、不插入交互 token。

        agent_simlingo.py 当前的前视相机参数、JPEG/Crop、两 patch 预处理及
        question_dict 模板与历史前视代码一致。复用其输入中的前两个 patch，
        将连续 384 个图像占位符恢复为原始 2*256=512 个，再执行原驾驶解码。
        这里仅用于闭环基准，不读取任何标签或未来世界预测。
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
                    attention_mask=mask, use_kv_cache=False,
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
