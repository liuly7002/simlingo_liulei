# -*- coding: utf-8 -*-
"""Read-only TensorBoard export of completed Bench2Drive evaluations.

Scores are read from the benchmark's result JSON, never reconstructed from
predicted trajectories. Invalid/infrastructure-failed routes are reported
separately and are not assigned an artificial driving score. Diagnostics are
exported by attempt after the route finishes, without touching CARLA control.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from datetime import datetime
from statistics import fmean


class EvaluationTensorBoard:
    def __init__(self, root, jobs, checkpoint, mode, seed):
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as exc:
            raise RuntimeError("TensorBoard is required for evaluation: pip install tensorboard") from exc
        self.writer_type = SummaryWriter
        self.root = Path(root) / 'tensorboard' / f'seed_{seed}' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        self.writer = SummaryWriter(log_dir=str(self.root / 'scores'))
        self.indices = {(job['name'], job['seed']): i for i, job in enumerate(jobs)}
        self.valid_records = {}
        self.failed = set()
        self.writer.add_text('run/checkpoint', str(checkpoint), 0)
        self.writer.add_text('run/mode', mode, 0)
        self.writer.add_scalar('progress/requested_route_files', len(jobs), 0)
        self.writer.flush()
        print(f'[TensorBoard] Evaluation logs: {self.root}', flush=True)

    @staticmethod
    def _numeric(value):
        if isinstance(value, (bool, int, float)) and math.isfinite(float(value)):
            return float(value)
        return None

    @classmethod
    def _scalar_tree(cls, writer, prefix, data, step):
        # JSON dictionaries such as returned_control, pid_debug and trajectory
        # summaries can be displayed as scalar curves. Skip strings and NaNs.
        for key, value in data.items():
            tag = f'{prefix}/{key}'
            if isinstance(value, dict):
                cls._scalar_tree(writer, tag, value, step)
            elif isinstance(value, list):
                for i, item in enumerate(value):
                    number = cls._numeric(item)
                    if number is not None:
                        writer.add_scalar(f'{tag}/{i}', number, step)
            else:
                number = cls._numeric(value)
                if number is not None:
                    writer.add_scalar(tag, number, step)

    def _export_diagnostics(self, job, pid):
        paths = sorted((job['viz_path'] / 'stage2_diagnostics').rglob('frames.jsonl'),
                       key=lambda p: p.stat().st_mtime_ns)
        if pid is not None:
            paths = [path for path in paths if path.parent.name.endswith(f'_pid{pid}')]
        else:
            # Skipped/previously completed JSON is not tied to a known process
            # ID. Preserve the earlier event files; never guess which attempt
            # generated the score now being imported.
            return
        for path in paths:
            out = self.root / 'frames' / f'{job["name"]}_seed{job["seed"]}' / path.parent.name
            with self.writer_type(log_dir=str(out)) as writer:
                writer.add_text('source/frames_jsonl', str(path), 0)
                with path.open(encoding='utf-8') as source:
                    for line in source:
                        try:
                            record = json.loads(line)
                            frame = int(record['frame'])
                        except (ValueError, KeyError, TypeError):
                            continue
                        if frame < 0:
                            continue
                        self._scalar_tree(writer, 'frame', {k: v for k, v in record.items() if k != 'frame'}, frame)

    def record_complete(self, job, pid=None):
        try:
            self._record_complete(job, pid)
        except Exception as exc:
            print(f'[TensorBoard] Score export failed for {job["name"]}: {exc}; original result JSON is retained.', flush=True)

    def _record_complete(self, job, pid=None):
        # The launcher calls this only after its original result_status check.
        data = json.loads(job['result_file'].read_text(encoding='utf-8'))
        records = data['_checkpoint']['records']
        key = (job['name'], job['seed'])
        index = self.indices[key]
        route_scores = []
        for i, record in enumerate(records):
            scores = record['scores']
            numeric = {k: self._numeric(scores.get(k)) for k in ('score_composed', 'score_route', 'score_penalty')}
            if any(value is None for value in numeric.values()):
                raise ValueError(f'Invalid benchmark score in {job["result_file"]}')
            status = str(record.get('status', ''))
            infractions = {name: len(values) for name, values in record.get('infractions', {}).items()
                           if isinstance(values, list)}
            route_scores.append(dict(numeric, route_success=float(status in ('Perfect', 'Completed'))))
            tag = f'routes/{job["name"]}/record_{i}'
            self._scalar_tree(self.writer, f'{tag}/scores', numeric, index)
            self._scalar_tree(self.writer, f'{tag}/infractions_count', infractions, index)
            self._scalar_tree(self.writer, f'{tag}/meta', record.get('meta', {}), index)
            self.writer.add_text(f'{tag}/status', status, index)
        self.writer.add_text('routes/index', f'{index}: {job["name"]} (seed={job["seed"]})', index)
        for name in route_scores[0]:
            self.writer.add_scalar(f'per_route_file/{name}', fmean(x[name] for x in route_scores), index)
        self.valid_records[key] = route_scores
        self.failed.discard(key)
        self._aggregate()
        try:
            self._export_diagnostics(job, pid)
        except (OSError, ValueError, TypeError) as exc:
            print(f'[TensorBoard] Diagnostics export warning: {exc}', flush=True)

    def record_failure(self, job, status):
        try:
            self._record_failure(job, status)
        except Exception as exc:
            print(f'[TensorBoard] Failure logging error: {exc}', flush=True)

    def _record_failure(self, job, status):
        key = (job['name'], job['seed'])
        self.failed.add(key)
        self.writer.add_text(f'failed/{job["name"]}', str(status), self.indices[key])
        self._aggregate()

    def _aggregate(self):
        # Aggregate over evaluated route records, not just successful driving.
        # Infrastructure failures do not silently count as valid zero scores.
        step = len(self.valid_records) + len(self.failed)
        all_records = [record for records in self.valid_records.values() for record in records]
        self.writer.add_scalar('progress/valid_route_files', len(self.valid_records), step)
        self.writer.add_scalar('progress/infrastructure_failed_route_files', len(self.failed), step)
        self.writer.add_scalar('progress/evaluated_route_records', len(all_records), step)
        if all_records:
            for name in all_records[0]:
                self.writer.add_scalar(f'aggregate/{name}', fmean(x[name] for x in all_records), step)
        self.writer.flush()

    def close(self):
        self.writer.close()
