from model.RevIN import RevIN
import time
from utils.utils import *
from model.LTFAD import EnhancedLTFAD
from data_factory.data_loader import get_loader_segment
from metrics.metrics import *
from utils.evaluation_protocol import EVALUATION_PROTOCOL, METRIC_PROTOCOL, SIX_METRICS
from utils.inference_utils import TimestampWindows, TimestampAverage, series_from_loader, reconstruction_objective
from pathlib import Path
from torch.utils.data import DataLoader
import warnings
import numpy as np
import torch
import torch.nn.functional as F

from model.core import (ModelCoreMixin, PTWT_AVAILABLE, PTWTProcessor,
                        WaveletTransformer, complex_wavelet_transform, my_kl_loss)
warnings.filterwarnings('ignore')


def adjust_learning_rate(optimizer, epoch, lr_):
    lr_adjust = {epoch: lr_ * (0.5 ** ((epoch - 1) // 1))}
    if epoch in lr_adjust.keys():
        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr


class Solver(ModelCoreMixin):
    DEFAULTS = {}

    def __init__(self, config):
        self.__dict__.update(Solver.DEFAULTS, **config)
        for name, default in dict(feature_mode='full', conv_type='wavelet',
                                  reconstruction_mode='bidirectional', evidence_mode='both',
                                  aggregation_mode='topk', profile_steps=0, export_case=False,
                                  case_start=0).items():
            if not hasattr(self, name):
                setattr(self, name, default)
        self.device = torch.device(f"cuda:{getattr(self, 'gpu', 0)}" if getattr(self, 'use_gpu', True) and torch.cuda.is_available() else 'cpu')
        requested_path = Path(self.data_path)
        if requested_path.is_dir():
            data_root = requested_path
        else:
            # 数据可放在 <项目根>/dataset/<名> 或 <项目根>/<名>，两种都支持
            project_root = Path(__file__).resolve().parent
            data_root = next(
                (p for p in (project_root / 'dataset' / requested_path, project_root / requested_path)
                 if p.is_dir()),
                project_root / 'dataset' / requested_path,
            )
        self.dataset_root = str(data_root.resolve())

        self.train_loader = get_loader_segment(self.index, self.dataset_root, batch_size=self.batch_size,
                                               win_size=self.win_size, mode='train', dataset=self.dataset,
                                               step=self.step)
        self.test_loader = get_loader_segment(self.index, self.dataset_root, batch_size=self.batch_size,
                                              win_size=self.win_size, mode='test', dataset=self.dataset, step=self.step)
        # The selected paper/FIAD threshold source is the unlabelled test sequence.
        # Reuse its preprocessed arrays rather than loading the same large files twice.
        self.thre_loader = self.test_loader
        training_data, _ = series_from_loader(self.train_loader)
        if training_data.ndim != 2 or training_data.shape[1] != self.input_c or self.output_c != self.input_c:
            raise ValueError(f'Expected input_c=output_c={training_data.shape[-1]}, got {self.input_c}/{self.output_c}')
        self.build_model()

        # 初始化损失记录 - 更新为四个独立的重构损失
        self.loss_history = {
            'local_amplitude_to_global_recon': [], 'local_phase_to_global_recon': [],
            'global_amplitude_to_local_recon': [], 'global_phase_to_local_recon': [],
            'consistency': [], 'total': []
        }
        if self.loss_fuc == 'MAE':
            self.criterion = nn.L1Loss()
            self.criterion_keep = nn.L1Loss(reduction='none')
        elif self.loss_fuc == 'MSE':
            self.criterion = nn.MSELoss()
            self.criterion_keep = nn.MSELoss(reduction='none')
        # 启用GPU优化
        if self.device.type == 'cuda':
            torch.backends.cudnn.benchmark = False
            print(f"Use GPU: {torch.cuda.get_device_name(self.device)}")
            print(f"PTWT already: {PTWT_AVAILABLE}")

    def build_model(self):
        self.model = EnhancedLTFAD(
            win_size=self.win_size,
            d_model=self.d_model,
            local_size=self.local_size,
            global_size=self.global_size,
            channel=self.input_c,
            output_attention=True,
            conv_type=self.conv_type,
            feature_mode=self.feature_mode,
            device=str(self.device)
        )
        self.model.to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

    def _unpack_batch(self, batch):
        """
        兼容不同数据集 DataLoader 的返回格式。

        重点修复：
        - PUMP/SWaT/WaDi 这类数据集的 label 可能是 (B, L, 1)，旧版只接受
          <=2 维标签，会把它误判为没有标签，最终导致
          np.concatenate(test_labels) 报错。
        """
        import numpy as _np
        import torch as _torch

        def _is_array_like(x):
            return isinstance(x, (_torch.Tensor, _np.ndarray))

        def _ndim(x):
            if isinstance(x, _torch.Tensor):
                return x.dim()
            if isinstance(x, _np.ndarray):
                return x.ndim
            return -1

        def _shape(x):
            if isinstance(x, _torch.Tensor):
                return tuple(x.shape)
            if isinstance(x, _np.ndarray):
                return tuple(x.shape)
            return ()

        def _squeeze_label(x):
            # 常见标签形状: (B, L)、(B, L, 1)、(L, 1)
            if isinstance(x, _torch.Tensor):
                while x.dim() > 2 and x.shape[-1] == 1:
                    x = x.squeeze(-1)
                return x
            if isinstance(x, _np.ndarray):
                while x.ndim > 2 and x.shape[-1] == 1:
                    x = _np.squeeze(x, axis=-1)
                return x
            return x

        def _flatten(obj):
            if isinstance(obj, dict):
                priority_keys = [
                    "data", "input", "inputs", "x", "X",
                    "label", "labels", "y", "Y", "target", "targets"
                ]
                items = []
                used = set()
                for k in priority_keys:
                    if k in obj:
                        items.append(obj[k])
                        used.add(k)
                for k, v in obj.items():
                    if k not in used:
                        items.append(v)
                obj = items

            if isinstance(obj, (list, tuple)):
                out = []
                for item in obj:
                    out.extend(_flatten(item))
                return out

            return [obj]

        items = _flatten(batch)

        # 1. 找输入数据：优先找高维张量/数组。输入通常是 (B, L, C)。
        input_data = None
        input_pos = None
        for idx, item in enumerate(items):
            if _is_array_like(item) and _ndim(item) >= 2:
                shp = _shape(item)
                # 避免把 (B, L, 1) 标签误认为输入
                if not (_ndim(item) >= 3 and len(shp) > 0 and shp[-1] == 1):
                    input_data = item
                    input_pos = idx
                    break

        # 兜底：如果上面没有找到，就找第一个张量/数组
        if input_data is None:
            for idx, item in enumerate(items):
                if _is_array_like(item):
                    input_data = item
                    input_pos = idx
                    break

        if input_data is None:
            raise TypeError(
                "无法从 DataLoader batch 中找到输入张量。"
                f" batch 类型: {type(batch)}, 展开后元素类型: {[type(x) for x in items]}"
            )

        input_shape = _shape(input_data)

        # 2. 找标签：排除输入本身。
        labels = None
        for idx, item in enumerate(items):
            if idx == input_pos:
                continue
            if not _is_array_like(item):
                continue

            nd = _ndim(item)
            shp = _shape(item)

            # 标准情况: (B, L) 或 (L,)
            if nd <= 2:
                labels = item
                break

            # PUMP 常见情况: (B, L, 1)，需要 squeeze 成 (B, L)
            if nd >= 3 and len(shp) > 0 and shp[-1] == 1:
                labels = _squeeze_label(item)
                break

            # 兜底：如果前两维和输入一致，但最后一维不是输入通道数，也按标签处理
            if (
                len(input_shape) >= 2
                and len(shp) >= 2
                and shp[0] == input_shape[0]
                and shp[1] == input_shape[1]
                and (len(input_shape) < 3 or shp[-1] != input_shape[-1])
            ):
                labels = _squeeze_label(item)
                break

        return input_data, labels


    def run(self):
        all_train_time = time.time()
        print("Start running...")
        for epoch in range(self.num_epochs):
            epoch_loss_start = len(self.loss_history["total"])
            iter_count = 0
            train_time = 0.0
            self.model.train()
            for it, batch in enumerate(self.train_loader):
                input_data, labels = self._unpack_batch(batch)
                starttime = time.time()
                self.optimizer.zero_grad()
                iter_count += 1
                input = input_data.float().to(self.device)
                # RevIN归一化
                revin_layer = RevIN(num_features=self.input_c).to(self.device)
                x = revin_layer(input, 'norm')
                # 生成四个二维特征图：局部振幅、局部相位、全局振幅、全局相位
                x_local_amplitude, x_local_phase, x_global_amplitude, x_global_phase = self.generate_enhanced_features(
                    x)
                # 训练
                self.train(x_local_amplitude, x_local_phase, x_global_amplitude, x_global_phase)
                train_time += time.time() - starttime
                if (it + 1) % max(1, len(self.train_loader) // 10) == 0:
                    print(f"Training progress: epoch={epoch+1}/{self.num_epochs}, batch={it+1}/{len(self.train_loader)}, loss={self.loss_history['total'][-1]:.6f}", flush=True)
            epoch_losses = self.loss_history['total'][epoch_loss_start:]
            if not epoch_losses:
                raise RuntimeError("Training loader produced no batches")
            print(f"Epoch [{epoch + 1}/{self.num_epochs}] Loss: {np.mean(epoch_losses):.6f}, Time: {train_time:.2f}s")
            adjust_learning_rate(self.optimizer, epoch + 1, self.lr)

        self._sync_device()
        self.train_seconds = time.time() - all_train_time
        print("Training Finished!")
        print(f"All train time: {self.train_seconds:.3f}s")
        test_time = time.time()
        self.test()
        print(f"Test time: {time.time() - test_time:.3f}s")

    def train(self, x_local_amplitude, x_local_phase, x_global_amplitude, x_global_phase):
        # 提取原始特征用于重构损失计算
        x_local_original, x_global_original = self.extract_original_features(
            x_local_amplitude, x_local_phase, x_global_amplitude, x_global_phase)
        # 模型前向传播
        model_output = self.model(x_local_amplitude, x_local_phase, x_global_amplitude, x_global_phase)
        # 解析模型输出 - 现在返回8个输出
        (local_amplitude_to_global_reconstructions, local_phase_to_global_reconstructions,
         global_amplitude_to_local_reconstructions, global_phase_to_local_reconstructions,
         local_amplitude_features, local_phase_features,
         global_amplitude_features, global_phase_features) = model_output
        total_loss, terms = reconstruction_objective(
            self.criterion, model_output, x_local_original, x_global_original,
            self.r, self.reconstruction_mode)
        total_loss.backward()
        self.optimizer.step()
        self.record_losses(*terms)


    def _score_loader_windows(self, loader, kk):
        scores = []
        with torch.no_grad():
            for _, batch in enumerate(loader):
                input_data, _ = self._unpack_batch(batch)
                scores.append(self._compute_window_anomaly_score(input_data, kk))
        if len(scores) == 0:
            return np.array([], dtype=float)
        return np.concatenate(scores, axis=0).reshape(-1)

    def _score_loader_timestamps(self, loader, kk, collect_labels=True):
        data, labels = series_from_loader(loader)
        windows = TimestampWindows(data, self.win_size, self.step)
        ordered = DataLoader(windows, batch_size=self.batch_size, shuffle=False,
                             num_workers=0, drop_last=False)
        average = TimestampAverage(len(data))
        with torch.no_grad():
            for inputs, starts in ordered:
                average.add(starts.numpy(), self._compute_window_anomaly_score(inputs, kk))
        self.last_timestamp_counts = average.count
        return average.finish(), labels if collect_labels else None

    def _sync_device(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    def profile_inference(self):
        if self.profile_steps < 1:
            return {}
        self.model.eval()
        data, _ = series_from_loader(self.test_loader)
        windows = TimestampWindows(data, self.win_size, self.step)
        inputs = next(iter(DataLoader(windows, batch_size=self.batch_size)))[0]
        with torch.no_grad():
            for _ in range(3):
                self._compute_window_anomaly_score(inputs, self.topk_k)
            self._sync_device()
            if self.device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(self.device)
            samples = []
            for _ in range(self.profile_steps):
                self._sync_device()
                started = time.perf_counter()
                self._compute_window_anomaly_score(inputs, self.topk_k)
                self._sync_device()
                samples.append(time.perf_counter() - started)
        stats = dict(profile_steps=self.profile_steps, profile_warmup=3,
                     profile_batch_size=len(inputs), inference_batch_mean_s=float(np.mean(samples)),
                     inference_batch_std_s=float(np.std(samples)),
                     parameter_count=sum(p.numel() for p in self.model.parameters()),
                     cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device) if self.device.type == 'cuda' else None)
        print(f'Inference profile: {stats}')
        return stats

    def export_case_data(self, run_dir):
        if not self.export_case:
            return
        data, labels = series_from_loader(self.test_loader)
        if not 0 <= self.case_start < len(data):
            raise ValueError(f'case_start must be in [0,{len(data)-1}]')
        start = min(self.case_start, max(0, len(data) - self.win_size))
        case = TimestampWindows(data[start:start+self.win_size], self.win_size, self.step)[0][0]
        self._capture_case = True
        try:
            with torch.no_grad():
                self._compute_window_anomaly_score(torch.from_numpy(case[None]), self.topk_k)
        finally:
            self._capture_case = False
        self.case_arrays['timestamp'] = np.arange(start, min(start+self.win_size, len(data)))
        if labels is not None:
            self.case_arrays['labels'] = labels[start:start+self.win_size]
        np.savez_compressed(run_dir / 'case_features.npz', **self.case_arrays)
        print(f'Case feature export: {run_dir / "case_features.npz"}; actual start={start}')

    def _test_paper_protocol(self, kk):
        # Paper threshold equation: training window positions + threshold timestamps.
        # Six-metric/PA/VUS functions remain exactly the historical FIAD functions.
        self.model.eval()
        train_energy = self._score_loader_windows(self.train_loader, kk)
        threshold_energy, _ = self._score_loader_timestamps(self.thre_loader, kk, collect_labels=False)
        if not train_energy.size or not threshold_energy.size:
            raise RuntimeError("Training/threshold loader produced no evaluation scores")
        thresh = np.percentile(np.concatenate([train_energy, threshold_energy]), 100 - self.anormly_ratio)
        print(f"anormly_ratio: {self.anormly_ratio}")
        print(f"thresh: {thresh:.6f}")

        self._sync_device()
        scoring_started = time.perf_counter()
        test_energy, gt = self._score_loader_timestamps(self.test_loader, kk)
        self._sync_device()
        inference_seconds = time.perf_counter() - scoring_started
        if gt is None:
            raise RuntimeError('Test loader has no physical-timestamp labels')
        counts = self.last_timestamp_counts.copy()
        pred = (test_energy > thresh).astype(int)
        print(f"test_energy.shape: {test_energy.shape}")
        print(f"test_labels.shape: {gt.shape}")
        print(f"pred.shape: {pred.shape}, gt.shape: {gt.shape}")

        from sklearn.metrics import accuracy_score, precision_recall_fscore_support
        raw_accuracy = accuracy_score(gt, pred)
        raw_precision, raw_recall, raw_f_score, _ = precision_recall_fscore_support(
            gt, pred, average='binary', zero_division=0)
        raw_pred = pred.copy()
        scores = combine_all_evaluation_scores(pred, gt, test_energy)
        for key, value in scores.items():
            print(f'{key:21} : {value:.4f}')
        # The historical FIAD wrapper has already modified pred in-place with PA.
        accuracy = accuracy_score(gt, pred)
        precision, recall, f1, _ = precision_recall_fscore_support(gt, pred, average='binary')
        print("=" * 60)
        print("Final evaluation results  (six paper metrics, point-adjusted)")
        for name in SIX_METRICS:
            print(f"{name:21} : {scores[name]:.6f}")
        print(f"evaluation_protocol: {EVALUATION_PROTOCOL}")

        import csv, json, os
        from pathlib import Path
        parameter_names = (
            "dataset", "data_path", "index", "win_size", "local_size", "global_size",
            "anormly_ratio", "batch_size", "num_epochs", "step", "input_c", "output_c",
            "r", "topk_k", "lr", "d_model", "seed", "loss_fuc", "mode", "devices",
            "use_gpu", "use_multi_gpu", "model_save_path", "result_dir", "checkpoint", "run_id", "log_path",
            "feature_mode", "conv_type", "reconstruction_mode", "evidence_mode", "aggregation_mode", "dataset_root",
            "profile_steps", "export_case", "case_start")
        row = {name: getattr(self, name, None) for name in parameter_names}
        profile = self.profile_inference()
        row.update(evaluation_protocol=EVALUATION_PROTOCOL, metric_protocol=METRIC_PROTOCOL,
                   threshold_train_granularity='window_position', threshold_sequence_granularity='timestamp',
                   threshold_source='test_unlabeled', threshold=float(thresh), test_timestamp_count=len(gt),
                   min_window_coverage=int(counts.min()), max_window_coverage=int(counts.max()),
                   inference_sequence_seconds=inference_seconds, **profile)
        row['training_seconds'] = getattr(self, 'train_seconds', None)
        row['parameter_count'] = sum(p.numel() for p in self.model.parameters())
        row.update(status='pending', raw_accuracy=raw_accuracy,
                   raw_precision=raw_precision, raw_recall=raw_recall, raw_f_score=raw_f_score,
                   Accuracy=accuracy, Precision=precision, Recall=recall, F_score=f1,
                   **scores)
        result_dir = Path(getattr(self, "result_dir", "result"))
        result_dir.mkdir(parents=True, exist_ok=True)
        csv_path = result_dir / (self.dataset + ".csv")
        existing_rows, fields = [], list(row)
        if csv_path.exists():
            with csv_path.open(newline='', encoding='utf-8-sig') as f:
                reader = csv.DictReader(f)
                fields = list(reader.fieldnames or [])
                existing_rows = list(reader)
            fields += [name for name in row if name not in fields]
        with csv_path.open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader(); writer.writerows(existing_rows); writer.writerow(row)
        run_id = getattr(self, 'run_id', 'manual')
        run_dir = result_dir / 'runs' / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        if getattr(self, 'export_score_cache', False):
            np.savez_compressed(run_dir / 'score_cache.npz', train_energy=train_energy,
                                threshold_energy=threshold_energy, test_energy=test_energy,
                                ground_truth=gt, window_count=counts)
        (run_dir / 'result.json').write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding='utf-8')
        with (run_dir / 'timestamp_scores.csv').open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(['timestamp', 'anomaly_score', 'ground_truth', 'raw_prediction', 'pa_prediction', 'window_count'])
            writer.writerows(zip(range(len(gt)), test_energy, gt, raw_pred, pred, counts))
        self.export_case_data(run_dir)
        self.last_evaluation = row
        return accuracy, precision, recall, f1

    def test(self):
        print("\nStart testing")
        print("=" * 60)
        return self._test_paper_protocol(self.topk_k)


    def record_losses(self, local_amplitude_to_global_recon_loss, local_phase_to_global_recon_loss,
                      global_amplitude_to_local_recon_loss, global_phase_to_local_recon_loss,
                      consistency_loss, total_loss):
        """记录各项损失"""
        self.loss_history['local_amplitude_to_global_recon'].append(local_amplitude_to_global_recon_loss.item())
        self.loss_history['local_phase_to_global_recon'].append(local_phase_to_global_recon_loss.item())
        self.loss_history['global_amplitude_to_local_recon'].append(global_amplitude_to_local_recon_loss.item())
        self.loss_history['global_phase_to_local_recon'].append(global_phase_to_local_recon_loss.item())
        self.loss_history['consistency'].append(consistency_loss.item())
        self.loss_history['total'].append(total_loss.item())

