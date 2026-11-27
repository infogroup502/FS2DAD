"""Freq2D-AD 模型本体。

本文件由 solver.py 原样迁出，所有方法体逐字节未改动。
用 mixin 承载模型侧方法，使 self 语义与迁出前完全一致：

    model_core.py   模型本体：小波变换 / 二维特征图构建 / 异常评分
    solver.py       训练循环 / 推理调度 / 评测协议（metrics 与点调整均未改动）

论文对应关系：
    PTWTProcessor / WaveletTransformer / complex_wavelet_transform  -> 式(1)(2) 复小波与幅相
    ModelCoreMixin.generate_enhanced_features                       -> 3.3 长短上下文、3.4 二维特征图
    ModelCoreMixin.generate_single_scale_wavelet_features           -> 3.4 尺度块拼图
    ModelCoreMixin.extract_original_features                        -> 3.5/3.6 重构目标（图的第一行）
    ModelCoreMixin._compute_window_anomaly_score                    -> 式(7)(8)(9) 双证据评分
"""
import warnings

import numpy as np
import torch
import torch.nn.functional as F

from model.RevIN import RevIN

try:
    import ptwt
    PTWT_AVAILABLE = True
    print("The PTWT library is available, enabling GPU-accelerated wavelet transform.")
except ImportError:
    PTWT_AVAILABLE = False
    print("PTWT库未安装，使用备用方案")
    import pywt  # 备用方案
    print("请安装PTWT以获得GPU加速: pip install ptwt")

warnings.filterwarnings('ignore')


def my_kl_loss(p, q):
    """KL散度损失函数"""
    res = p * (torch.log(p + 0.0001) - torch.log(q + 0.0001))
    return torch.sum(res, dim=-1)


class PTWTProcessor:
    """使用PTWT进行GPU加速的小波变换处理器"""

    def __init__(self, wavelet='cmor1.5-1.0', mode='zero', scales=None):
        """
        初始化PTWT处理器
        参数:
            wavelet: 小波类型，如'cmor1.5-1.0'等复小波
            mode: 边界处理模式，如'zero', 'reflect', 'symmetric'
            scales: 分解尺度列表，如果None则自动生成
        """
        self.wavelet = wavelet
        self.mode = mode
        self.scales = scales

    def get_scales(self, length):
        """计算尺度"""
        if self.scales is not None:
            return self.scales

        # 自动生成尺度
        return np.arange(1, min(8, length // 2 + 1))

    def complex_wavelet_transform_ptwt(self, x):
        """
        使用PTWT进行复小波变换，提取振幅和相位信息
        参数:
            x: 输入信号, 形状为 (B, L, M, h, w)
        返回:
            amplitude: 振幅特征
            phase: 相位特征
        """
        B, L, M, h, w = x.shape
        device = x.device

        # 重塑为 (B*L*M, h, w)
        x_reshaped = x.reshape(-1, h, w)
        total_signals = x_reshaped.shape[0]

        # print(f"PTWT处理 {total_signals} 个信号，每个信号 {h}x{w} 大小")

        # 获取尺度
        scales_np = np.array(self.get_scales(min(h, w)), dtype=np.float32)
        num_scales = len(scales_np)

        # CWT remains independent per row/column. Batch the same transforms to
        # avoid repeated wavelet/FFT setup; bound FFT scratch memory with chunks.
        def transform_rows(rows):
            parts = []
            for offset in range(0, len(rows), 16384):
                coefficients, _ = ptwt.cwt(rows[offset:offset+16384], scales_np, self.wavelet)
                parts.append(coefficients)
            return torch.cat(parts, dim=1)

        try:
            row_coeff = transform_rows(x_reshaped.reshape(total_signals * h, w))
            row_coeff = row_coeff.reshape(num_scales, total_signals, h, w).permute(1, 0, 2, 3)
            row_amplitude = torch.abs(row_coeff).float()
            row_phase = torch.angle(row_coeff).float()
            del row_coeff
            column_rows = x_reshaped.permute(0, 2, 1).reshape(total_signals * w, h)
            col_coeff = transform_rows(column_rows)
            col_coeff = col_coeff.reshape(num_scales, total_signals, w, h).permute(1, 0, 3, 2)
            amplitude = (row_amplitude + torch.abs(col_coeff).float()) / 2
            phase = (row_phase + torch.angle(col_coeff).float()) / 2
        except Exception as error:
            raise RuntimeError('Complex wavelet feature construction failed; no zero-feature fallback') from error

        # 重塑回原始形状
        amplitude = amplitude.reshape(B, L, M, num_scales, h, w).contiguous()
        phase = phase.reshape(B, L, M, num_scales, h, w).contiguous()

        return amplitude, phase


class WaveletTransformer:
    """综合小波变换处理器，支持多种小波变换方法"""

    def __init__(self, use_ptwt=True, wavelet='cmor1.5-1.0', mode='zero', scales=None):
        """
        初始化小波变换处理器
        参数:
            use_ptwt: 是否使用PTWT进行GPU加速
            wavelet: 小波类型
            mode: 边界处理模式
            scales: 分解尺度
        """
        self.use_ptwt = use_ptwt and PTWT_AVAILABLE

        if self.use_ptwt:
            self.ptwt_processor = PTWTProcessor(wavelet, mode, scales)
            print(f"Using PTWT for GPU-accelerated wavelet transform, wavelet type: {wavelet}")
        else:
            print("使用CPU小波变换（较慢）")

    def transform(self, x):
        """
        执行小波变换
        参数:
            x: 输入信号, 形状为 (B, L, M, h, w)
        返回:
            amplitude: 振幅特征
            phase: 相位特征
        """
        if self.use_ptwt:
            return self.ptwt_processor.complex_wavelet_transform_ptwt(x)
        else:
            return self.fallback_cpu_transform(x)

    def fallback_cpu_transform(self, x):
        """
        CPU备选方案，使用pywt的CWT
        """
        B, L, M, h, w = x.shape
        device = x.device

        # 将数据转移到CPU
        x_cpu = x.detach().cpu().numpy()

        # 获取尺度
        scales = np.arange(1, min(8, min(h, w) // 2 + 1))
        num_scales = len(scales)

        # 重塑为 (B*L*M, h, w)
        x_reshaped = x_cpu.reshape(-1, h, w)
        total_signals = x_reshaped.shape[0]

        amplitude_array = np.zeros((total_signals, num_scales, h, w), dtype=np.float32)
        phase_array = np.zeros((total_signals, num_scales, h, w), dtype=np.float32)

        wavelet = 'cmor1.5-1.0'

        # 处理行方向
        for i in range(h):
            rows = x_reshaped[:, i, :]  # (total_signals, w)
            for sig_idx, row in enumerate(rows):
                try:
                    coeffs, _ = pywt.cwt(row, scales, wavelet)
                    amplitude_array[sig_idx, :, i, :] = np.abs(coeffs)
                    phase_array[sig_idx, :, i, :] = np.angle(coeffs)
                except:
                    amplitude_array[sig_idx, :, i, :] = 0
                    phase_array[sig_idx, :, i, :] = 0

        # 处理列方向
        col_amp_temp = np.zeros((total_signals, num_scales, w, h), dtype=np.float32)
        col_phase_temp = np.zeros((total_signals, num_scales, w, h), dtype=np.float32)
        for j in range(w):
            cols = x_reshaped[:, :, j]  # (total_signals, h)
            for sig_idx, col in enumerate(cols):
                try:
                    coeffs, _ = pywt.cwt(col, scales, wavelet)
                    col_amp_temp[sig_idx, :, j, :] = np.abs(coeffs)
                    col_phase_temp[sig_idx, :, j, :] = np.angle(coeffs)
                except:
                    col_amp_temp[sig_idx, :, j, :] = 0
                    col_phase_temp[sig_idx, :, j, :] = 0

        # 转置列特征
        col_amp_temp = col_amp_temp.transpose(0, 1, 3, 2)
        col_phase_temp = col_phase_temp.transpose(0, 1, 3, 2)

        # 合并行和列特征
        combined_amplitude = (amplitude_array + col_amp_temp) / 2
        combined_phase = (phase_array + col_phase_temp) / 2

        # 转换为张量
        amplitude = torch.from_numpy(combined_amplitude.reshape(B, L, M, num_scales, h, w)).float().to(device)
        phase = torch.from_numpy(combined_phase.reshape(B, L, M, num_scales, h, w)).float().to(device)

        return amplitude, phase


def complex_wavelet_transform(x, wavelet='cmor1.5-1.0', scales=None):
    """
    小波变换函数 - 支持多种后端
    参数:
        x: 输入信号, 形状为 (B, L, M, h, w)
        wavelet: 小波类型
        scales: 分解尺度
    返回:
        amplitude: 振幅特征
        phase: 相位特征
    """
    # 创建全局小波变换器（单例模式）
    if not hasattr(complex_wavelet_transform, 'transformer'):
        complex_wavelet_transform.transformer = WaveletTransformer(
            use_ptwt=True,
            wavelet=wavelet,
            mode='zero',
            scales=scales
        )

    return complex_wavelet_transform.transformer.transform(x)


class ModelCoreMixin:
    """模型侧方法宿主；由 Solver 继承，方法体与迁出前逐字节一致。"""

    def _compute_window_anomaly_score(self, input_data, kk):
        # Evaluation-only helper. Keep feature softmax for KL, but do not
        # softmax the final time-step anomaly score.
        input = input_data.float().to(self.device)
        revin_layer = RevIN(num_features=self.input_c).to(self.device)
        x = revin_layer(input, 'norm')
        B, L, M = x.shape

        x_local_amplitude, x_local_phase, x_global_amplitude, x_global_phase = self.generate_enhanced_features(x)
        model_output = self.model(x_local_amplitude, x_local_phase, x_global_amplitude, x_global_phase)
        (local_amplitude_to_global_reconstructions, local_phase_to_global_reconstructions,
         global_amplitude_to_local_reconstructions, global_phase_to_local_reconstructions,
         local_amplitude_features, local_phase_features,
         global_amplitude_features, global_phase_features) = model_output

        anomaly_score = 0.0
        case_evidence = []
        if self.aggregation_mode == 'mean':
            kk = M
        for u in range(len(local_amplitude_to_global_reconstructions)):
            local_amplitude_prob = F.softmax(local_amplitude_features[u].reshape(B, L, M, -1), dim=-1)
            local_phase_prob = F.softmax(local_phase_features[u].reshape(B, L, M, -1), dim=-1)
            global_amplitude_prob = F.softmax(global_amplitude_features[u].reshape(B, L, M, -1), dim=-1)
            global_phase_prob = F.softmax(global_phase_features[u].reshape(B, L, M, -1), dim=-1)

            kl_local_amp_phase = my_kl_loss(local_amplitude_prob, local_phase_prob)
            kl_global_amp_phase = my_kl_loss(global_amplitude_prob, global_phase_prob)
            kl_local_global_amp = my_kl_loss(local_amplitude_prob, global_amplitude_prob)
            kl_local_global_phase = my_kl_loss(local_phase_prob, global_phase_prob)
            kl_loss = (kl_local_amp_phase + kl_global_amp_phase) * self.r + (1 - self.r) * (
                    kl_local_global_amp + kl_local_global_phase)
            if self.reconstruction_mode == 'short_to_long':
                kl_loss = kl_local_amp_phase
            elif self.reconstruction_mode == 'long_to_short':
                kl_loss = kl_global_amp_phase

            local_recon_consistency = torch.sum(
                self.criterion_keep(local_amplitude_to_global_reconstructions[u],
                                    local_phase_to_global_reconstructions[u]), dim=-1)
            global_recon_consistency = torch.sum(
                self.criterion_keep(global_amplitude_to_local_reconstructions[u],
                                    global_phase_to_local_reconstructions[u]), dim=-1)
            if self.reconstruction_mode == 'short_to_long':
                recon_consistency = local_recon_consistency
            elif self.reconstruction_mode == 'long_to_short':
                recon_consistency = global_recon_consistency
            else:
                recon_consistency = local_recon_consistency * self.r + (1 - self.r) * global_recon_consistency

            kl_topk_values, _ = torch.topk(kl_loss, k=kk, dim=-1)
            kl_score = torch.mean(kl_topk_values, dim=-1)
            recon_topk_values, _ = torch.topk(recon_consistency, k=kk, dim=-1)
            recon_score = torch.mean(recon_topk_values, dim=-1)
            scale_score = (kl_score if self.evidence_mode == 'kl_only' else recon_score
                           if self.evidence_mode == 'reconstruction_only' else
                           kl_score * self.r + (1 - self.r) * recon_score)
            if getattr(self, '_capture_case', False):
                case_evidence.append((kl_loss.detach().cpu().numpy(),
                                      recon_consistency.detach().cpu().numpy()))
            anomaly_score += scale_score

        anomaly_score = anomaly_score / len(local_amplitude_to_global_reconstructions)
        result = anomaly_score.detach().cpu().numpy()
        if getattr(self, '_capture_case', False):
            self.case_arrays = dict(normalized_input=x.detach().cpu().numpy(), window_scores=result)
            for u, (kl, recon) in enumerate(case_evidence):
                self.case_arrays[f'kl_variables_{u}'] = kl
                self.case_arrays[f'reconstruction_variables_{u}'] = recon
                for name, maps in [('short_amplitude', x_local_amplitude), ('short_phase', x_local_phase),
                                   ('long_amplitude', x_global_amplitude), ('long_phase', x_global_phase)]:
                    self.case_arrays[f'{name}_{u}'] = maps[u].detach().cpu().numpy()
        return result

    def generate_enhanced_features(self, x):
        """生成四个二维特征图：局部振幅、局部相位、全局振幅、全局相位"""
        B, L, M = x.shape
        x_local_amplitude = []
        x_local_phase = []
        x_global_amplitude = []
        x_global_phase = []
        for index, localsize in enumerate(self.local_size):
            num = localsize
            global_size_val = self.global_size[index]
            # 生成基础局部窗口
            result_local = []
            front = num // 2
            back = num - front
            boundary = L - back
            for i in range(L):
                if i < front:
                    temp = x[:, 0, :].unsqueeze(1).repeat(1, front - i, 1)
                    temp1 = torch.cat((temp, x[:, 0:i, :]), dim=1)
                    temp1 = torch.cat((temp1, x[:, i:i + back, :]), dim=1)
                    result_local.append(temp1)
                elif i > boundary:
                    temp = x[:, L - 1, :].unsqueeze(1).repeat(1, back + i - L, 1)
                    temp1 = torch.cat((x[:, i - front:L, :], temp), dim=1)
                    result_local.append(temp1)
                else:
                    temp = x[:, i - front:i + back, :].reshape(B, -1, M)
                    result_local.append(temp)
            base_local_windows = torch.cat(result_local, axis=0).reshape(L, B, num, M).permute(1, 0, 3, 2)
            # 为每个基础局部窗口生成振幅和相位特征（使用小波变换）
            enhanced_local_amplitude, enhanced_local_phase = self.generate_single_scale_wavelet_features(
                x, base_local_windows, num, L, front, 'local')
            x_local_amplitude.append(enhanced_local_amplitude)
            x_local_phase.append(enhanced_local_phase)
            # 生成基础全局窗口
            num_1 = global_size_val + num # global_size + local_size
            result_global = []
            front_1 = num_1 // 2
            back_1 = num_1 - front_1
            boundary_1 = L - back_1
            for i in range(L):
                if i < front_1:
                    temp = x[:, 0, :].unsqueeze(1).repeat(1, front_1 - i, 1)
                    temp1 = torch.cat((temp, x[:, 0:i, :]), dim=1)
                    temp1 = torch.cat((temp1, x[:, i:i + back_1, :]), dim=1)
                    temp1 = torch.cat((temp1[:, 0:front_1 - front, :], temp1[:, front_1 + back:front_1 + back_1]),
                                      dim=1)
                    result_global.append(temp1)
                elif i > boundary_1:
                    temp = x[:, L - 1, :].unsqueeze(1).repeat(1, back_1 + i - L, 1)
                    temp1 = torch.cat((x[:, i - front_1:L, :], temp), dim=1)
                    temp1 = torch.cat((temp1[:, 0:front_1 - front, :], temp1[:, front_1 + back:front_1 + back_1]),
                                      dim=1)
                    result_global.append(temp1)
                else:
                    temp = torch.cat((x[:, i - front_1:i - front, :], x[:, i + back:i + back_1]), dim=1)
                    result_global.append(temp)
            base_global_windows = torch.cat(result_global, axis=0).reshape(L, B, global_size_val, M).permute(1, 0, 3, 2)
            # 为每个基础全局窗口生成振幅和相位特征（使用小波变换）
            enhanced_global_amplitude, enhanced_global_phase = self.generate_single_scale_wavelet_features(
                x, base_global_windows, global_size_val, L, front_1 - front, 'global')
            x_global_amplitude.append(enhanced_global_amplitude)
            x_global_phase.append(enhanced_global_phase)
        return x_local_amplitude, x_local_phase, x_global_amplitude, x_global_phase

    def generate_single_scale_wavelet_features(self, x, base_windows, window_size, seq_len, front_offset,
                                               window_type='local'):
        """为单个尺度的基础窗口生成小波振幅和相位特征"""
        B, L, M, win_size = base_windows.shape
        device = x.device
        if self.feature_mode == 'raw':
            original = base_windows.unsqueeze(-2)
            return original, original
        # 预计算所有基础窗口位置
        if window_type == 'local':
            base_indices = torch.arange(L, device=device).view(L, 1) - front_offset + \
                           torch.arange(window_size, device=device).view(1, window_size)
        else:
            base_indices = torch.arange(L, device=device).view(L, 1) - front_offset + \
                           torch.arange(window_size, device=device).view(1, window_size)
        # 边界处理
        base_indices = torch.clamp(base_indices, 0, seq_len - 1)
        # 预计算所有子窗口位置
        sub_indices = base_indices.unsqueeze(-1) - front_offset + \
                      torch.arange(window_size, device=device).view(1, 1, window_size)
        sub_indices = torch.clamp(sub_indices, 0, seq_len - 1)
        # 准备批量索引
        batch_idx = torch.arange(B, device=device).view(B, 1, 1, 1, 1)
        channel_idx = torch.arange(M, device=device).view(1, 1, M, 1, 1)
        # 扩展位置索引以匹配所有批次和通道
        pos_idx = sub_indices.view(1, L, 1, window_size, window_size).expand(B, L, M, window_size, window_size)
        # 一次性收集所有子窗口数据
        sub_windows = x[batch_idx, pos_idx, channel_idx]
        # 使用复小波变换提取振幅和相位
        amplitude, phase = complex_wavelet_transform(sub_windows, wavelet='cmor1.5-1.0')
        # 组合特征
        # base_windows: (B, L, M, window_size) -> (B, L, M, 1, window_size)
        base_windows_expanded = base_windows.unsqueeze(-2)
        # 振幅特征: (B, L, M, 1+num_scales, window_size)
        amplitude_feature = torch.cat([base_windows_expanded,
                                       amplitude.view(B, L, M, -1, window_size)], dim=-2)
        # 相位特征: (B, L, M, 1+num_scales, window_size)
        phase_feature = torch.cat([base_windows_expanded,
                                   phase.view(B, L, M, -1, window_size)], dim=-2)
        return amplitude_feature, phase_feature

    def extract_original_features(self, x_local_amplitude, x_local_phase, x_global_amplitude, x_global_phase):
        """从增强特征中提取原始时域数据"""
        x_local_original = []
        x_global_original = []
        # 从特征中提取原始时域数据（第一行是原始时域数据）
        for enhanced_local in x_local_amplitude:
            original_local = enhanced_local[:, :, :, 0, :] # 提取第一行（原始时域数据）
            x_local_original.append(original_local)
        for enhanced_global in x_global_amplitude:
            original_global = enhanced_global[:, :, :, 0, :] # 提取第一行（原始时域数据）
            x_global_original.append(original_global)
        return x_local_original, x_global_original
