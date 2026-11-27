import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np


def _flatten(items):
    for item in items:
        if isinstance(item, (list, tuple)):
            yield from _flatten(item)
        else:
            yield item


class WaveletInspiredConv2d(nn.Module):
    """基于Morlet小波启发的卷积核设计"""

    def __init__(self, in_channels, out_channels, kernel_size, padding=0, stride=1,
                 bias=True, device='cuda'):
        super(WaveletInspiredConv2d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.padding = padding
        self.stride = stride
        self.device = device

        # 创建坐标网格 [-3, 3] 范围，覆盖Morlet小波的有效区域
        kx, ky = self.kernel_size
        x = torch.linspace(-3.0, 3.0, kx).view(1, 1, kx, 1).to(device)
        y = torch.linspace(-3.0, 3.0, ky).view(1, 1, 1, ky).to(device)

        # 扩展为完整的2D网格
        # 独立存储，保证保存后的网格可以通过 load_state_dict 重载。
        self.register_buffer('grid_x', x.expand(1, 1, kx, ky).clone())
        self.register_buffer('grid_y', y.expand(1, 1, kx, ky).clone())

        # Morlet小波参数
        # 尺度参数 (scale) - 控制小波的伸缩，对应频率分辨率
        self.scale = nn.Parameter(torch.ones(out_channels, in_channels, 1, 1).to(device))

        # 频率参数 (frequency) - 控制振荡频率
        self.frequency = nn.Parameter(torch.randn(out_channels, in_channels, 1, 1).to(device))

        # 位置参数 (shift) - 控制小波中心位置
        self.shift_x = nn.Parameter(torch.zeros(out_channels, in_channels, 1, 1).to(device))
        self.shift_y = nn.Parameter(torch.zeros(out_channels, in_channels, 1, 1).to(device))

        # 振幅参数 (amplitude) - 控制小波振幅
        self.amplitude = nn.Parameter(torch.ones(out_channels, in_channels, 1, 1).to(device))

        # 方向参数 (orientation) - 控制小波方向
        self.orientation = nn.Parameter(torch.zeros(out_channels, in_channels, 1, 1).to(device))

        # 相位参数 (phase) - 控制小波相位
        self.phase = nn.Parameter(torch.zeros(out_channels, in_channels, 1, 1).to(device))

        # b_wai转换 - 保持原来的1x1卷积结构
        self.b_wai_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ELU(),
            nn.Dropout(0.1),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)
        ) if in_channels != out_channels else nn.Identity()

        # 偏置
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels).to(device))
        else:
            self.register_parameter('bias', None)

        # 初始化参数
        self.reset_parameters()

    def reset_parameters(self):
        """初始化参数"""
        # 初始化尺度参数 (1.0附近)
        nn.init.uniform_(self.scale, 0.8, 1.2)

        # 初始化频率参数 (2.0附近，适合Morlet小波)
        nn.init.uniform_(self.frequency, 1.5, 2.5)

        # 初始化位置参数为0
        nn.init.zeros_(self.shift_x)
        nn.init.zeros_(self.shift_y)

        # 初始化振幅参数
        nn.init.ones_(self.amplitude)

        # 初始化方向参数在[-π/4, π/4]范围内
        nn.init.uniform_(self.orientation, -math.pi / 4, math.pi / 4)

        # 初始化相位参数在[0, 2π]范围内
        nn.init.uniform_(self.phase, 0, 2 * math.pi)

        # 初始化b_wai_conv的参数
        if not isinstance(self.b_wai_conv, nn.Identity):
            for layer in self.b_wai_conv:
                if isinstance(layer, nn.Conv2d):
                    nn.init.xavier_uniform_(layer.weight)
                elif isinstance(layer, nn.BatchNorm2d):
                    nn.init.ones_(layer.weight)
                    nn.init.zeros_(layer.bias)

    def morlet_wavelet(self, x, y):
        """Morlet小波（复小波，实部）"""
        # 应用位置偏移
        x_shifted = x + self.shift_x
        y_shifted = y + self.shift_y

        # 旋转坐标（实现方向选择性）
        cos_theta = torch.cos(self.orientation)
        sin_theta = torch.sin(self.orientation)

        # 旋转后的坐标
        x_rot = x_shifted * cos_theta + y_shifted * sin_theta
        y_rot = -x_shifted * sin_theta + y_shifted * cos_theta

        # 归一化（应用尺度变换）
        scale = torch.abs(self.scale) + 0.1  # 防止除零
        x_norm = x_rot / scale
        y_norm = y_rot / scale

        # 高斯包络（二维高斯函数）
        # exp(-0.5*(x^2 + y^2))
        gaussian = torch.exp(-0.5 * (x_norm ** 2 + y_norm ** 2))

        # 振荡部分（余弦函数，考虑相位）
        # cos(frequency * x + phase)
        oscillation = torch.cos(self.frequency * x_norm + self.phase)

        # Morlet小波 = 高斯包络 × 振荡部分
        wavelet = gaussian * oscillation

        # 应用振幅缩放
        wavelet = wavelet * self.amplitude

        return wavelet

    def generate_kernel(self):
        """生成基于Morlet小波的卷积核"""
        # 扩展网格以匹配通道维度
        grid_x = self.grid_x.expand(self.out_channels, self.in_channels,
                                    self.kernel_size[0], self.kernel_size[1])
        grid_y = self.grid_y.expand(self.out_channels, self.in_channels,
                                    self.kernel_size[0], self.kernel_size[1])

        # 生成Morlet小波卷积核
        kernel = self.morlet_wavelet(grid_x, grid_y)

        return kernel

    def forward(self, x):
        # 生成卷积核
        weight = self.generate_kernel()

        # 执行卷积
        conv_result = F.conv2d(x, weight, None, stride=self.stride, padding=self.padding)

        # 应用b_wai转换
        b_wai_contribution = self.b_wai_conv(x)

        # 调整b_wai_contribution的尺寸以匹配卷积结果
        if b_wai_contribution.shape[2:] != conv_result.shape[2:]:
            b_wai_contribution = F.adaptive_avg_pool2d(b_wai_contribution, conv_result.shape[2:])

        # 合并: 卷积结果 + b_wai贡献
        output = conv_result + b_wai_contribution

        # 添加偏置
        if self.bias is not None:
            output = output + self.bias.view(1, -1, 1, 1)

        # 归一化
        output = F.normalize(output, dim=1)

        return output


class ConvFeatureExtractor(nn.Module):
    def __init__(self, input_height, input_width, output_size,
                 conv1_out_channels=8, conv2_out_channels=16,
                 kernel_size=3, padding=1, adaptive_pool_size=4,
                 conv_type='wavelet', device='cuda'):
        super(ConvFeatureExtractor, self).__init__()

        self.conv_type = conv_type
        self.device = device

        # 选择卷积层类型
        if conv_type == 'wavelet':
            # 使用Morlet小波启发的卷积
            self.conv1 = WaveletInspiredConv2d(
                1,  # 输入通道数
                conv1_out_channels,
                kernel_size=kernel_size,
                padding=padding,
                device=device
            )

            # 第二层卷积
            self.conv2 = WaveletInspiredConv2d(
                conv1_out_channels,
                conv2_out_channels,
                kernel_size=kernel_size,
                padding=padding,
                device=device
            )

        elif conv_type == 'regular':
            # 常规卷积
            self.conv1 = nn.Conv2d(1, conv1_out_channels, kernel_size=kernel_size, padding=padding)
            self.conv2 = nn.Conv2d(conv1_out_channels, conv2_out_channels, kernel_size=kernel_size, padding=padding)

        else:
            raise ValueError(f"不支持的conv_type: {conv_type}")

        # 批归一化层
        self.bn1 = nn.BatchNorm2d(conv1_out_channels)
        self.bn2 = nn.BatchNorm2d(conv2_out_channels)

        # 自适应池化层
        self.adaptive_pool = nn.AdaptiveAvgPool2d((adaptive_pool_size, adaptive_pool_size))

        # 计算全连接层输入大小
        self.fc_input_size = conv2_out_channels * adaptive_pool_size * adaptive_pool_size

        # 全连接层
        self.fc = nn.Linear(self.fc_input_size, output_size)
        self.dropout = nn.Dropout(0.05)

        # 打印配置信息
        print(f"ConvFeatureExtractor configuration:")
        print(f"  - Input dimensions: {input_height}x{input_width}")
        print(f"  - output_size: {output_size}")
        print(f"  - conv_type: {conv_type}")
        print(f"  - conv1_out_channels: {conv1_out_channels}")
        print(f"  - conv2_out_channels: {conv2_out_channels}")
        print(f"  - kernel_size: {kernel_size}")
        print(f"  - Pooling size: {adaptive_pool_size}x{adaptive_pool_size}")

    def forward(self, x):
        # x形状: (batch, height, width)
        # 添加通道维度: (batch, 1, height, width)
        x = x.unsqueeze(1)

        # 第一层卷积 + BN + ReLU
        x = F.relu(self.bn1(self.conv1(x)))

        # 第二层卷积 + BN + ReLU
        x = F.relu(self.bn2(self.conv2(x)))

        # 自适应池化
        x = self.adaptive_pool(x)

        # 展平
        x = x.reshape(x.size(0), -1)

        # 全连接层
        x = self.fc(self.dropout(x))

        return x


class ReconstructionMLP(nn.Module):
    """重构MLP，将卷积特征重构为窗口"""

    def __init__(self, input_size, hidden_size, output_size):
        super(ReconstructionMLP, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, output_size)
        )

    def forward(self, x):
        return self.network(x)


class EnhancedLTFAD(nn.Module):
    def __init__(self, win_size, d_model=128, local_size=[3], global_size=[4], channel=8, dropout=0.05,
                 output_attention=True, conv_type='wavelet', device='cuda', feature_mode='full'):
        super(EnhancedLTFAD, self).__init__()
        self.output_attention = output_attention
        self.local_size = local_size
        self.global_size = global_size
        self.channel = channel
        self.win_size = win_size
        self.conv_type = conv_type
        self.device = device

        def feature_height(width):
            scales = min(8, width // 2 + 1) - 1
            return 1 if feature_mode == 'raw' else 1 + scales * width

        # 验证local_size和global_size长度匹配
        if len(local_size) != len(global_size):
            raise ValueError(f"local_size和global_size长度不匹配: {len(local_size)} != {len(global_size)}")

        print(f"EnhancedLTFAD configuration:")
        print(f"  - win_size: {win_size}")
        print(f"  - d_model: {d_model}")
        print(f"  - local_size: {local_size}")
        print(f"  - global_size: {global_size}")
        print(f"  - conv_type: {conv_type}")
        print(f"  - device: {device}")

        # 使用小波卷积或普通CNN的网络处理四个增强特征
        # 局部振幅特征卷积网络
        self.conv_local_amplitude = nn.ModuleList([
            ConvFeatureExtractor(
                input_height=feature_height(local_size),
                input_width=local_size,
                output_size=d_model,
                conv1_out_channels=8,
                conv2_out_channels=16,
                kernel_size=3,
                padding=1,
                adaptive_pool_size=4,
                conv_type=conv_type,
                device=device
            )
            for index, local_size in enumerate(self.local_size)
        ])

        # 局部相位特征卷积网络
        self.conv_local_phase = nn.ModuleList([
            ConvFeatureExtractor(
                input_height=feature_height(local_size),
                input_width=local_size,
                output_size=d_model,
                conv1_out_channels=8,
                conv2_out_channels=16,
                kernel_size=3,
                padding=1,
                adaptive_pool_size=4,
                conv_type=conv_type,
                device=device
            )
            for index, local_size in enumerate(self.local_size)
        ])

        # 全局振幅特征卷积网络
        self.conv_global_amplitude = nn.ModuleList([
            ConvFeatureExtractor(
                input_height=feature_height(global_size[index]),
                input_width=global_size[index],
                output_size=d_model,
                conv1_out_channels=8,
                conv2_out_channels=16,
                kernel_size=3,
                padding=1,
                adaptive_pool_size=4,
                conv_type=conv_type,
                device=device
            )
            for index, local_size in enumerate(self.local_size)
        ])

        # 全局相位特征卷积网络
        self.conv_global_phase = nn.ModuleList([
            ConvFeatureExtractor(
                input_height=feature_height(global_size[index]),
                input_width=global_size[index],
                output_size=d_model,
                conv1_out_channels=8,
                conv2_out_channels=16,
                kernel_size=3,
                padding=1,
                adaptive_pool_size=4,
                conv_type=conv_type,
                device=device
            )
            for index, local_size in enumerate(self.local_size)
        ])

        # 重构MLP - 局部重构全局，全局重构局部
        # 局部振幅重构全局窗口
        self.recon_local_amplitude_to_global = nn.ModuleList([
            ReconstructionMLP(d_model, d_model, global_size[index])
            for index, local_size in enumerate(self.local_size)
        ])

        # 局部相位重构全局窗口
        self.recon_local_phase_to_global = nn.ModuleList([
            ReconstructionMLP(d_model, d_model, global_size[index])
            for index, local_size in enumerate(self.local_size)
        ])

        # 全局振幅重构局部窗口
        self.recon_global_amplitude_to_local = nn.ModuleList([
            ReconstructionMLP(d_model, d_model, local_size)
            for index, local_size in enumerate(self.local_size)
        ])

        # 全局相位重构局部窗口
        self.recon_global_phase_to_local = nn.ModuleList([
            ReconstructionMLP(d_model, d_model, local_size)
            for index, local_size in enumerate(self.local_size)
        ])

        self.d_model = d_model
        self.dropout = nn.Dropout(dropout)

        # 计算总参数数量
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"Model parameter statistics:")
        print(f"  - total_params: {total_params:,}")
        print(f"  - trainable_params: {trainable_params:,}")

    def forward(self, x_local_amplitude, x_local_phase, x_global_amplitude, x_global_phase):
        # 四个独立的重构结果
        local_amplitude_to_global_reconstructions = []
        local_phase_to_global_reconstructions = []
        global_amplitude_to_local_reconstructions = []
        global_phase_to_local_reconstructions = []

        # 卷积网络之后、MLP重构之前的数据
        local_amplitude_features = []
        local_phase_features = []
        global_amplitude_features = []
        global_phase_features = []

        # 处理四个增强特征
        for index, localsize in enumerate(self.local_size):
            # 处理局部振幅特征 - 重构为全局窗口
            B, L, M, H_local, W_local = x_local_amplitude[index].shape
            x_local_amplitude_reshaped = x_local_amplitude[index].reshape(B * L * M, H_local, W_local)
            x_local_amplitude_feat = self.conv_local_amplitude[index](x_local_amplitude_reshaped)
            x_local_amplitude_feat = x_local_amplitude_feat.reshape(B, L, M, -1)

            # 保存卷积特征
            local_amplitude_features.append(x_local_amplitude_feat)

            # 重构局部振幅特征为全局窗口
            x_local_amplitude_to_global_recon = self.recon_local_amplitude_to_global[index](x_local_amplitude_feat)
            local_amplitude_to_global_reconstructions.append(x_local_amplitude_to_global_recon)

            # 处理局部相位特征 - 重构为全局窗口
            x_local_phase_reshaped = x_local_phase[index].reshape(B * L * M, H_local, W_local)
            x_local_phase_feat = self.conv_local_phase[index](x_local_phase_reshaped)
            x_local_phase_feat = x_local_phase_feat.reshape(B, L, M, -1)

            # 保存卷积特征
            local_phase_features.append(x_local_phase_feat)

            # 重构局部相位特征为全局窗口
            x_local_phase_to_global_recon = self.recon_local_phase_to_global[index](x_local_phase_feat)
            local_phase_to_global_reconstructions.append(x_local_phase_to_global_recon)

            # 处理全局振幅特征 - 重构为局部窗口
            B, L, M, H_global, W_global = x_global_amplitude[index].shape
            x_global_amplitude_reshaped = x_global_amplitude[index].reshape(B * L * M, H_global, W_global)
            x_global_amplitude_feat = self.conv_global_amplitude[index](x_global_amplitude_reshaped)
            x_global_amplitude_feat = x_global_amplitude_feat.reshape(B, L, M, -1)

            # 保存卷积特征
            global_amplitude_features.append(x_global_amplitude_feat)

            # 重构全局振幅特征为局部窗口
            x_global_amplitude_to_local_recon = self.recon_global_amplitude_to_local[index](x_global_amplitude_feat)
            global_amplitude_to_local_reconstructions.append(x_global_amplitude_to_local_recon)

            # 处理全局相位特征 - 重构为局部窗口
            x_global_phase_reshaped = x_global_phase[index].reshape(B * L * M, H_global, W_global)
            x_global_phase_feat = self.conv_global_phase[index](x_global_phase_reshaped)
            x_global_phase_feat = x_global_phase_feat.reshape(B, L, M, -1)

            # 保存卷积特征
            global_phase_features.append(x_global_phase_feat)

            # 重构全局相位特征为局部窗口
            x_global_phase_to_local_recon = self.recon_global_phase_to_local[index](x_global_phase_feat)
            global_phase_to_local_reconstructions.append(x_global_phase_to_local_recon)

        # 展平所有列表
        local_amplitude_to_global_reconstructions = list(_flatten(local_amplitude_to_global_reconstructions))
        local_phase_to_global_reconstructions = list(_flatten(local_phase_to_global_reconstructions))
        global_amplitude_to_local_reconstructions = list(_flatten(global_amplitude_to_local_reconstructions))
        global_phase_to_local_reconstructions = list(_flatten(global_phase_to_local_reconstructions))

        local_amplitude_features = list(_flatten(local_amplitude_features))
        local_phase_features = list(_flatten(local_phase_features))
        global_amplitude_features = list(_flatten(global_amplitude_features))
        global_phase_features = list(_flatten(global_phase_features))

        if self.output_attention:
            return (local_amplitude_to_global_reconstructions, local_phase_to_global_reconstructions,
                    global_amplitude_to_local_reconstructions, global_phase_to_local_reconstructions,
                    local_amplitude_features, local_phase_features,
                    global_amplitude_features, global_phase_features)
        else:
            return None


# 辅助函数（保留以兼容性）
def complex_relu(input):
    return F.relu(input.real).type(torch.complex64) + 1j * F.relu(input.imag).type(torch.complex64)


def complex_dropout(input, p=0.05, training=True):
    mask = torch.ones(*input.shape, dtype=torch.float32).to(input.device)
    mask = F.dropout(mask, p, training) * 1 / (1 - p)
    mask.type(input.dtype)
    return mask * input
