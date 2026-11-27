import argparse
import math
import os
import sys
import time
import warnings

import numpy as np
import torch
from torch.backends import cudnn

from utils.utils import *
from utils.evaluation_protocol import EVALUATION_PROTOCOL, verify_metric_contract
from datetime import datetime
from pathlib import Path
import json
import uuid


warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent


def under_root(value):
    """相对路径一律解析到项目根，换机器/换工作目录都能跑。"""
    path = Path(value)
    return path if path.is_absolute() else (ROOT / path)


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    import random
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class Logger(object):
    def __init__(self, filename='default.log', add_flag=True, stream=sys.stdout):
        self.terminal = stream
        self.filename = filename
        self.add_flag = add_flag

        log_dir = os.path.dirname(os.path.abspath(self.filename))
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

    def write(self, message):
        mode = 'a+' if self.add_flag else 'w'
        with open(self.filename, mode, encoding='utf-8') as log:
            self.terminal.write(message)
            log.write(message)

    def flush(self):
        if hasattr(self.terminal, "flush"):
            self.terminal.flush()


def find_nearest(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return int(array[idx - 1])


def main(config):
    verify_metric_contract()
    cudnn.benchmark = False

    if not os.path.exists(config.model_save_path):
        mkdir(config.model_save_path)

    from solver import Solver
    solver = Solver(vars(config))

    if config.mode == 'train':
        solver.run()
        torch.save(solver.model.state_dict(), config.checkpoint)
        print(f"checkpoint: {config.checkpoint}")
        print(f"Using EnhancedLTFAD model with local_size={config.local_size}, global_size={config.global_size}")
        print(f"Batch size: {config.batch_size}")
    elif config.mode == 'test':
        state = torch.load(config.checkpoint, map_location=solver.device, weights_only=True)
        solver.model.load_state_dict(state)
        solver.test()

    return solver


if __name__ == '__main__':

    def list_type(arg):
        return [int(item) for item in arg.split(',')]

    parser = argparse.ArgumentParser(description='Train and evaluate FS2D-AD.')
    parser.add_argument('--config', type=Path, help='JSON file containing experiment parameters')

    # Set experiment parameters explicitly in the JSON file or on the command line.
    parser.add_argument('--win_size', type=int)
    parser.add_argument('--local_size', type=list_type)
    parser.add_argument('--global_size', type=list_type)
    parser.add_argument('--anormly_ratio', type=float)
    parser.add_argument('--batch_size', type=int)
    parser.add_argument('--num_epochs', type=int)
    parser.add_argument('--r', type=float)
    parser.add_argument('--topk_k', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--d_model', type=int)
    parser.add_argument('--step', type=int)

    parser.add_argument('--lr', type=float)
    parser.add_argument('--use_gpu', type=lambda value: str(value).lower() in ('true', '1'), choices=[True, False], default=True, help='true/false')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--use_multi_gpu', action='store_true', default=False, help='Reserved; current model uses one GPU')
    parser.add_argument('--devices', type=str, default='0', help='device ids of multile gpus')
    parser.add_argument('--loss_fuc', choices=['MSE', 'MAE'], default='MSE')
    parser.add_argument('--index', type=int)
    parser.add_argument('--input_c', type=int)
    parser.add_argument('--output_c', type=int)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'test'])
    parser.add_argument('--data_path', help='Dataset directory. Defaults to dataset/<dataset>.')
    parser.add_argument('--model_save_path', type=str, default='checkpoints')

    # 本轮实验日志保存目录
    parser.add_argument('--result_dir', type=str, default='result')
    parser.add_argument('--feature_mode', choices=['full', 'raw'], default='full')
    parser.add_argument('--conv_type', choices=['wavelet', 'regular'], default='wavelet')
    parser.add_argument('--reconstruction_mode', choices=['bidirectional', 'short_to_long', 'long_to_short'], default='bidirectional')
    parser.add_argument('--evidence_mode', choices=['both', 'kl_only', 'reconstruction_only'], default='both')
    parser.add_argument('--aggregation_mode', choices=['topk', 'mean'], default='topk')
    parser.add_argument('--profile_steps', type=int, default=0)
    parser.add_argument('--export_case', action='store_true')
    parser.add_argument('--case_start', type=int, default=0)
    parser.add_argument('--export_score_cache', action='store_true', help='Cache fixed scores for threshold-only replay')

    config = parser.parse_args()
    experiment_types = {
        'win_size': int,
        'local_size': list,
        'global_size': list,
        'anormly_ratio': float,
        'batch_size': int,
        'num_epochs': int,
        'r': float,
        'topk_k': int,
        'seed': int,
        'd_model': int,
        'step': int,
        'lr': float,
        'input_c': int,
        'output_c': int,
    }
    file_values = {}
    if config.config is not None:
        config_path = under_root(config.config)
        try:
            file_values = json.loads(config_path.read_text(encoding='utf-8-sig'))
        except (OSError, ValueError) as exc:
            parser.error(f'Cannot read configuration {config_path}: {exc}')
        if not isinstance(file_values, dict):
            parser.error('The configuration must be a JSON object.')
        unknown = sorted(file_values.keys() - experiment_types.keys())
        if unknown:
            parser.error('Unknown configuration fields: ' + ', '.join(unknown))
        config.config = str(config_path)

    missing = []
    for name, value_type in experiment_types.items():
        value = getattr(config, name)
        if value is None:
            value = file_values.get(name)
        if value is None:
            missing.append(name)
            continue
        if value_type is list:
            valid = isinstance(value, list) and bool(value) and all(type(item) is int for item in value)
        elif value_type is float:
            valid = type(value) in (int, float) and math.isfinite(value)
        else:
            valid = type(value) is value_type
        if not valid:
            parser.error(f'Invalid value for {name}. See the configuration table in README.md.')
        setattr(config, name, value)
    if missing:
        parser.error('Set these experiment parameters in --config or on the command line: '
                     + ', '.join(missing))

    if config.input_c < 1 or config.input_c != config.output_c or config.d_model < 1:
        parser.error('Require input_c = output_c >= 1 and d_model >= 1')
    if not 0 <= config.seed < 2**32:
        parser.error('seed must be between 0 and 2**32 - 1')
    config.data_path = str(under_root(config.data_path)) if config.data_path else config.dataset
    if config.checkpoint:
        config.checkpoint = str(under_root(config.checkpoint))
    if config.profile_steps < 0 or config.case_start < 0:
        parser.error('profile_steps and case_start must be nonnegative')
    if config.use_multi_gpu or ',' in config.devices:
        parser.error('This model supports one GPU per run; use --devices 0 or another single ID')
    config.gpu = int(config.devices)
    config.evaluation_protocol = EVALUATION_PROTOCOL
    if not 0 <= config.r <= 1 or not 1 <= config.topk_k <= config.input_c:
        parser.error('r must be within [0,1]; topk_k must be within [1,input_c]')
    if not 0 < config.anormly_ratio < 100 or config.lr <= 0 or config.num_epochs < 1:
        parser.error('Require 0 < anormly_ratio < 100, lr > 0 and num_epochs >= 1')
    if config.win_size < 1 or not 1 <= config.step <= config.win_size or config.batch_size < 1:
        parser.error('Require positive window/batch sizes and 1 <= step <= win_size')
    if not config.local_size or any(not 1 < local < global_ < config.win_size
                                  or local + global_ > config.win_size
                                  for local, global_ in zip(config.local_size, config.global_size)):
        parser.error('Require 1 < local < global < win_size and local + global <= win_size')
    if config.mode == 'test' and (not config.checkpoint or not Path(config.checkpoint).is_file()):
        parser.error('--mode test requires an existing trained --checkpoint')

    if len(config.local_size) != len(config.global_size):
        parser.error('local_size and global_size must have the same length')

    set_seed(config.seed)

    config.use_gpu = True if torch.cuda.is_available() and config.use_gpu else False

    if config.use_gpu and config.use_multi_gpu:
        config.devices = config.devices.replace(' ', '')
        device_ids = config.devices.split(',')
        config.device_ids = [int(id_) for id_ in device_ids]
        config.gpu = config.device_ids[0]

    config.model_save_path = str(under_root(config.model_save_path))
    config.result_dir = str(under_root(config.result_dir))

    if not os.path.exists(config.model_save_path):
        mkdir(config.model_save_path)

    result_dir = Path(config.result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    log_name = config.dataset
    config.run_id = log_name + '_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8]
    run_dir = result_dir / 'runs' / config.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    config.log_path = str(run_dir / (log_name + '.log'))
    if config.mode == 'train':
        config.checkpoint = str(Path(config.model_save_path) / (config.run_id + '.pt'))
    args = vars(config)
    (run_dir / 'parameters.json').write_text(json.dumps(args, ensure_ascii=False, indent=2), encoding='utf-8')

    class RunLogger(Logger):
        def __init__(self, stream):
            super().__init__(config.log_path, add_flag=True, stream=stream)

        def write(self, message):
            super().write(message)
            with (result_dir / (log_name + '.log')).open('a', encoding='utf-8') as f:
                f.write(message)
            return len(message)

    original_stdout, original_stderr = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = RunLogger(original_stdout), RunLogger(original_stderr)
    started = time.time()
    try:
        print('\n' + '#' * 33 + config.dataset + '#' * 33)
        print(datetime.now().isoformat(timespec='seconds'))
        print('================ Hyperparameters ===============')
        for k, v in sorted(args.items()):
            print('%s: %s' % (str(k), str(v)))
        print('====================  Train  ===================' if config.mode == 'train'
              else '====================  Test  ====================')
        solver = main(config)
        if hasattr(solver, 'last_evaluation'):
            import csv
            row = dict(solver.last_evaluation, status='success', duration=time.time() - started)
            (run_dir / 'result.json').write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding='utf-8')
            csv_path = result_dir / (log_name + '.csv')
            with csv_path.open(newline='', encoding='utf-8-sig') as f:
                reader = csv.DictReader(f)
                fields, rows = list(reader.fieldnames or []), list(reader)
            fields += [name for name in row if name not in fields]
            for item in rows:
                if item.get('run_id') == config.run_id:
                    item.update(row)
            with csv_path.open('w', newline='', encoding='utf-8-sig') as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader(); writer.writerows(rows)
        print('status: success')
    except BaseException:
        import traceback
        print('status: failed')
        traceback.print_exc()
        raise
    finally:
        print(f'duration: {time.time() - started:.2f}s')
        sys.stdout.flush(); sys.stderr.flush()
        sys.stdout, sys.stderr = original_stdout, original_stderr
