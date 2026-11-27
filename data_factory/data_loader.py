import torch
import os
import random
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from PIL import Image
import numpy as np
import collections
import numbers
import math
import pandas as pd
from sklearn.preprocessing import StandardScaler
import pickle
from pathlib import Path


class DodgersSegLoader(object):
    def __init__(self, data_path, win_size, step, mode="train"):
        self.mode = mode
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()
        data = np.load(data_path + "/Dodgers_train.npy")
        data = np.nan_to_num(data)
        self.scaler.fit(data)
        data = self.scaler.transform(data)
        test_data = np.load(data_path + "/Dodgers_test.npy")
        test_data = np.nan_to_num(test_data)
        self.test = self.scaler.transform(test_data)
        self.train = data
        self.val = self.test
        self.test_labels = np.load(data_path + "/Dodgers_test_label.npy")

    def __len__(self):
        if self.mode == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.mode == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.mode == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.mode == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.mode == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.mode == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])


class ECGSegLoader(object):
    def __init__(self, data_path, win_size, step, mode="train"):
        self.mode = mode
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()
        data = np.load(data_path + "/ECG_train.npy")
        data = np.nan_to_num(data)
        self.scaler.fit(data)
        data = self.scaler.transform(data)
        test_data = np.load(data_path + "/ECG_test.npy")
        test_data = np.nan_to_num(test_data)
        self.test = self.scaler.transform(test_data)
        self.train = data
        self.val = self.test
        self.test_labels = np.load(data_path + "/ECG_test_label.npy")

    def __len__(self):
        if self.mode == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.mode == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.mode == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.mode == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.mode == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.mode == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])


class GECCOSegLoader(object):
    def __init__(self, data_path, win_size, step, mode="train"):
        self.mode = mode
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()
        data = np.load(data_path + "/GECCO_train.npy")
        data = np.nan_to_num(data)
        self.scaler.fit(data)
        data = self.scaler.transform(data)
        test_data = np.load(data_path + "/GECCO_test.npy")
        test_data = np.nan_to_num(test_data)
        self.test = self.scaler.transform(test_data)
        self.train = data
        self.val = self.test
        self.test_labels = np.load(data_path + "/GECCO_test_label.npy")

    def __len__(self):
        if self.mode == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.mode == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.mode == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.mode == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.mode == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.mode == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])
class BearingSegLoader(object):
    def __init__(self, data_path, win_size, step, mode="train"):
        self.mode = mode
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()
        data = np.load(data_path + "/Bearing_train.npy")
        data = np.nan_to_num(data)
        self.scaler.fit(data)
        data = self.scaler.transform(data)
        test_data = np.load(data_path + "/Bearing_test.npy")
        test_data = np.nan_to_num(test_data)
        self.test = self.scaler.transform(test_data)
        self.train = data
        self.val = self.test
        self.test_labels = np.load(data_path + "/Bearing_test_label.npy")

    def __len__(self):
        if self.mode == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.mode == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.mode == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.mode == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.mode == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.mode == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])


class PSMSegLoader(object):
    def __init__(self, data_path, win_size, step, mode="train"):
        self.mode = mode
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()
        data = np.load(data_path + "/PSM_train.npy")
        data = np.nan_to_num(data)
        self.scaler.fit(data)
        data = self.scaler.transform(data)
        test_data = np.load(data_path + "/PSM_test.npy")
        test_data = np.nan_to_num(test_data)
        self.test = self.scaler.transform(test_data)
        self.train = data
        self.val = self.test
        self.test_labels = np.load(data_path + "/PSM_test_label.npy")

    def __len__(self):
        if self.mode == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.mode == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.mode == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.mode == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.mode == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.mode == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])


class GenesisSegLoader(object):
    def __init__(self, data_path, win_size, step, mode="train"):
        self.mode = mode
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()
        data = np.load(data_path + "/Genesis_train.npy")
        data = np.nan_to_num(data)
        self.scaler.fit(data)
        data = self.scaler.transform(data)
        test_data = np.load(data_path + "/Genesis_test.npy")
        test_data = np.nan_to_num(test_data)
        self.test = self.scaler.transform(test_data)
        self.train = data
        self.val = self.test
        self.test_labels = np.load(data_path + "/Genesis_test_label.npy")

    def __len__(self):
        if self.mode == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.mode == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.mode == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.mode == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.mode == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.mode == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])


class MSLSegLoader(object):
    def __init__(self, data_path, win_size, step, mode="train"):
        self.mode = mode
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()
        data = np.load(data_path + "/MSL_train.npy")
        data = np.nan_to_num(data)
        self.scaler.fit(data)
        data = self.scaler.transform(data)
        test_data = np.load(data_path + "/MSL_test.npy")
        test_data = np.nan_to_num(test_data)
        self.test = self.scaler.transform(test_data)
        self.train = data
        self.val = self.test
        self.test_labels = np.load(data_path + "/MSL_test_label.npy")

    def __len__(self):
        if self.mode == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.mode == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.mode == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.mode == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.mode == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.mode == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])


class NABSegLoader(object):
    def __init__(self, data_path, win_size, step, mode="train"):
        self.mode = mode
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()
        data = np.load(data_path + "/NAB_train.npy")
        data = np.nan_to_num(data)
        self.scaler.fit(data)
        data = self.scaler.transform(data)
        test_data = np.load(data_path + "/NAB_test.npy")
        test_data = np.nan_to_num(test_data)
        self.test = self.scaler.transform(test_data)
        self.train = data
        self.val = self.test
        self.test_labels = np.load(data_path + "/NAB_test_label.npy")

    def __len__(self):
        if self.mode == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.mode == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.mode == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.mode == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.mode == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.mode == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])


class PUMPSegLoader(object):
    def __init__(self, data_path, win_size, step, mode="train"):
        self.mode = mode
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()
        data = np.load(data_path + "/PUMP_train.npy")
        data = np.nan_to_num(data)
        self.scaler.fit(data)
        data = self.scaler.transform(data)
        test_data = np.load(data_path + "/PUMP_test.npy")
        test_data = np.nan_to_num(test_data)
        self.test = self.scaler.transform(test_data)
        self.train = data
        self.val = self.test
        self.test_labels = np.load(data_path + "/PUMP_test_label.npy")

    def __len__(self):
        if self.mode == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.mode == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.mode == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.mode == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.mode == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.mode == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])


class SensorScopeSegLoader(object):
    def __init__(self, data_path, win_size, step, mode="train"):
        self.mode = mode
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()
        data = np.load(data_path + "/SensorScope_train.npy")
        data = np.nan_to_num(data)
        self.scaler.fit(data)
        data = self.scaler.transform(data)
        test_data = np.load(data_path + "/SensorScope_test.npy")
        test_data = np.nan_to_num(test_data)
        self.test = self.scaler.transform(test_data)
        self.train = data
        self.val = self.test
        self.test_labels = np.load(data_path + "/SensorScope_test_label.npy")

    def __len__(self):
        if self.mode == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.mode == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.mode == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.mode == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.mode == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.mode == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])


class SWaTSegLoader(Dataset):
    def __init__(self, data_path, win_size, step, mode="train"):
        self.mode = mode
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()
        train_path = os.path.join(data_path, "SWAT_train.npy")
        test_path = os.path.join(data_path, "SWAT_test.npy")
        label_path = os.path.join(data_path, "SWAT_test_label.npy")
        if not os.path.exists(train_path):
            train_path = os.path.join(data_path, "SWaT_train.npy")
        if not os.path.exists(test_path):
            test_path = os.path.join(data_path, "SWaT_test.npy")
        if not os.path.exists(label_path):
            label_path = os.path.join(data_path, "SWaT_test_label.npy")

        data = np.load(train_path)
        data = np.nan_to_num(data)
        self.scaler.fit(data)
        data = self.scaler.transform(data)
        test_data = np.load(test_path)
        test_data = np.nan_to_num(test_data)
        self.test = self.scaler.transform(test_data)
        self.train = data
        self.val = self.test
        self.test_labels = np.load(label_path)

    def __len__(self):
        if self.mode == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.mode == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.mode == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.mode == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.mode == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.mode == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])


class WaDiSegLoader(Dataset):
    def __init__(self, data_path, win_size, step, mode="train"):
        self.mode = mode
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()
        data = np.load(data_path + "/WaDi_train.npy")
        data = np.nan_to_num(data)
        self.scaler.fit(data)
        data = self.scaler.transform(data)
        test_data = np.load(data_path + "/WaDi_test.npy")
        test_data = np.nan_to_num(test_data)
        self.test = self.scaler.transform(test_data)
        self.train = data
        self.val = self.test
        self.test_labels = np.load(data_path + "/WaDi_test_label.npy")

    def __len__(self):
        if self.mode == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.mode == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.mode == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.mode == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.mode == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.mode == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])




class HAISegLoader(Dataset):
    """
    HAI 数据集加载器。

    默认按以下文件名读取：
        HAI_train.npy
        HAI_test.npy
        HAI_test_label.npy

    同时兼容少数常见命名：train.npy、test.npy、test_label.npy 等。
    这样做的目的：如果文件名不一致，会直接抛出清楚的 FileNotFoundError，
    不会再把字符串 HAI 误当成 Dataset 传给 DataLoader。
    """

    def __init__(self, data_path, win_size, step, mode="train"):
        self.mode = mode
        self.step = int(step)
        self.win_size = int(win_size)
        self.scaler = StandardScaler()
        self.root = Path(data_path)

        train_path = self._find_file([
            "HAI_train.npy", "train.npy", "train_data.npy", "x_train.npy", "X_train.npy"
        ])
        test_path = self._find_file([
            "HAI_test.npy", "test.npy", "test_data.npy", "x_test.npy", "X_test.npy"
        ])
        label_path = self._find_file([
            "HAI_test_label.npy", "test_label.npy", "test_labels.npy",
            "label.npy", "labels.npy", "y_test.npy", "Y_test.npy"
        ])

        print(f"HAI loader root: {self.root}")
        print(f"HAI train file: {train_path.name}")
        print(f"HAI test file: {test_path.name}")
        print(f"HAI label file: {label_path.name}")

        train_data = np.load(train_path, allow_pickle=False)
        test_data = np.load(test_path, allow_pickle=False)
        test_label = np.load(label_path, allow_pickle=False)

        train_data = self._fix_data_array(train_data, "train")
        test_data = self._fix_data_array(test_data, "test")
        test_label = self._fix_label_array(test_label, len(test_data))

        train_data = np.nan_to_num(train_data)
        test_data = np.nan_to_num(test_data)

        self.scaler.fit(train_data)
        self.train = self.scaler.transform(train_data)
        self.test = self.scaler.transform(test_data)
        self.val = self.test
        self.test_labels = test_label

    def _find_file(self, candidates):
        for name in candidates:
            path = self.root / name
            if path.exists():
                return path
        raise FileNotFoundError(
            f"在 {self.root} 下找不到 HAI 数据文件。候选文件名: {candidates}"
        )

    @staticmethod
    def _fix_data_array(arr, name):
        arr = np.asarray(arr)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        elif arr.ndim > 2:
            arr = arr.reshape(arr.shape[0], -1)
        arr = arr.astype(np.float32)
        if arr.shape[0] <= 1:
            raise ValueError(f"HAI {name} 数据长度异常: shape={arr.shape}")
        return arr

    @staticmethod
    def _fix_label_array(label, test_len):
        label = np.asarray(label)
        label = np.squeeze(label)

        if label.ndim == 0:
            raise ValueError(f"HAI label 维度异常: shape={label.shape}")

        # 如果是多列标签，按任一列为异常合并为单个时间点标签。
        if label.ndim > 1:
            label = (label.reshape(label.shape[0], -1).max(axis=1) > 0).astype(np.float32)
        else:
            label = (label > 0).astype(np.float32)

        # 标签长度和测试序列长度不完全一致时，做安全截断/补零。
        if len(label) > test_len:
            label = label[:test_len]
        elif len(label) < test_len:
            pad = np.zeros(test_len - len(label), dtype=np.float32)
            label = np.concatenate([label, pad], axis=0)

        return label.astype(np.float32)

    def __len__(self):
        if self.mode == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif self.mode == "val":
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif self.mode in ["test", "thre"]:
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            raise ValueError(f"Unsupported HAI mode: {self.mode}")

    def __getitem__(self, index):
        index = int(index) * self.step
        if self.mode == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(np.zeros(self.win_size))
        elif self.mode == "val":
            return np.float32(self.val[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size]
            )
        elif self.mode in ["test", "thre"]:
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size]
            )
        else:
            raise ValueError(f"Unsupported HAI mode: {self.mode}")

class SVDBSegLoader(Dataset):
    def __init__(self, data_path, win_size, step, mode="train"):
        self.mode = mode
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()
        data = np.load(data_path + "/SVDB_train.npy")
        data = np.nan_to_num(data)
        self.scaler.fit(data)
        data = self.scaler.transform(data)
        test_data = np.load(data_path + "/SVDB_test.npy")
        test_data = np.nan_to_num(test_data)
        self.test = self.scaler.transform(test_data)
        self.train = data
        self.val = self.test
        self.test_labels = np.load(data_path + "/SVDB_test_label.npy")

    def __len__(self):
        if self.mode == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.mode == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.mode == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.mode == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.mode == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.mode == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])

class SKABSegLoader(Dataset):
    def __init__(self, data_path, win_size, step, mode="train"):
        self.mode = mode
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()
        data = np.load(data_path + "/SKAB_train.npy")
        data = np.nan_to_num(data)
        self.scaler.fit(data)
        data = self.scaler.transform(data)
        test_data = np.load(data_path + "/SKAB_test.npy")
        test_data = np.nan_to_num(test_data)
        self.test = self.scaler.transform(test_data)
        self.train = data
        self.val = self.test
        self.test_labels = np.load(data_path + "/SKAB_test_label.npy")

    def __len__(self):
        if self.mode == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.mode == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.mode == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.mode == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.mode == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.mode == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])


class _CompoundSMAPSegLoader(Dataset):
    dataset_name = None
    train_filename = None
    test_filename = None
    label_filename = None

    def __init__(self, data_path, win_size, step, mode="train"):
        self.mode = mode
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()

        root_path = Path(data_path)
        train_data = self._reshape_features(
            np.load(root_path / self.train_filename)
        )
        test_data = self._reshape_features(
            np.load(root_path / self.test_filename)
        )

        train_data = np.nan_to_num(train_data)
        test_data = np.nan_to_num(test_data)
        self.scaler.fit(train_data)
        self.train = self.scaler.transform(train_data)
        self.test = self.scaler.transform(test_data)
        self.val = self.test

        test_labels = np.load(root_path / self.label_filename)
        self.test_labels = self._align_labels(test_labels, self.test.shape[0])

    @staticmethod
    def _reshape_features(data):
        data = np.asarray(data)
        if data.ndim == 1:
            return data.reshape(-1, 1)
        if data.ndim > 2:
            return data.reshape(data.shape[0], -1)
        return data

    @staticmethod
    def _align_labels(labels, test_length):
        labels = np.asarray(labels)
        if labels.ndim == 0:
            labels = labels.reshape(1)
        elif labels.ndim > 1:
            labels = labels.reshape(labels.shape[0], -1)
            if labels.shape[1] == 1:
                labels = labels[:, 0]
            else:
                labels = np.max(labels, axis=1)

        labels = labels.reshape(-1)
        if labels.shape[0] > test_length:
            labels = labels[:test_length]
        elif labels.shape[0] < test_length:
            labels = np.pad(labels, (0, test_length - labels.shape[0]), mode="constant")
        return labels.astype(np.float32)

    def __len__(self):
        if self.mode == "train":
            data = self.train
        elif self.mode == "val":
            data = self.val
        elif self.mode in ("test", "thre"):
            data = self.test
        else:
            raise ValueError(f"Unsupported {self.dataset_name} mode: {self.mode}")
        return (data.shape[0] - self.win_size) // self.step + 1

    def __getitem__(self, index):
        index = int(index) * self.step
        if self.mode == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(
                np.zeros(self.win_size)
            )
        if self.mode == "val":
            return np.float32(self.val[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size]
            )
        if self.mode in ("test", "thre"):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size]
            )
        raise ValueError(f"Unsupported {self.dataset_name} mode: {self.mode}")


class CompoundSegLoader(_CompoundSMAPSegLoader):
    dataset_name = "Compound"
    train_filename = "Compound_train.npy"
    test_filename = "Compound_test.npy"
    label_filename = "Compound_test_label.npy"


class SMAPSegLoader(_CompoundSMAPSegLoader):
    dataset_name = "SMAP"
    train_filename = "SMAP_train.npy"
    test_filename = "SMAP_test.npy"
    label_filename = "SMAP_test_label.npy"


# ===================== SMD npy loader patch BEGIN =====================
# Auto-added by patch_smd_loader.py
from pathlib import Path as _Path_smd_patch
import numpy as _np_smd_patch
import torch as _torch_smd_patch
from torch.utils.data import Dataset as _Dataset_smd_patch


class _SMDNPYSegmentDataset(_Dataset_smd_patch):
    def __init__(self, root_path, win_size, step=1, mode="train"):
        self.root_path = _Path_smd_patch(root_path)
        self.win_size = int(win_size)
        self.step = int(step)
        self.mode = str(mode)

        train_path = self.root_path / "SMD_train.npy"
        test_path = self.root_path / "SMD_test.npy"
        label_path = self.root_path / "SMD_test_label.npy"

        if not train_path.exists():
            raise FileNotFoundError(f"找不到 SMD_train.npy: {train_path}")
        if not test_path.exists():
            raise FileNotFoundError(f"找不到 SMD_test.npy: {test_path}")
        if not label_path.exists():
            raise FileNotFoundError(f"找不到 SMD_test_label.npy: {label_path}")

        train_data = _np_smd_patch.load(train_path).astype(_np_smd_patch.float32)
        test_data = _np_smd_patch.load(test_path).astype(_np_smd_patch.float32)
        test_label = _np_smd_patch.load(label_path).astype(_np_smd_patch.float32)

        mean = train_data.mean(axis=0, keepdims=True)
        std = train_data.std(axis=0, keepdims=True)
        std[std < 1e-6] = 1.0

        train_data = (train_data - mean) / std
        test_data = (test_data - mean) / std

        if self.mode == "train":
            self.data = train_data
            self.labels = _np_smd_patch.zeros((len(train_data),), dtype=_np_smd_patch.float32)
        elif self.mode == "val":
            self.data = train_data
            self.labels = _np_smd_patch.zeros((len(train_data),), dtype=_np_smd_patch.float32)
        elif self.mode in ["test", "thre"]:
            self.data = test_data
            self.labels = test_label
        else:
            raise ValueError(f"Unsupported SMD mode: {self.mode}")

        if len(self.data) < self.win_size:
            raise ValueError(f"SMD 数据长度 {len(self.data)} 小于 win_size={self.win_size}")

    def __len__(self):
        return (len(self.data) - self.win_size) // self.step + 1

    def __getitem__(self, index):
        start = int(index) * self.step
        end = start + self.win_size
        x = self.data[start:end]
        y = self.labels[start:end]
        return _torch_smd_patch.from_numpy(x).float(), _torch_smd_patch.from_numpy(y).float()
# ===================== SMD npy loader patch END =====================


def get_loader_segment(index, data_path, batch_size, win_size=100, step=1, mode='train', dataset='SKAB'):

    # ===================== SMD branch patch BEGIN =====================
    if dataset == "SMD":
        smd_dataset = _SMDNPYSegmentDataset(
            root_path=data_path,
            win_size=win_size,
            step=step,
            mode=mode,
        )
        shuffle = True if mode == "train" else False
        data_loader = DataLoader(
            dataset=smd_dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=0,
            drop_last=False,
        )
        return data_loader
    # ===================== SMD branch patch END =====================
    print(f"step: {step}")
    if (dataset == 'Dodgers'):
        dataset = DodgersSegLoader(data_path, win_size, step, mode)
    elif (dataset == 'ECG'):
        dataset = ECGSegLoader(data_path, win_size, step, mode)
    elif (dataset == 'GECCO'):
        dataset = GECCOSegLoader(data_path, win_size, step, mode)
    elif (dataset == 'PSM'):
        dataset = PSMSegLoader(data_path, win_size, step, mode)
    elif (dataset == 'Genesis'):
        dataset = GenesisSegLoader(data_path, win_size, step, mode)
    elif (dataset == 'HAI'):
        dataset = HAISegLoader(data_path, win_size, step, mode)
    elif (dataset == 'MSL'):
        dataset = MSLSegLoader(data_path, win_size, step, mode)
    elif dataset == "Compound":
        dataset = CompoundSegLoader(data_path, win_size, step, mode)
    elif dataset == "SMAP":
        dataset = SMAPSegLoader(data_path, win_size, step, mode)
    elif (dataset == 'NAB'):
        dataset = NABSegLoader(data_path, win_size, step, mode)
    elif (dataset == 'PUMP'):
        dataset = PUMPSegLoader(data_path, win_size, step, mode)
    elif (dataset == 'SensorScope'):
        dataset = SensorScopeSegLoader(data_path, win_size, step, mode)
    elif (dataset in ('SWAT', 'SWaT')):
        dataset = SWaTSegLoader(data_path, win_size, step, mode)
    elif (dataset == 'WaDi'):
        dataset = WaDiSegLoader(data_path, win_size, step, mode)
    elif (dataset == 'SVDB'):
        dataset = SVDBSegLoader(data_path, win_size, step, mode)
    elif (dataset == 'SKAB'):
        dataset = SKABSegLoader(data_path, win_size, step, mode)
    elif (dataset == 'Bearing'):
        dataset = BearingSegLoader(data_path, win_size, step, mode)
    else:
        raise ValueError(
            f"Unsupported dataset: {dataset}. 请在 data_loader.py 中添加对应的 SegLoader 分支，"
            f"并确认 dataset 名称和 test_script.py 里的 RUN_DATASETS 完全一致。"
        )

    shuffle = False
    if mode == 'train':
        shuffle = True

    data_loader = DataLoader(dataset=dataset,
                             batch_size=batch_size,
                             shuffle=shuffle,
                             num_workers=0,
                             drop_last=False)
    return data_loader
