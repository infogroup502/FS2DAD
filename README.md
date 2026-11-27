# FS2D-AD: Industrial Time-Series Anomaly Detection via Full-Spectrum 2D Feature Maps

This repository provides the PyTorch implementation of FS2D-AD for unsupervised timestamp-wise anomaly detection in multivariate time series.

## Requirements

Use Python 3.10–3.12. The main dependencies are PyTorch 2.8, NumPy, pandas, scikit-learn, PyWavelets, and ptwt. See [requirements.txt](requirements.txt) for the complete list.

```bash
pip install -r requirements.txt
```

## Data

Place each dataset in `dataset/<dataset>/`. Use the following file names:

- `<dataset>_train.npy`
- `<dataset>_test.npy`
- `<dataset>_test_label.npy`

The training and test arrays have shape `[timestamps, variables]`. The test label array contains one binary label per timestamp, with `1` indicating an anomaly.

The benchmark datasets can be obtained from [SKAB](https://github.com/waico/SKAB), [NASA telemetry (MSL and SMAP)](https://github.com/khundman/telemanom), [PSM](https://huggingface.co/datasets/THULab/PSM), [PUMP](https://www.kaggle.com/datasets/nphantawee/pump-sensor-data), and [iTrust (WaDi and SWaT)](https://www.sutd.edu.sg/itrust/itrust-labs/datasets). For SWaT, the loader accepts both `SWAT_` and `SWaT_` file name prefixes.

## Code Description

- `data_factory/` loads and preprocesses datasets.
- `main.py` reads the configuration and starts training or evaluation.
- `metrics/` contains the evaluation metrics and their integrity check. It includes license notices for [TSB-UAD](https://github.com/TheDatumOrg/TSB-UAD), [Exathlon](https://github.com/exathlonbenchmark/exathlon), and [affiliation metrics](https://github.com/ahstat/affiliation-metrics-py).
- `model/` contains the FS2D-AD model and its [RevIN license notice](model/RevIN-MIT.txt).
- `solver.py` handles training, anomaly scoring, and evaluation.
- `utils/` contains inference utilities and the [blank experiment configuration](utils/config.example.json).
- `requirements.txt` lists the Python dependencies.

## Usage

1. Install the dependencies and prepare the data files.
2. Copy `utils/config.example.json` to `config.json` in the repository root and fill in the `null` values. Use lists for `local_size` and `global_size`, with matching short and long context lengths. Set `input_c` and `output_c` to the number of variables. Enter `anormly_ratio` as a percentage.
3. Run the following command from the repository root to train and evaluate the model. This example uses the PSM dataset.

```bash
python main.py --config config.json --dataset PSM
```

The model checkpoint is saved in `checkpoints/`, and the evaluation metrics and timestamp-wise anomaly scores are saved in `result/`. To evaluate an existing checkpoint, use the same configuration and provide its path.

```bash
python main.py --config config.json --dataset PSM --mode test --checkpoint "checkpoints/<checkpoint>.pt"
```

Add `--use_gpu false` for CPU execution. Use `--data_path` if the data are stored outside `dataset/<dataset>/`.
