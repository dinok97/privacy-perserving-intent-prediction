# Training

Train and evaluate pedestrian-intent classifiers from exported clip features.
The scripts support logistic regression and GRU, LSTM, and 1D-CNN sequence
models (can be add as needed).

## Setup

From the repository root:

```bash
pip install -r training/requirements.txt
```

Feature files must exist under `data/pipeline_results/data` by default. Each
clip needs `<clip>_features.json`. Privacy-tier training also needs the matching
`<clip>_features_F1.json` through `F4.json` files; these are created by the
pipeline.

Check the available data and splits without training:

```bash
python training/train_intent.py --dry-run
```

## Feature sets

- `core4`: the four-signal baseline.
- `F0`: all exported features.
- `F1-F4`: progressively privacy-filtered feature files.

Models, feature sets, and horizons can be selected by name:

```bash
python training/train_intent.py --model logistic --features core4
python training/train_intent.py --model gru,lstm --features F0
python training/train_intent.py --model all --features F2-F4 --horizon 1.0
```

To tune hyperparameters using validation ROC-AUC:

```bash
python training/train_intent.py --model gru,lstm,cnn --features F0 --tune yes
```

`--dry-run` still validates data coverage and split settings. Run
`python training/train_intent.py --help` for every option.


## Train over horizons

From the `training/` folder, run the horizon sweep:

```bash
cd training
./run_train_over_horizons.sh
```

The script trains horizon 0.5, 1.0, 1.5, 2.0, and 2.5 seconds into `runs/h<value>/`,
then writes test CSV files to `results/`.

## Output

Each selected feature set is written below `--output`, for example:

```text
data/training/intent/
  core4/
    logistic.joblib
    summary.json
  F0/
    gru.pt
    lstm.pt
    cnn.pt
    summary.json
```

`summary.json` records split coverage, feature order, normalization, selected
hyperparameters, and test metrics. Horizon testing writes one
`<model>_test_results.csv` per model.
