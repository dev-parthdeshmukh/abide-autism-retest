# Retesting deep learning for autism classification on ABIDE I

A leak-free retest of Heinsfeld et al. (2018), *Identification of autism spectrum disorder using deep learning and the ABIDE dataset*, NeuroImage: Clinical 17:16-23 ([doi:10.1016/j.nicl.2017.08.017](https://doi.org/10.1016/j.nicl.2017.08.017)).

Same 1,035 participants, preprocessing (C-PAC, global signal regression) and CC200 atlas as the original study.

| Model | Mixed sites (10-fold x 3) | Unseen sites (17) |
|---|---|---|
| Age, sex, head motion, site only | 56.9% | 56.8% |
| Network, no pretraining | 67.3% | 66.2% |
| Network, authors' pretraining | 66.8% | 65.5% |
| Linear SVM | 69.6% | 68.1% |
| Combined connectivity features + age, sex | 71.9% | 70.2% |
| Published network | 70% | 65% |

Main findings: the network does not beat a tuned linear SVM, autoencoder pretraining gives no measurable benefit, and the released code's leave-site-out design never tests the held-out site. At truly unseen sites, accuracy ranges from 46% to 83%. See [REPORT.md](REPORT.md) for details.

![Per-site accuracy](results/fig_sites.png)

## Files

| File | Purpose |
|---|---|
| `download_data.py` | Downloads the ABIDE I phenotype table and CC200 time series (about 430 MB) |
| `data.py` | Connectivity features and leak-free train / validation / test splits |
| `models.py` | PyTorch port of the original network, and baseline models |
| `run.py` | Runs the 10-fold, leave-one-site-out and released-code designs |
| `improve.py` | Tangent-space and Tangent Pearson features, combined model |
| `analyze.py` | Tables, statistical tests and figures |
| `tests/` | Leakage and correctness tests |
| `results/` | Saved predictions, tables and figures |

## Reproduce

Python 3.11. Install PyTorch for your GPU, then the rest:

```
pip install -r requirements.txt
python download_data.py
python -m pytest -q tests
python run.py loso
python run.py released --models dnn_random
python run.py kfold
python improve.py loso
python improve.py kfold
python analyze.py
```

The full run takes about 5 hours on an RTX 4050 laptop GPU and resumes if interrupted.

## Data

The ABIDE data are not included. `download_data.py` fetches them from the Preprocessed Connectomes Project. ABIDE data are shared under their own terms; see the [ABIDE website](https://fcon_1000.projects.nitrc.org/indi/abide/).
