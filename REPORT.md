# Retesting Heinsfeld et al. (2018): autism detection from resting-state fMRI

**Day 1 of 3 (internship project). Data: ABIDE I, 1,035 people (505 autism, 530 control), 17 sites.**
Same data, preprocessing, atlas and network as the paper (C-PAC, filtered with global signal regression, CC200, 19,900 connections).

## Questions
1. Does the published 70% (mixed sites) and 65% (unseen sites) hold up?
2. Was the unseen-site test really unseen?
3. Does the deep network beat simple linear models, and does pretraining help?
4. Can a simple, leak-free model pass 70% on unseen sites?

## Main results

| Model | Mixed sites, 10-fold x 3 | Unseen sites (17) |
|---|---|---|
| Age, sex, head motion, site only | 56.9% | 56.8% |
| Network, no pretraining | 67.3% | 66.2% |
| Network, authors' pretraining | 66.8% | 65.5% |
| Network, modern pretraining | 67.6% | 66.8% |
| Linear SVM | 69.6% | 68.1% |
| Combined features (Pearson + tangent + Tangent Pearson), linear SVM | 70.9% | 69.1% |
| Combined features + age, sex | **71.9%** (69.3-74.4) | **70.2%** (67.4-72.9) |
| *Published network* | *70%* | *65%* |

Bracketed values are 95% intervals from resampling people. Always guessing "control" scores 51.2%.

![Model comparison](results/fig_models.png)

## Findings

**1. The published unseen-site table was very likely not an unseen-site test.**
The paper says each left-out site was the test set. The authors' public code (including the version from June 2017) drops a site, then runs cross-validation on the *remaining* sites, so the dropped site is never tested.
- Truly unseen sites: accuracy ranges from 46% to 83% (spread SD 9.1 points).
- The released-code method: 65% to 69% (SD 1.1 points).
- Published Table 3: 63% to 68% (SD 1.5 points).
- If every site were truly 65% accurate, sites of these sizes would spread by about 6.9 points on average by chance alone; a spread as small as the published one never occurred in 20,000 simulations.

The published table matches the released code's behaviour, not a real unseen-site test. This is strong evidence, not proof: the authors may have run different, unpublished code.

![Per-site accuracy](results/fig_sites.png)

**2. The overall numbers roughly hold.** Our network gets 66.2% on truly unseen sites (published 65%), but 67.3% on mixed sites (published 70%).

**3. The deep network does not beat a linear SVM.** The SVM is 2.3 points higher on mixed sites (p = 0.07) and 1.9 points higher on unseen sites (p = 0.19). Given the same training people as the network, the gap shrinks to under 1.3 points. The network took about 35 s to 4 min per fold on an RTX 4050; the SVM takes under a second.

**4. Pretraining does not help.** Authors' pretraining vs none: -0.5 points (mixed), -0.7 points (unseen). Modern pretraining: +0.3 and +0.6 points. None of these differences is significant.

**5. Letting pretraining see test scans did not inflate accuracy here.** It lowered it (-4.3 points on unseen sites, p = 0.005). The authors' code also keeps pretraining on training people only, so leakage is not the explanation for the published numbers.

**6. Head motion and demographics carry a little signal, not most of it.** The autism group moved more (mean FD 0.157 vs 0.103), and age, sex, motion and site alone reach 57%. Connectivity models are 11-13 points higher than this.

**7. A leak-free model passes 70% on unseen sites, only just.** Combined connectivity features with age and sex reach 70.2%, 4.1 points above our network (p = 0.006) and 2.1 points above the plain SVM (p = 0.07). The version without age and sex was named as the primary model before testing; it reached 69.1%.

**8. Accuracy differs by sex and site.** Unseen-site accuracy (SVM): 74.5% for the 157 females vs 67.0% for the 878 males. Sites range from 47% to 79% for the SVM.

## Method notes
- Splits: 10-fold stratified by site and diagnosis, repeated 3 times; leave-one-site-out over 17 sites. As in the paper, 33% of training people are held out to choose the network's best epoch and the SVM's C.
- Everything is fitted on training people only, including the tangent reference matrix, centring, scaling and hyperparameters. Automated tests check that splits never overlap, test labels cannot change predictions, the dropped site is never tested in the released-code design, and pretraining does not collapse.
- Tests: corrected resampled t-test (Nadeau-Bengio) for repeated 10-fold; exact McNemar test for unseen sites. p-values are not corrected for multiple comparisons.
- Network: a PyTorch port of the released TensorFlow code (19,900-1000-600-2, tanh, dropout keep 0.6/0.8, SGD with momentum 0.1 to 0.9, 100 epochs, batch 10). The released code's pretraining settings differ from the paper's text (corruption 0.7/0.9 vs 0.2/0.3); we followed the code.

## Limitations
- Our port may differ from the original TensorFlow code in small ways (initialisation, noise sampling).
- The modern-pretraining variant needed one fix during the run: inputs are now centred, after it first collapsed. The fix was chosen using unit statistics and validation people, never test scores.
- One dataset. ABIDE II should be used once, as a final external test.
- The combined-feature model was the result of one planned attempt; adding further variants and keeping the best would overstate accuracy.

## Reproduce
```
python download_data.py
python -m pytest -q tests
python run.py loso; python run.py released --models dnn_random; python run.py kfold
python improve.py loso; python improve.py kfold
python analyze.py
```
Outputs are written to `results/`.
