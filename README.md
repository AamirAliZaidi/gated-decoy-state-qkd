# Gated parameter selection for decoy-state QKD

Code and data for the paper

> A. A. Zaidi, Y. Malhotra and J. Parikh, "Reliable Machine-Learning Parameter Selection for Decoy-State Quantum Cryptography: Failure Analysis and a Gated Search for BB84 and MDI-QKD".

A neural network predicts the decoy-state settings of finite-key BB84 and of four-intensity MDI-QKD. Three checks (range, distance to the cutoff, formula) decide whether its answer is accepted or sent to a numerical search.

## Files

| Path | Content |
| --- | --- |
| `qkd/keyrate_bb84.py`, `qkd/keyrate_mdi.py` | Finite-key key rates |
| `qkd/search_bb84.py`, `qkd/search_mdi.py` | Nelder-Mead searches for the best settings |
| `qkd/protocols.py`, `qkd/parallel.py` | Constants of the two protocols, worker processes |
| `qkd/predictors.py` | Neural network, random forest, gradient boosting, k-nearest neighbors |
| `qkd/gate.py` | Cutoff polynomial, cutoff-aware inputs and the gate (Algorithm 1) |
| `qkd/data.py`, `qkd/statistics.py`, `qkd/results.py` | Training ranges, wrong inputs, bootstrap intervals, conformal bounds, scoring |
| `generate_curves.py` | Makes the training, test and fresh curves in `data/` |
| `shift_tests.py` | Four predictor families on unseen curves, beyond the training range and with wrong inputs |
| `gate_tests.py` | Trust signals, gate, searches and timings |
| `tables.py`, `figure1.py` | Tables 1 to 3, Figure 1 and the numbers quoted in the text |
| `validate_keyrates.py` | Comparison with published key rates |
| `select_settings.py` | Settings for one channel |

## Use

```
pip install -r requirements.txt
python tables.py
python figure1.py
python validate_keyrates.py
python select_settings.py --protocol bb84 --Y0 1e-6 --ed 0.02 --N 1e12 --L 200
```

`tables.py` and `figure1.py` read the stored files in `data/` and `results/` and take a few seconds. `select_settings.py` trains one network first. The full computation, shown for BB84 (`--protocol mdi` for MDI-QKD):

```
python generate_curves.py --protocol bb84 --set train
python generate_curves.py --protocol bb84 --set test
python generate_curves.py --protocol bb84 --set fresh
python shift_tests.py --protocol bb84
python gate_tests.py --protocol bb84 --curves test
python gate_tests.py --protocol bb84 --curves fresh
```

These commands replace the stored files. With `--quick` the two test scripts do a small trial run and write to `quick/`.

The files in `results/` were computed with Python 3.14.6, NumPy 2.5.5, SciPy 1.18.1 and scikit-learn 1.10.0. Other versions or processors give slightly different searches and networks, so the last digits can change.

## Data

`data/<protocol>_<set>.csv.gz` has one row per channel and distance: channel number `curve`, dark-count yield `Y0`, misalignment `ed`, pulses `N`, fiber length `L_km` (per arm for MDI-QKD), best key rate `R`, the settings that reach it, search evaluations `nfev`, search time `t_s` and the cutoff distance `cutoff_km`. There are 1000 training, 250 test and 250 fresh curves per protocol.

`data/published_mdi_rows.csv` and `data/wang_lo_2019_fig4_bb84.csv` hold the published values used by `validate_keyrates.py`; the second file was read off the figure.

## Results

Every ratio is the key rate with the chosen settings divided by the stored best key rate. The large files are compressed with gzip; pandas opens them directly.

| File | Content |
| --- | --- |
| `<protocol>_shift_points.csv.gz` | Ratios of the four families; `regime` names the training range, `beyond` says how far a point lies outside it |
| `<protocol>_shift_wrong_inputs.csv.gz` | The same with wrong inputs, and the search with the same wrong inputs |
| `<protocol>_test_answers.csv.gz`, `<protocol>_fresh_answers.csv.gz` | Ratios of the five networks, predicted cutoff `cutoff_hat`, seed disagreement `dis_mlp` |
| `<protocol>_fresh_calibration.csv.gz` | The test curves scored by the networks of the fresh run, used for calibration |
| `<protocol>_test_searches.csv.gz`, `<protocol>_fresh_searches.csv.gz` | Ratio before the search (`ratio_pred`), after 55 evaluations (`r55`) and after convergence (`rfull`) |
| `<protocol>_test_wrong_inputs.csv.gz` | The five networks with wrong inputs |
| `<protocol>_test_timing.csv.gz` | Time of every step for single queries on one CPU thread |
| `tables/` | Output of `tables.py` and `figure1.py` |

`MLP` is the standard network, `CUT` the network with the two cutoff-aware inputs, and `s0` to `s4` are the five training seeds.

## Models

- BB84: C. C. W. Lim et al., Phys. Rev. A 89, 022307 (2014)
- MDI-QKD: Y.-H. Zhou, Z.-W. Yu and X.-B. Wang, Phys. Rev. A 93, 042324 (2016), with the channel of F. Xu et al., New J. Phys. 15, 113007 (2013)
- Published key rates for the comparison: W. Wang and H.-K. Lo, Phys. Rev. A 100, 062334 (2019), and W. Wang, PhD thesis, University of Toronto (2020), arXiv:2004.11003
