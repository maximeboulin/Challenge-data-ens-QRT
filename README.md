# ENS × QRT Data Challenge: trust an allocation, or bet against it?

Predict the **sign of the next-day return** of anonymised asset allocations, from their last 20 days of returns, signed volumes and turnover.

- **Data**: 527,073 training rows (2,522 dates, 278 allocations) and 31,870 test rows (120 unseen dates)
- **Metric**: accuracy
- **Challenge**: [challengedata.ens.fr, challenge 167](https://challengedata.ens.fr/participants/challenges/167/)

The signal is very weak: always predicting "positive" scores 50.7% on the training set.

## Results

| Model | Folds | CV accuracy | Public score |
|---|---|---|---|
| LightGBM (official benchmark) | 8 | 52.22% | 50.79% |
| MLP + embeddings | 3 | 52.16% | 51.39% |
| MLP + embeddings | 8 | 52.42% | 51.01% |
| GRU + embeddings | 3 | 52.41% | 51.11% |
| GRU + embeddings | 8 | **52.74%** | **51.42%** |
| MLP + GRU average | 8 | not measured | 51.00% |
| Attention across allocations | 3 | 52.14% | 51.26% |
| Attention across allocations | 8 | 52.41% | not submitted |

CV scores are slightly optimistic for the neural networks, because early stopping uses the validation fold. The noise on a public score is about ±0.8 point (one standard error over 120 dates), so models are compared fold by fold in CV rather than on the leaderboard.

## Approach

- **Validation by date**: rows of the same date share the same market context, so a date is never split between training and validation. Scalers are fitted on the training dates only.
- **Features**: rolling mean returns, volatility, averages over all allocations of the date, and the missing pattern of `SIGNED_VOLUME_1` (74% missing).
- **Embeddings**: learned vectors for `ALLOCATION` and `GROUP`.
- **Ensembling**: test probabilities are averaged over the fold models.

## Ideas tested

| Idea | Outcome |
|---|---|
| **GRU** reading the 20 days as a sequence | Best CV so far, better than the MLP on 6 folds out of 8 |
| **Averaging MLP and GRU** | No gain on the public score |
| **Test-like validation** | 89% of test rows are on "full" dates (about 278 allocations), against 67% in training. These dates are harder: 51.9% against 53.5%. Reweighting lowers the MLP estimate from 52.42% to 52.07% |
| **Standardising features within each date** | No gain (-0.1 point) |
| **Training on full dates only** | No gain |
| **Giving more weight to large moves in the loss** | No clear gain (+0.05 point, 4 folds out of 8) |
| **Attention across the allocations of a date** | On par with the MLP: 52.08% against 52.07% on the test-like measure, better on 5 folds out of 8 |

**Next step**: combine the GRU (history of each allocation) with attention (context of the date).

## Files

| File | Content |
|---|---|
| `MLP.ipynb` | MLP, test-like validation, average over random seeds |
| `GRU.ipynb` | GRU on the 20-day sequence |
| `ATTENTION.ipynb` | Attention across the allocations of a date |
| `BLEND.ipynb` | Average of the MLP and GRU probabilities |
| `benchmark_submission.ipynb` | Official benchmark |

## Run

1. Download the data from the challenge website and place `X_train.csv`, `y_train.csv`, `X_test.csv` and `sample_submission.csv` in this folder. They are not included here.
2. `pip install torch pandas numpy scikit-learn jupyter`
3. Run a notebook. `QUICK = True` gives a fast 3-fold run, `QUICK = False` the full 8-fold run.

`BLEND.ipynb` needs the probabilities saved by the MLP and GRU notebooks.
