# The data

The files come from the 2015 Kaggle competition
[Flavours of Physics](https://www.kaggle.com/c/flavours-of-physics). The quotes are from the
pages of the competition. The counts are from the files themselves, and `uv run tau3mu data`
followed by `uv run tau3mu report` writes them here.

<!-- files:start -->
| File | Rows | Columns | `signal = 0` | `signal = 1` |
| --- | --- | --- | --- | --- |
| `training.csv` | 67,553 | 51 | 25,879 | 41,674 |
| `test.csv` | 855,819 | 47 | no label | no label |
| `check_agreement.csv` | 331,147 | 49 | 322,942 | 8,205 |
| `check_correlation.csv` | 5,514 | 48 | no label | no label |

38,012 training events have `min_ANNmuon > 0.4`. 63% of the real events in `check_agreement.csv` have a negative weight.
<!-- files:end -->

## Background is real, signal is simulated

> "Signal events have been simulated, while background events are real data." (Data page)

> "This real data is collected by the LHCb detectors observing collisions of accelerated
> particles with a specific mass range in which τ → 3μ can't happen." (Data page)

In `training.csv`, background has a mass between 1600 and 1950 MeV, with a gap around the τ
mass (about 1777 MeV). The signal peaks inside this gap. A search has to simulate its signal,
because nobody has observed the decay.

## The control channel

> "We provide both data and simulation samples for this decay, to which the classifier is
> applied." (Agreement Test page)

D_s⁺ → φ(μ⁺μ⁻)π⁺ is a decay that really happens and looks similar to the signal. In
`check_agreement.csv`, `signal` does not mean signal and background:

- `signal = 0`: real data. `weight` comes from the sPlot method. It separates the real decays
  from the background below them, and it can be negative.
- `signal = 1`: simulation, always with `weight = 1`.

The KS check uses these weights.

## The mass check

> "This dataset contains only real background events recorded at LHCb to evaluate your
> submission correlation with mass locally." (Data page)

Two things about `check_correlation.csv` that the page does not mention:

- It does cover the mass window that is empty in the training background.
- It has about three times more events per MeV between 1750 and 1800 MeV than next to this
  window. So its mass spectrum has a bump before any cut, and a figure of the spectrum after a
  cut has to be compared with the spectrum before the cut.

## The test file

> "The test dataset has all the columns that training.csv has, except mass, production,
> min_ANNmuon, and signal." (Data page)

This matches the file. `test.csv` has no labels, and I do not use it for anything.

## Columns that no model may use

| Column | Reason | In `test.csv` |
|---|---|---|
| `id` | row number | yes |
| `signal` | the target | no |
| `mass` | a classifier that depends on the mass can fake a peak | no |
| `production` | exists only for simulated signal, set to -99 for background | no |
| `min_ANNmuon` | the Data page says it "should not be used for training" | no |
| `SPDhits` | badly modelled in simulation, see the ablation table in the README | yes |

## The mass is hidden in the other columns

Leaving out `mass` is not enough. For a particle that flies a distance L with momentum p and
lives for a time t, the mass is m = p t / L. All three are in the file: the momenta of the
tracks, `LifeTime` and `FlightDistance`. The README gives the correlation between this
estimate and the real mass.

Because the training background has a gap at the τ mass, a model that rebuilds the mass can
separate the classes without learning anything about the decay. I compute the estimate only
to show this, and never use it as a feature. The final model does not get `LifeTime` or
`FlightDistance`.
