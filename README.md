# LHCb τ → μμμ decay classifier

An XGBoost classifier that separates simulated τ⁻ → μ⁻μ⁺μ⁻ decays from real LHCb background,
and passes the two physics checks of Kaggle's 2015
["Flavours of Physics"](https://www.kaggle.com/c/flavours-of-physics) challenge.

**Interactive version:** [krish2248.github.io/lhcb-tau-3mu](https://krish2248.github.io/lhcb-tau-3mu/),
where the figures react to you, and a
[guide that explains the project from scratch](https://krish2248.github.io/lhcb-tau-3mu/beginners.html)
for readers without a physics or machine-learning background.

<!-- results:start -->
| Quantity | Value [95% CI] | Five seeds, mean ± std | Requirement |
| --- | --- | --- | --- |
| Weighted AUC, out-of-fold | 0.9767 [0.9744, 0.9790] | 0.9763 ± 0.0006 | no target |
| Agreement, KS distance | 0.045 [0.035, 0.056] | 0.044 ± 0.002 | < 0.09: passed |
| Mass correlation, Cramér-von Mises | 0.00106 [0.00061, 0.00151] | 0.00105 ± 0.00001 | < 0.002: passed |
| Efficiency real data / simulation, at 50% signal efficiency | 0.956 [0.927, 0.984] |  | 1 is ideal |
| Efficiency real data / simulation, at 70% signal efficiency | 1.019 [0.994, 1.043] |  | 1 is ideal |
| Efficiency real data / simulation, at 90% signal efficiency | 1.027 [1.008, 1.046] |  | 1 is ideal |
<!-- results:end -->

- The weighted AUC counts the part of the ROC curve with low signal efficiency most. A perfect
  classifier scores 1 and a random one 0.7, not 0.5.
- The intervals only contain the statistical uncertainty.
- The efficiency ratios show that the classifier does not treat real data and simulation
  exactly alike. Where the interval does not contain 1, the difference is significant.

## Figures

![ROC curve](reports/figures/roc.png)

![Classifier output on real and simulated control-channel events](reports/figures/agreement.png)

![Efficiency on real data and simulation](reports/figures/efficiency.png)

![Background mass spectrum before and after cuts](reports/figures/mass_sculpting.png)

The bump between 1750 and 1800 MeV is already in `check_correlation.csv` before any cut. What
matters is whether a cut makes it stand out more. It does not, but the cuts do tilt the
spectrum towards low masses, see the limitations.

![Most important features](reports/figures/shap_bar.png)

![SHAP values per event](reports/figures/shap_beeswarm.png)

![SHAP values of the top three features](reports/figures/shap_dependence.png)

[docs/PHYSICS.md](docs/PHYSICS.md) explains why the top features make sense.

## The data, honestly

- **The background is real LHCb data**, from a mass range where τ → 3μ cannot appear.
- **The signal is simulated.** Nobody has observed this decay, so there is no real signal to
  train on. Every search for it has to simulate the signal.
- **The control channel D_s⁺ → φ(μ⁺μ⁻)π⁺ really happens.** The data contain real events and
  simulation of it. They show whether the classifier treats the two alike.

A weighted AUC close to 1 is a warning sign here. The top teams of the challenge reached 1.0
with what the organisers later called "a clever way to bypass additional checks"
([arXiv:2012.08520](https://arxiv.org/abs/2012.08520), section 3.4). There is also a shortcut
in the columns: the mass can be rebuilt from the momentum, the lifetime and the flight
distance, and the training background has a gap exactly at the τ mass.
[docs/DATA.md](docs/DATA.md) has the details.

## Physics in five lines

- τ⁻ → μ⁻μ⁺μ⁻ violates charged-lepton flavour. In the Standard Model with massive neutrinos,
  such branching fractions are of order 10⁻⁴⁰ or smaller, so an observation would mean new
  physics ([arXiv:1409.8548](https://arxiv.org/abs/1409.8548)).
- LHCb's Run 1 search used 1.0 fb⁻¹ at 7 TeV and 2.0 fb⁻¹ at 8 TeV. It found no signal and set
  B(τ⁻ → μ⁻μ⁺μ⁻) < 4.6 × 10⁻⁸ at 90% CL (JHEP 02 (2015) 121).
- The Kaggle challenge built on that search.
- The control channel tests whether real data and simulation agree.
- The mass check exists because a classifier that depends on the mass can create a fake peak
  where the signal is expected.

## Method

**Columns that are never used:** `id`, `signal`, `mass`, `production`, `min_ANNmuon` and
`SPDhits`. The reasons are in `src/tau3mu/features.py`, and a test enforces the list.

**Model.** XGBoost with fixed, common settings that I did not tune. Five-fold stratified
cross-validation, where early stopping uses a separate part of the training folds. The final
model is fitted on all training events with the average number of trees.

**Choice of features.** A model on all allowed columns fails the agreement check, because the
simulation describes some of them badly. So I compared real data and simulation for every
single feature in the control channel, and dropped the features with a large KS distance:

- The code tries three limits (0.09, 0.07 and 0.05) and keeps the first one for which the
  model passes both checks. I set these limits before I had trained a model with any of them.
- The code makes this choice on a random half of the control channel. The column "KS, other
  half" in the ablation table is from the half that it does not use. This half is not
  completely blind: I had looked at the full control channel before I settled on this method.

**Engineered features.** I tried flight-distance significance and the minimum and maximum over
the three tracks of four variables. A group had to pass three tests: the gain in weighted AUC
is significant, both checks still pass, and the columns it is computed from are well simulated.
I added the third rule after seeing the results: the minimum track χ² raised the AUC, but it
also raised the KS distance, because it is computed from columns I had just dropped. No group
passed all three tests, so the final model has no engineered features.

<!-- features:start -->
- Limit on the KS distance of a single feature: 0.05
- Dropped as badly simulated (19): `LifeTime`, `FlightDistance`, `FlightDistanceError`, `IP`, `IPSig`, `pt`, `IP_p0p2`, `IP_p1p2`, `CDF1`, `p0_track_Chi2Dof`, `p1_track_Chi2Dof`, `p2_track_Chi2Dof`, `p1_IP`, `p2_IP`, `p1_IPSig`, `p2_IPSig`, `p0_pt`, `p0_p`, `p0_eta`
- Used by the final model (26): `dira`, `VertexChi2`, `DOCAone`, `DOCAtwo`, `DOCAthree`, `isolationa`, `isolationb`, `isolationc`, `isolationd`, `isolatione`, `isolationf`, `iso`, `CDF2`, `CDF3`, `ISO_SumBDT`, `p0_IsoBDT`, `p1_IsoBDT`, `p2_IsoBDT`, `p0_IP`, `p0_IPSig`, `p1_pt`, `p2_pt`, `p1_p`, `p2_p`, `p1_eta`, `p2_eta`
- Trees in the final model: 404
- Momentum x lifetime / flight distance has a correlation of 0.988 with the mass in `check_correlation.csv`

| Engineered group | Tried | Gain in weighted AUC [95% CI] | Kept |
| --- | --- | --- | --- |
| flight | none |  | no: badly simulated themselves |
| IPSig | none |  | no: badly simulated themselves |
| IsoBDT | `IsoBDT_min`, `IsoBDT_max` | 0.0000 [-0.0006, 0.0005] | no: gain not significant |
| track_Chi2Dof | `track_Chi2Dof_min` | 0.0027 [0.0018, 0.0036] | no: computed from badly simulated `p0_track_Chi2Dof`, `p1_track_Chi2Dof`, `p2_track_Chi2Dof` |
| pt | `track_pt_min` | 0.0003 [-0.0002, 0.0009] | no: gain not significant |
<!-- features:end -->

**Uncertainties.** 1,000 bootstrap samples, or 200 for the gains of the engineered features.
The intervals are the value ± 1.96 times the
bootstrap standard error. The usual percentile interval is biased for the KS and Cramér-von
Mises values, because a bootstrap sample contains many events twice.

## Ablation

<!-- ablation:start -->
| Model | Features | Weighted AUC | Weighted AUC, all events | KS | KS, other half | CvM | Passes both |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Official baseline | 3 | 0.8251 | 0.8110 | 0.068 | 0.060 | 0.00098 | yes |
| XGBoost, all allowed features | 45 | 0.9866 | 0.9902 | 0.126 | 0.126 | 0.00095 | no |
| XGBoost, all allowed features + SPDhits | 46 | 0.9915 | 0.9935 | 0.280 | 0.291 | 0.00103 | no |
| XGBoost, features with KS < 0.09 | 39 | 0.9859 | 0.9894 | 0.125 | 0.121 | 0.00099 | no |
| XGBoost, features with KS < 0.07 | 35 | 0.9842 | 0.9870 | 0.095 | 0.085 | 0.00093 | no |
| XGBoost, features with KS < 0.05 | 26 | 0.9767 | 0.9801 | 0.045 | 0.043 | 0.00106 | yes |
| XGBoost, KS < 0.05 + IsoBDT_min + IsoBDT_max | 28 | 0.9767 | 0.9800 | 0.045 | 0.040 | 0.00104 | yes |
| XGBoost, KS < 0.05 + track_Chi2Dof_min | 27 | 0.9794 | 0.9826 | 0.075 | 0.068 | 0.00101 | yes |
| XGBoost, KS < 0.05 + track_pt_min | 27 | 0.9770 | 0.9803 | 0.045 | 0.039 | 0.00105 | yes |
<!-- ablation:end -->

Weighted AUC is out-of-fold, for events with `min_ANNmuon > 0.4` as in the challenge. The
limits are KS < 0.09 and CvM < 0.002. The models with the highest AUC are the ones that fail
the agreement check, so part of their score may come from errors in the simulation.

## Limitations

- **The signal is simulated.** The performance is measured on simulated signal and real
  background, and it can be better than it would be on real signal.
- **Passing the KS check does not prove that the classifier ignores errors of the simulation.**
  G. Louppe and T. Head show an example of a classifier that passes and still exploits them.
- **The mass spectrum tilts.** The Cramér-von Mises check passes, but background with a low
  mass passes the cuts more often than background with a high mass. There is no peak at the τ
  mass, but an analysis would have to model this slope. The next section shows where it
  comes from.
- I chose the features with the help of the control channel, so the KS value of the full sample
  is not completely independent.
- The data were published for the 2015 challenge (the collisions were recorded in 2011 and
  2012) and contain only what the challenge published.
- This is not an LHCb result.

### Where the mass tilt comes from

Share of background in `check_correlation.csv` that passes the cuts of the final model:

<!-- mass:start -->
| Signal efficiency | 1600-1750 MeV | 1750-1800 MeV | 1800-1950 MeV |
| --- | --- | --- | --- |
| 50% | 0.044 [0.035, 0.054] | 0.021 [0.014, 0.028] | 0.017 [0.011, 0.023] |
| 70% | 0.087 [0.073, 0.100] | 0.060 [0.049, 0.072] | 0.046 [0.037, 0.055] |
| 90% | 0.253 [0.233, 0.274] | 0.211 [0.192, 0.230] | 0.191 [0.173, 0.208] |

On average, the final model gives background at 1600-1750 MeV a log-odds that is 0.280 higher than at 1800-1950 MeV. SHAP values split this gap by feature. The three largest parts are `dira` 0.216, `VertexChi2` 0.033 and `p2_p` 0.028, so `dira` alone gives 77% of the gap.

The training background has the same tilt. Out of fold, the cuts at 50%, 70% and 90% signal efficiency keep 4.9%, 9.5% and 26.2% of its events below 1750 MeV, and 1.8%, 4.4% and 19.4% of its events above 1800 MeV.

Without `dira`, the model has a weighted AUC of 0.9434 instead of 0.9767, KS 0.033 and CvM 0.00089. Share of background that passes its cuts:

| Signal efficiency | 1600-1750 MeV | 1750-1800 MeV | 1800-1950 MeV |
| --- | --- | --- | --- |
| 50% | 0.093 [0.079, 0.106] | 0.069 [0.057, 0.081] | 0.079 [0.067, 0.091] |
| 70% | 0.180 [0.162, 0.198] | 0.152 [0.135, 0.169] | 0.175 [0.158, 0.191] |
| 90% | 0.401 [0.378, 0.424] | 0.362 [0.339, 0.384] | 0.380 [0.358, 0.401] |
<!-- mass:end -->

So the tilt is the price of the most important feature: low-mass background looks more like
the signal in how well it points back to the collision. I have not found out why. I keep
`dira`, because the tilt is smooth and a model without it lets much more background through
at every mass.

## Reproduce

You need [uv](https://docs.astral.sh/uv/) and a Kaggle account that has accepted the
[competition rules](https://www.kaggle.com/c/flavours-of-physics/rules).

```
git clone https://github.com/krish2248/lhcb-tau-3mu.git
cd lhcb-tau-3mu
uv sync
uv run pytest
uv run kaggle auth login
uv run tau3mu all
```

The tests do not need the data. `tau3mu all` runs the steps `data`, `cv`, `fit`, `checks`,
`explain`, `site` and `report`, which you can also run one by one. All numbers in the tables
above are generated from `reports/metrics.json`.

The interactive page lives in `site/`. It reads `reports/metrics.json` and
`reports/site_data.json`, which the `site` step writes. That file holds only summaries such as
histograms and curves, never single events, and a test checks this. GitHub Actions publishes
the page on every push. To look at it locally, copy the two files into `site/data/` and serve
the folder, for example with `python -m http.server`.

## References

- LHCb collaboration, *Search for the lepton flavour violating decay τ⁻ → μ⁻μ⁺μ⁻*, JHEP 02
  (2015) 121, [arXiv:1409.8548](https://arxiv.org/abs/1409.8548)
- D. Rousseau and A. Ustyuzhanin, *Machine Learning scientific competitions and datasets*,
  [arXiv:2012.08520](https://arxiv.org/abs/2012.08520)
- G. Louppe and T. Head, *Classification with a control channel*,
  [slides](https://orbi.uliege.be/bitstream/2268/226070/2/slides.pdf)
- [Starter kit of the challenge](https://github.com/yandexdataschool/flavours-of-physics-start).
  I wrote the metrics myself and compared them with this code on random inputs.
- The page uses [D3](https://d3js.org) 7.9.2 (ISC licence) and the CMU Serif font (SIL Open
  Font License), both copied into `site/` with their licence files.

## Not done

- Boosting with a flatness term in the loss (`hep_ml`). It was planned for the case that the
  mass check fails, and it passes. A quick trial outside this repository did not remove the
  tilt of the mass spectrum.
- Correcting the simulation with the control channel, which Louppe and Head recommend as the
  better protocol. Here the control channel is the agreement check itself, and I fit nothing on
  the check files. A correction would need a separate sample of the control channel.
- Finding out why low-mass background points back to the collision more like the signal does.

## Data terms

The data are not part of this repository. The competition rules allow their use "solely for the
purpose and duration of the Competition" and do not allow passing them on. Read the
[rules](https://www.kaggle.com/c/flavours-of-physics/rules) before you download them.

This is a personal project. It is not affiliated with LHCb or CERN.
