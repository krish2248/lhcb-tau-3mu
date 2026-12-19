# Why the most important features work

The ranking comes from the SHAP values of the final model (`reports/metrics.json`, section
`shap`). The explanations are from LHCb papers. Where I have no source, I only describe what
the model does.

## `dira`: does the candidate point back to the collision?

`dira` is the cosine of the angle between the momentum of the candidate and the line from the
collision point to its decay vertex. The model prefers small angles.

A real τ comes from the collision region, so its momentum points along its flight path. LHCb
requires cos θ > 0.99 "to remove poorly reconstructed candidates", and notes that the τ mostly
comes from charm mesons and is almost collinear with them, so the extra flight of the charm
meson barely changes the direction [1, section 4].

## `VertexChi2`: do the three tracks meet in one point?

This is the quality of the fit of a common vertex. Small values are good, and the model
prefers them.

The three muons of a real decay start at the same point. The LHCb classifier also uses the
vertex fit quality and "aims to reject backgrounds from combinations of tracks that do not
share a common vertex" [1, section 5].

## `ISO_SumBDT`, `iso`, `CDF2`, `p0_IsoBDT`: are there other tracks nearby?

The competition calls these track and cone isolation variables and does not define them
further.

Background muons often come from heavier hadrons that also produce other charged particles.
LHCb describes this for B⁰ₛ → μ⁺μ⁻, where isolation variables "quantify the compatibility of
the other tracks in the event with originating from the same hadron decay as the signal muon
candidates" [2].

## `p0_IP`: does the track miss the collision point?

This is the smallest distance between a track and the collision point. The model prefers
larger values.

The τ flies before it decays, so its muons do not come from the collision point. LHCb requires
tracks with "a significant separation from the PV", the primary vertex [1, section 4].

## `p1_p`, `p2_p`, `p1_eta`: momentum and direction of single muons

The model prefers lower momenta and lower pseudorapidities. I have no source that explains
this direction. The comparison is between simulated signal and real background, so part of it
could come from the simulation and not from the decay.

## Sources

1. LHCb collaboration, *Search for the lepton flavour violating decay τ⁻ → μ⁻μ⁺μ⁻*, JHEP 02
   (2015) 121, [arXiv:1409.8548](https://arxiv.org/abs/1409.8548)
2. LHCb collaboration, *Measurement of the B⁰ₛ → μ⁺μ⁻ branching fraction and effective lifetime
   and search for B⁰ → μ⁺μ⁻ decays*, [arXiv:1703.05747](https://arxiv.org/abs/1703.05747)
