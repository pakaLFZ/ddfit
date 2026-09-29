# ddfit

**Fit SIMsalabim drift-diffusion models to measured JV curves, and find every
parameter set that fits, not just the first one an optimiser reaches.**

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

`ddfit` drives [SIMsalabim](https://github.com/kostergroup/SIMsalabim)'s `simss`
solver. It searches a parameter box, caches every simulation, and then maps the
distinct regions of parameter space that reproduce the measurement equally
well. The command line, a notebook and a plain script all call the same
`Study` object and get the same results.

**New to ddfit? Start with the [guide](docs/guide.md).** It takes one
measured curve through a whole study step by step, then documents every input
file, command and `Study` method.

```bash
ddfit init --data-dir data --simss-dir SIMsalabim/SimSS   # scaffold a study
ddfit doctor                                              # check before spending hours
ddfit fit --budget 2000                                   # search
ddfit basins                                              # which combinations fit?
```

---

## The gap it fills

**A drift-diffusion fit to one JV curve usually has more than one answer.**
Generation rate trades against mobility, and electrode work function against
trap density. So several quite different parameter sets can reproduce the same
curve. This is a property of the physics, not a bug in the optimiser.

Existing SIMsalabim fitting tools, such as
[BOAR](https://github.com/i-MEET/boar) and its successor
[optimPV](https://github.com/openPV-lab/optimPV), use Bayesian optimisation to
find *a* best fit. That is the right tool when one answer is expected. It is
the wrong one when the question is *which* answers exist. A converging
optimiser gathers its samples around a single optimum. On one real
700-evaluation study, only eight trials fell within 25% of the best loss, which
is far too few to say anything about degeneracy.

`ddfit` is built for that second question:

| | Single-best-fit tools | ddfit |
| --- | --- | --- |
| Goal | one optimum | every region that fits |
| Search | Bayesian optimisation | differential evolution with crowding |
| Separate answers | not tested | proved by a measured loss barrier |
| Past simulations | used once | cached, rescored, reused for mapping |
| Solver updates | fail at run time | checked before the run starts |

## Why differential evolution instead of Bayesian optimisation

**Much of the parameter box returns no curve at all, and those regions are
connected, not scattered.** In two real caches (about 3,000 trials each, 15 to
18 parameters), 15% to 23% of runs failed to converge. Failures cluster tightly:
93% and 91% of a trial's five nearest neighbours share its success or failure,
against 65% and 74% expected by chance, and a classifier predicts failure from
the coordinates alone with an AUC of 0.99. A Gaussian-process surrogate has no
way to represent "no value here" without inventing one. Differential evolution
needs no surrogate: a failed trial is simply rejected.

**Where curves do exist, the loss is rough in ways a smooth model does not
expect.** Between nearest-neighbour trials, the loss change per unit distance is
heavy-tailed, with sudden jumps between points that sit very close together.
How much this hurts a Gaussian process depends on the device. On one cache a
GP predicted the loss with a cross-validated R² of 0.54, against 0.96 for a
tree model. On the other it did as well as the trees (0.945 against 0.948).
Differential evolution makes no smoothness assumption, so it does not depend on
which kind of device it meets.

**Crowding keeps several answers alive.** In plain differential evolution, an
improved trial replaces its parent, so the population collapses onto whichever
optimum it finds first. With crowding, an accepted trial replaces its *nearest
neighbour* in parameter space instead. A good individual in one basin can never
be displaced by a better point in a distant basin.

**Local replacement also makes asynchronous evaluation correct.** Solver runs
take between 1 and 15 seconds. A generational loop would leave most workers
idle waiting for the slowest run. Under crowding each result is absorbed as
soon as it arrives, and no worker waits at a generation boundary.

**Bayesian optimisation is still available**, as a TuRBO-M backend
(`pip install "ddfit[turbo]"`). It includes one fix: a collapsed trust region
restarts far from the other regions, not at the global best, so it cannot
collapse into several searches of one basin.

## How it keeps the solver busy on useful work

Nearly all the time is spent inside the solver. So the savings come from
running fewer simulations, running them in parallel, and abandoning bad ones
early.

**One subprocess per run, no file copying.** SIMsalabim takes every parameter
on its command line, including ones inside layer files (`-l2.mu_n 1e-8`). So
each run is one call into a shared, pre-staged directory, with no per-run
folders and no rewritten parameter files.

**Two solver quirks that silently break parallel runs are handled.**
`autoTidy` rewrites the setup file mid-run, so it is forced off. `-varFile none`
is ignored by SimSS and creates a file named `none` that every worker writes
to. Output is suppressed with `outputRatio = 0` instead. Fixing the second
quirk raised the speed-up on 12 workers from 1.2x to 9.8x.

**Seeding starts from what already works.** The study's own default parameters
are evaluated first. Seeding then mixes quasi-random coverage with points drawn
around those defaults. The coverage gives a second region a chance to be found.
The points near the defaults give the population curves it can work with. Once
differential evolution takes over and breeds from working parents, failures
fell from about one in two to one in twenty-five.

**Slow runs are cut off.** A run that takes far longer than the median is
usually a parameter set the solver struggles to converge. Lowering the timeout
from 120 s to 30 s roughly quadrupled the evaluation rate. The discarded runs
are stored as failures, which is the right verdict for them.

**The best regions are polished separately.** The last part of the budget
refines each good, well-separated region against its own best point, not the
global one. It sharpens every answer without merging them.

## The cache, and why mapping depends on it

**Every simulation lands in one SQLite file per study.** Scalars sit in indexed
columns. The raw JV curves sit in compressed blobs that are only read on
demand. Reading the parameters and losses of 2,000 trials takes about 7 ms and
decompresses nothing. A single writer thread does all the inserts, and the
workers never touch the database.

**Retuning the loss costs arithmetic, not solver hours.** Each stored loss is
tagged with a hash of the loss settings that produced it. After a change,
`study.rescore()` recomputes every loss from the stored curves. In practice,
adding two loss terms made all 602 trials of a study stale, and rescoring them
took seconds with no new simulations. The cache is also tagged with the
parameter table, the data files and the solver binary, so stale results are
detected, not silently reused. An interrupted search resumes where it stopped.

**Mapping reuses the whole search history, failures included.** A search
history shows where the optimiser went. It is not a survey of the region it
ended in. So a separate mapping step, `study.map_region()`, runs between `fit`
and `basins`:

1. A cheap surrogate is trained on **every cached trial**, including failures,
   which mark where the model is invalid.
2. It proposes candidates across the whole near-optimal region, thinned so they
   spread out rather than pile up.
3. Those candidates are **simulated for real** and added to the cache. The
   surrogate only decides where to look.
4. `basins` then clusters the fitting trials (HDBSCAN) to *propose* groups.
5. Five points are simulated along the line between each pair of groups. Two
   groups count as separate basins only if the loss rises above the threshold
   between them. **No basin is reported without a measured barrier.**

Because every searched and mapped point stays in the cache, `basins` can be
re-run with a new threshold or new loss weights without repeating the search or
the mapping.

```python
from ddfit import Study

study = Study.load("study.toml")
print(study.doctor().render())
study.fit(budget=2000)
study.map_region()                                # survey the near-optimal region

report = study.basins()
print(report.describe())                          # regions, ranges, units
print(study.diagnose_terms(report).describe())    # real, or made by the weights?
print(study.curvature(report, 0).describe())      # which combinations are unconstrained?
```

## Surviving SIMsalabim updates

SIMsalabim releases often. Each release stamps a new version into every device
file, and the solver refuses to run on a mismatch. Without a check, a whole
night's search fails identically. `ddfit doctor` reads the solver version,
checks every file's stamp, and checks every parameter name against what the
binary accepts. `fit` refuses to start if any of these fail. `ddfit upgrade`
reports renamed parameters (for example `Bulk_tr -> N_t_bulk`), using the
rename history scraped from SIMsalabim's own updater.

## Install

```bash
pip install git+https://github.com/pakaLFZ/ddfit.git
pip install "ddfit[analyse] @ git+https://github.com/pakaLFZ/ddfit.git"   # UMAP terrain and SHAP sensitivity
pip install "ddfit[turbo] @ git+https://github.com/pakaLFZ/ddfit.git"     # Bayesian optimisation backend
```

For development, from a clone:

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

Requires Python 3.12 or newer and a SIMsalabim build. SIMsalabim is a separate
program. Point `study.toml` at your `SimSS` folder. All quantities use
SIMsalabim's own SI units (current density in A/m²), and no unit conversion
happens anywhere.

## A study

A study is two files next to your `data/` folder. `study.toml` holds the
settings. `params.csv` holds the parameter table, which you edit every round
and which opens in a spreadsheet:

```csv
key,file,param_name,default,min,max,log,derive_target,derive_expr,role,unit
G_ehp,BHJ,,6.4e25,3e25,2e27,true,,,fit,m^-3 s^-1
mu_n,BHJ,,5e-10,1e-10,3e-8,true,,,fixed,m^2/Vs
mu_ratio,BHJ,,12,5,150,false,mu_p,mu_n * mu_ratio,fit,
W_L,simulation_setup,,4.31,3.9,4.5,false,,,fit,eV
```

`role` is `fit` (searched), `fixed` (held and recorded) or `off` (left to the
device file). Measured quantities can be held from the command line
(`--fix mu_n=8.1e-10`) or stored once in a `[known]` section. `ddfit init`
writes both files from an existing SIMsalabim case folder.

## Reference

The [guide](docs/guide.md) is the reference for `params.csv`, `study.toml`,
the command line, the `Study` methods and the figures. Every command also
documents its options with `ddfit <command> --help`, and every method on
`Study` carries a docstring, so `help(study.fit)` works in a notebook.

## Status

JV fitting, caching and the basin analysis are complete and tested (134 tests).
Replaying stored parameter sets through the new simulation path reproduces the
earlier implementation's currents bit for bit. EQE is implemented as one
absolute simulation per wavelength, run in parallel, but has not yet been
validated against a measured spectrum.

## Acknowledgements

I am very grateful to Dr Nicola Gasparini, Marie Houot and the other members of
the Gasparini group at Imperial College London for their support while I built
this project.

`ddfit` is an independent project and is not affiliated with the SIMsalabim
developers. SIMsalabim is developed by the Koster group at the University of
Groningen and is distributed under the LGPL-3.0.

## Licence

[MIT](LICENSE)
