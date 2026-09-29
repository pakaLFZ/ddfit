# ddfit guide

The [README](../README.md) says what ddfit is for and why it works the way it
does. This guide says how to use it. The first half is a tutorial that takes one
measured JV curve from a folder of SIMsalabim files to a fitted device and an
honest account of what the fit can and cannot tell you. The second half is a
reference for the two input files, the command line and the `Study` object.

Every quantity is in SIMsalabim's own SI units. Current density is in A/m², the
unit of both the measurement files and the solver output, and nothing in the
package converts it.

## Tutorial

### 1. Install

**ddfit needs Python 3.12 or newer and a SIMsalabim build of its own.**
SIMsalabim is a separate program[^simsalabim]; ddfit only drives its `simss`
solver. Install the package with the `analyse` extra if you want the
sensitivity maps and the UMAP layout.

```bash
pip install "ddfit[analyse] @ git+https://github.com/pakaLFZ/ddfit.git"
```

### 2. Describe the study

**A study is two files placed next to an existing SIMsalabim case.** The case is
the usual `data/` folder holding `simulation_setup.txt`, the layer files and the
measured curve, plus a `SimSS` folder holding `simss.exe`. `ddfit init` reads
the case and writes the two study files, listing every parameter it finds with
its current value, its unit and a starting range.

```bash
ddfit init --data-dir data --simss-dir SIMsalabim/SimSS --jv data/1.0-sun.csv
```

**`params.csv` says what to search, and you will edit it every round.** Each
row is one parameter. The `role` column is the one you change most: `fit`
searches the parameter between `min` and `max`, `fixed` holds it at `default`
and still sends it to the solver, and `off` leaves it to the device file.
Delete the rows you do not care about, or set them to `off`.

```csv
key,file,param_name,default,min,max,log,derive_target,derive_expr,role,unit
G_ehp,BHJ,,2.8e26,3e25,2e27,true,,,fit,m^-3 s^-1
mu_n,BHJ,,2.4e-7,1e-9,3e-7,true,,,fit,m^2/Vs
mu_ratio,BHJ,,43,5,150,false,mu_p,mu_n * mu_ratio,fit,
W_L,simulation_setup,,4.10,3.9,4.5,false,,,fit,eV
W_R,simulation_setup,,4.70,4.5,5.3,false,,,fit,eV
```

**A derived row searches one quantity and writes another.** The `mu_ratio` row
above is never sent to the solver itself. Instead `mu_p` is written, computed
as `mu_n * mu_ratio`. Searching a ratio rather than two independent mobilities
keeps the search inside the physically sensible part of the box.

**`study.toml` holds everything that is set once.** The paths to the case, the
voltage window, the measured curves, the loss weights and the search budget
all live here. The window is the part to think about. `v_min` and `v_max` are
the voltages that are fitted: measured points outside them are dropped and
nothing outside them is scored. `sim_v_min` and `sim_v_max` widen the sweep the
solver runs without widening what is judged.

```toml
[paths]
data_dir = "data"
simss_dir = "SIMsalabim/SimSS"

[jv]
v_min = -4.0          # fitted window
v_max = 1.0
v_step = 0.05
sim_v_min = -4.0      # swept window
sim_v_max = 2.0

[[jv.data]]
file = "data/1.0-sun.csv"
label = "1.0 sun"

[optimise]
budget = 1000
n_seed = 200
n_polish = 600
n_parallel = 8
```

**Fit only the range the model is expected to explain.** A drift diffusion
model asked to reproduce a region it cannot will give up the region it can. On
the example device the measured current above 1.2 V rises faster than the
model produces anywhere in the box, and leaving that region in the window made
the optimiser flatten the whole forward branch. Stopping the fitted window at
1 V, and saying so in `study.toml`, is better than keeping the region and
quietly reweighting the loss until it stops mattering.

### 3. Check it before spending hours on it

**`doctor` catches the mistakes that would otherwise fail every evaluation of
a long search in the same way.** It checks that the solver answers, that every
device file carries the solver's own version stamp, that every parameter name
is one the solver accepts, and how many measured points fall inside the
window. It then runs one simulation at the defaults and reports the time and the loss.

```python
from ddfit import Study

study = Study.load("study.toml")
print(study.doctor().render())
```

**Set the timeout from the time `doctor` reports.** A run that takes far
longer than the median is in a region the solver cannot converge in, and it
holds a worker for the whole time. A few multiples of the reported time is a
good `sim.timeout_s`.

### 4. Search

**`fit` seeds the box, searches it, then refines the best regions, writing
every result to the cache as it arrives.** Seeding tries the defaults first,
then mixes Sobol quasi random coverage[^sobol] with points near the defaults.
The search is differential evolution[^de] with crowding[^crowding], so an
improved trial replaces its nearest neighbour rather than its parent, and
several separate answers survive instead of one. The last `n_polish`
evaluations refine each good region against its own best point.

```python
study.fit()                  # the budget in study.toml
study.fit(budget=500)        # or any argument, for this call only
```

**A search can be stopped and started again freely.** Every simulation is in
the cache, so a second call adds to it rather than starting over. On Windows,
a script that calls `fit` must do so inside `if __name__ == "__main__":`,
because each worker process imports the script again. A notebook needs no such
guard.

### 5. Look at the fit

**Every lookup defaults to the best trial, so the usual questions need no
trial key.**

```python
study.plot_fit()             # the best curve over the measurement
study.parameter_table()      # its parameters, with units
study.best(5)                # the five lowest losses, as a table
study.curves()               # the best trial's full SIMsalabim output
```

**Judge the fit by eye as well as by its loss.** The loss is a weighted sum of
shape terms, and it can improve while the curve gets worse, for example when a
weight rewards a feature at the expense of one you care about more. If a
feature matters, such as an S kink near open circuit, raise its weight in
`[jv.weights]` and check the figure again.

### 6. Ask which parameter sets fit

**One JV curve usually admits several quite different answers, and `basins`
finds them.** Run `map_region` first. A search history shows where the
optimiser went, not what the region it ended in looks like, so `map_region`
trains a cheap surrogate on every cached trial, proposes well spread
candidates across the near optimal region and simulates them for real.

```python
study.map_region()
report = study.basins()
print(report.describe())
report.to_frame()            # one row per region
```

**No region is reported without a measured barrier.** `basins` clusters the
trials under the threshold with HDBSCAN[^hdbscan] to propose regions, then
simulates points along the line between each pair. Two proposals count as
separate only if the loss rises above the threshold between them. This
propose and confirm rule is the package's own construction; it exists so that
a gap in the sampling is never published as a second answer.

**Two further checks say what kind of ambiguity it is.** `diagnose_terms` asks
whether the regions fit the data in the same way. If they do, the ambiguity is
in the physics and no reweighting will remove it. `curvature` fits a quadratic
to the trials inside one region and returns the flattest directions of the
loss, which name the parameter combinations the data leaves free.

```python
print(study.diagnose_terms(report).describe())
print(study.curvature(report, 0).describe())
```

### 7. Ask what the measurement can speak about

**`sensitivity` measures, bias by bias, which parameters the simulated current
responds to.** It reads the cached trials and simulates nothing. Two measures
are returned on purpose. SHAP values[^shap] of a gradient boosted surrogate
see effects that change sign or appear only in combination. A Pearson
correlation assumes a monotone effect and depends on no model at all. Where
the two agree, the reading does not rest on the surrogate.

```python
from ddfit import figures

report = study.sensitivity()
print(report.describe())                 # ranked, with the bias each peaks at
figures.sensitivity_heatmap(report)
figures.pearson_heatmap(report)
```

**A parameter the current ignores everywhere cannot be fitted, however long
the search runs.** Report a range for it rather than a value. On the example
device the six interface parameters together carried about four per cent of
the influence, while the work function of the right contact mattered almost
only between 0.2 V and 0.7 V, which is exactly where the S kink sits.

**`terrain` draws every cached trial as a loss surface.** The default layout
is t SNE[^tsne], which spreads the trials evenly across the frame;
`method="umap"` uses UMAP[^umap] instead. The best trial of each distinct
region is marked in red, and `region_leaders` lists those trials with their
parameters. The layout is for looking at, not for concluding from: a neighbour
embedding can join separate regions and split one region, so whether two
pockets are separate answers is settled only by `basins`.

```python
study.terrain()
study.region_leaders(3)
```

### 8. Tell the fit what is already known

**A quantity measured by other means should be held, not searched.** `fix`
returns a new study with its own cache, so the free and the constrained
answers can be compared side by side. The held value is still sent to the
solver and recorded with every trial, so a constrained result can never be
mistaken for a free one.

```python
known = study.fix(mu_n=8.1e-10)          # hold at a value
known = study.fix("W_L")                 # hold at the params.csv default
known.fixed()                            # what was assumed, with units
known.fit(budget=400)
```

**Values used in every run belong in `study.toml`.** A plain key under
`[known]` applies to every run. A named group applies only when asked for, so
two sets of assumptions can be compared without editing anything. Plain keys
must come before any named group, or TOML files them inside it.

```toml
[known]
R_series = 2.5e-4

[known.sclc]
mu_n = 8.1e-10
mu_ratio = 30
```

```python
study.known("sclc").fit(budget=400)
```

### 9. After changing the loss

**Changing a loss weight costs arithmetic, not solver hours.** Every stored
loss is tagged with a hash of the settings that produced it. After editing
`[jv.weights]` or `[jv.options]`, `rescore` recomputes every stale loss from
the stored curves.

```python
study.rescore()
```

### 10. After a SIMsalabim update

**A new SIMsalabim release restamps every device file, and the solver refuses
files stamped for another version.** `upgrade` reports what the update broke
and what renamed parameters are now called, using the rename history scraped
from SIMsalabim's own updater. Migrate the device files with that updater, not
by editing the version stamp by hand: a hand edited stamp hides the mismatch
without fixing it.

```bash
ddfit upgrade
ddfit upgrade --apply        # rewrite params.csv with the new names
```

## Reference

### params.csv

| column | meaning |
| --- | --- |
| `key` | Unique name in the search and in every result table. |
| `file` | `simulation_setup`, or the stem of a layer file such as `BHJ`. Layer stems become the solver's `-lN.` prefix. |
| `param_name` | SIMsalabim's name for it. Blank means the same as `key`. |
| `default` | Held value for `fixed`; the centre seeding clusters around for `fit`. |
| `min`, `max` | Search bounds, in physical units. |
| `log` | `true` searches on a base 10 logarithmic scale. |
| `derive_target` | When set, this name is written instead of the row's own. |
| `derive_expr` | Expression over other keys that gives the value written. |
| `role` | `fit`, `fixed` or `off`. |
| `unit` | Optional. Blank reads it from the device file's own comment. |

### study.toml

| section | keys, with defaults |
| --- | --- |
| `[study]` | `name` (folder name), `params = "params.csv"`, `store = ".ddfit/trials.db"`, `output_dir = "output"` |
| `[paths]` | `data_dir`, `simss_dir`, `nk_data_dir = "SIMsalabim/Data"`, `work_dir = ".ddfit/run"` |
| `[sim]` | `timeout_s = 120`, `var_file = "none"` |
| `[jv]` | `v_min`, `v_max`, `v_step = 0.05`, `sim_v_min`, `sim_v_max` |
| `[[jv.data]]` | `file`, `weight = 1.0`, `label`; one table per measured curve |
| `[jv.weights]` | Weight of each loss term; see below. |
| `[jv.options]` | Scalar settings of the loss; see below. |
| `[optimise]` | `method = "de_niching"`, `budget = 1000`, `n_seed = 100`, `n_polish = 0`, `n_parallel = 8`, `seed` |
| `[analyse]` | `threshold_factor = 1.25`, `min_candidates = 30`, `min_cluster_size = 20`, `barrier_points = 5`, `resimulate = 200` |
| `[known]` | Held values; see step 8. |
| `[eqe]` | `enabled = false`. EQE fitting is implemented but not yet validated against a measured spectrum. |

**The loss is a weighted sum of named terms.** `reverse_coverage` and
`forward_coverage` penalise a sweep that does not reach the measured voltages.
`reverse_curve_fit`, `reverse_current_too_small` and
`reverse_current_too_large` score the reverse branch, and `forward_curve_fit`
the forward branch. `gradient_shape` compares slopes, `anchor_point_fit`
compares the current at the voltages listed in `reverse_anchor_voltages` and
`forward_anchor_voltages`, `s_shape_match` compares the depth and position of
an S kink, and `forward_curvature` compares where the forward curve bends.

**`transform_current_scale` is the option most worth setting.** The forward
terms compare `asinh(J / scale)`, which is linear far above the scale and
logarithmic far below it. Set it below the smallest measured current you want
fitted, so an error near open circuit is measured relative to the current
there rather than against the reverse plateau.

### Command line

Every command except `init` takes the study folder or `study.toml` as its
last argument, and `--fix`, `--free`, `--known` and `--store` to constrain it for that run.
`ddfit <command> --help` lists the rest.

| command | what it does |
| --- | --- |
| `init` | Write `study.toml` and `params.csv` for an existing case. |
| `doctor` | Run the checks of step 3. `--no-simulate` skips the test run. |
| `params` | Show what is fitted and what is held. |
| `fit` | Search. `--budget`, `--method`, `--parallel`, `--seed`. |
| `basins` | Find and confirm the regions that fit. `--out` writes CSV. |
| `upgrade` | Check the study against its solver build. `--apply` renames. |
| `cache` | `stats`, `verify`, `gc` or `compact` the trial store. |
| `export` | Write `trials`, one trial's `curves`, or the `units` to CSV. |

### The Study object

Every argument left as None takes its value from `study.toml`, and every
method that takes a trial `key` uses the best trial when it is left out.

| group | methods |
| --- | --- |
| Open and check | `Study.load`, `doctor`, `cache_status`, `upgrade`, `solver_version`, `window`, `units` |
| Assumptions | `fix`, `free`, `known`, `reconstrain`, `fitted`, `fixed`, `describe_parameters`, `describe_known` |
| Search | `fit`, `simulate_points`, `default_point`, `rescore` |
| Analysis | `map_region`, `basins`, `diagnose_terms`, `curvature`, `sensitivity` |
| Results | `trials`, `best`, `best_loss`, `curves`, `parameters_of`, `parameter_table`, `experiment`, `region_leaders`, `export_trials` |
| Figures | `plot_fit`, `landscape`, `terrain` |

Each method's docstring lists its arguments and what it returns, so
`help(study.fit)` answers most questions without this page.

### Figures

`ddfit.figures` holds the standard figures, each returning `(figure, axes)` and
each accepting `axes=` to draw into an existing plot.

| figure | shows |
| --- | --- |
| `overlay`, `residuals` | Simulated curves against the measurement, and their difference. |
| `convergence` | The running best loss of a search. |
| `parameter_ranges` | The range of each parameter inside each confirmed region. |
| `barrier_profile` | The loss along the line between two regions. |
| `cache_landscape`, `region_extent` | Every trial on a linear projection, and how much of each range fits. |
| `terrain_landscape` | Every trial on a neighbour embedding, as a loss surface. |
| `sensitivity_heatmap`, `pearson_heatmap`, `importance_bar` | Parameter influence by bias, and in total. |

`figures.save(figure, path)` writes one to disk, creating the folder.

[^simsalabim]: Koster, L. Jan Anton, et al. SIMsalabim. Koster group, University of Groningen, <https://github.com/kostergroup/SIMsalabim>.
[^sobol]: Sobol, Ilya M. "On the Distribution of Points in a Cube and the Approximate Evaluation of Integrals." *USSR Computational Mathematics and Mathematical Physics*, vol. 7, no. 4, 1967, pp. 86 to 112, <https://doi.org/10.1016/0041-5553(67)90144-9>.
[^de]: Storn, Rainer, and Kenneth Price. "Differential Evolution: A Simple and Efficient Heuristic for Global Optimization over Continuous Spaces." *Journal of Global Optimization*, vol. 11, 1997, pp. 341 to 359, <https://doi.org/10.1023/A:1008202821328>.
[^crowding]: Thomsen, René. "Multimodal Optimization Using Crowding Based Differential Evolution." *Proceedings of the 2004 Congress on Evolutionary Computation*, IEEE, 2004, <https://doi.org/10.1109/CEC.2004.1331141>.
[^hdbscan]: Campello, Ricardo J. G. B., Davoud Moulavi, and Joerg Sander. "Density Based Clustering Based on Hierarchical Density Estimates." *Advances in Knowledge Discovery and Data Mining*, Springer, 2013, <https://doi.org/10.1007/978-3-642-37456-2_14>.
[^shap]: Lundberg, Scott M., and Su In Lee. "A Unified Approach to Interpreting Model Predictions." *Advances in Neural Information Processing Systems* 30, 2017, <https://arxiv.org/abs/1705.07874>.
[^tsne]: van der Maaten, Laurens, and Geoffrey Hinton. "Visualizing Data using t SNE." *Journal of Machine Learning Research*, vol. 9, 2008, pp. 2579 to 2605, <https://jmlr.org/papers/v9/vandermaaten08a.html>.
[^umap]: McInnes, Leland, John Healy, and James Melville. "UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction." 2018, <https://arxiv.org/abs/1802.03426>.
