"""What each command actually does.

Split from the parser so that the list of commands and the work behind them
can each be read on their own. Every handler takes parsed arguments and
returns a process exit status; none of them contain logic that is not also
reachable from :class:`ddfit.study.Study`.
"""

from __future__ import annotations

from pathlib import Path

from ddfit.config.scaffold import scaffold
from ddfit.store import maintenance
from ddfit.store.export import write_csv
from ddfit.study import Study

DEFAULT_CONFIG = "study.toml"


def open_study(args) -> Study:
    """Open the study named on the command line, applying what it was told.

    ``--known`` is resolved before ``--fix`` so that an explicit value on the
    command line wins over a recorded one, which is the order a person would
    expect when overriding a stored assumption for one run.
    """
    study = Study.load(
        args.config,
        store=getattr(args, "store", None),
        fix=getattr(args, "fix", None),
        free=getattr(args, "free", None),
        known=getattr(args, "known", None),
    )
    if study.store_path != study.config.store_path and not getattr(args, "store", None):
        # The cache was derived from the fitted parameters rather than taken
        # from the configuration, so say which file the run will use.
        print(f"using cache {study.store_path}")
    return study


def run_init(args) -> int:
    """Scaffold a new study."""
    written = scaffold(
        target=args.target,
        data_dir=args.data_dir,
        simss_dir=args.simss_dir,
        jv_files=args.jv,
        name=args.name,
        force=args.force,
    )
    for path in written:
        print(f"wrote {path}")
    print("\nnext: edit params.csv to choose what to fit, then run 'ddfit doctor'")
    return 0


def run_params(args) -> int:
    """Show what the study fits, holds constant and already knows."""
    with open_study(args) as study:
        print(study.describe_parameters())
        if args.known_list:
            print()
            print(study.describe_known())
        if args.out:
            out = Path(args.out)
            write_csv(study.fitted(), out / "fitted_parameters.csv")
            write_csv(study.fixed(), out / "fixed_parameters.csv")
            print(f"\nwrote {out / 'fitted_parameters.csv'}")
            print(f"wrote {out / 'fixed_parameters.csv'}")
    return 0


def run_doctor(args) -> int:
    """Run the pre-flight checks."""
    with open_study(args) as study:
        report = study.doctor(simulate=not args.no_simulate)
        print(report.render())
        print()
        print(
            f"  estimated time for {study.config.opt.budget} evaluations on "
            f"{study.config.opt.n_parallel} workers: "
            f"{report.estimate(study.config.opt.budget, study.config.opt.n_parallel)}"
        )
        status = study.cache_status()
        if status["signature_changes"]:
            print(
                f"  cached trials predate changes to: "
                f"{', '.join(status['signature_changes'])}"
            )
        return 0 if report.ok else 1


def run_upgrade(args) -> int:
    """Check a study against its solver build, and optionally repair it."""
    with open_study(args) as study:
        report = study.upgrade()
        print(report.describe(offer_apply=not args.apply))

        if not args.apply:
            return 0 if report.ok else 1
        if not report.changes:
            print("\nnothing to rewrite in params.csv")
            return 0 if report.ok else 1

        from ddfit import upgrade as upgrade_module

        edits = upgrade_module.apply(study.config, report)
        print()
        for edit in edits:
            print(f"  {edit}")
        print(f"\nwrote {study.config.params_path}")
        if report.stale_files:
            print(
                "the device files are still stamped for another version; "
                "migrate them with SIMsalabim's Tools/Updater"
            )
            return 1
    return 0


def run_fit(args) -> int:
    """Run a search."""
    with open_study(args) as study:
        progress = study.fit(
            budget=args.budget,
            method=args.method,
            n_seed=args.n_seed,
            n_polish=args.n_polish,
            n_parallel=args.parallel,
            seed=args.seed,
        )
        report = progress.failure_report()
        if report:
            print(report)
        best = study.best(1)
        if not best.empty:
            print("\nbest fit so far:")
            print_parameters(study, best.iloc[0])
    return 0


def run_basins(args) -> int:
    """Find and report the distinct parameter regions."""
    with open_study(args) as study:
        report = study.basins(
            threshold=args.threshold,
            min_cluster_size=args.min_cluster_size,
            barrier_points=args.barrier_points,
            n_parallel=args.parallel,
            confirm_barriers=not args.no_confirm,
        )
        if args.no_confirm:
            print(
                "warning: barrier confirmation skipped; these are clustering "
                "proposals, not confirmed basins\n"
            )
        print(report.describe())

        out = Path(args.out) if args.out else study.config.output_dir
        write_csv(report.to_frame(), out / "basins.csv")
        write_csv(report.units_frame(), out / "basin_units.csv")
        if report.barriers:
            write_csv(report.barrier_frame(), out / "barriers.csv")
        if report.fixed:
            write_csv(report.fixed_frame(), out / "fixed_parameters.csv")
        print(f"\nwrote {out / 'basins.csv'}")
    return 0


def run_cache(args) -> int:
    """Inspect or maintain the store."""
    with open_study(args) as study:
        if args.action == "stats":
            print(maintenance.describe(study.store))
        elif args.action == "verify":
            status = study.cache_status()
            print("store is consistent" if status["ok"] else "store has issues:")
            for problem in status["problems"]:
                print(f"  problem: {problem}")
            for change in status["signature_changes"]:
                print(f"  changed since trials were cached: {change}")
            return 0 if status["ok"] else 1
        elif args.action == "gc":
            result = maintenance.gc(
                study.store,
                max_loss=args.max_loss,
                drop_failed=args.drop_failed,
                dry_run=not args.apply,
            )
            verb = "would remove" if result["dry_run"] else "removed"
            print(
                f"{verb} curves for {result['curves_removed']} trial(s), "
                f"{result['bytes_freed'] / 1e6:.1f} MB, and "
                f"{result['trials_removed']} failed trial(s)"
            )
            if result["dry_run"]:
                print("pass --apply to perform the deletion")
        else:
            result = maintenance.compact(study.store)
            print(
                f"compacted {result['before_bytes'] / 1e6:.1f} MB -> "
                f"{result['after_bytes'] / 1e6:.1f} MB"
            )
    return 0


def run_export(args) -> int:
    """Write results to CSV."""
    with open_study(args) as study:
        if args.what == "trials":
            path = study.export_trials(
                args.out, max_loss=args.max_loss, limit=args.limit
            )
        elif args.what == "units":
            import pandas as pd

            table = study.units.as_dict()
            path = write_csv(
                pd.DataFrame(
                    {"quantity": sorted(table), "unit": [table[k] for k in sorted(table)]}
                ),
                args.out,
            )
        else:
            if not args.key:
                raise ValueError("export curves needs --key")
            path = write_csv(study.curves(args.key), args.out)
        print(f"wrote {path}")
    return 0


def print_parameters(study: Study, row) -> None:
    """Print one trial's parameters with their units.

    Held parameters are listed too. A best-fit table showing only what moved
    invites the reader to assume everything else was free to move.
    """
    print(f"  loss {row['loss']:.6g}   trial {row['key'][:16]}")
    for name in study.space.names:
        if name in row:
            print(f"    {name:28s} {study.units.format(name, row[name])}")
    for spec in study.config.fixed_params:
        value = study.units.format(spec.key, spec.default)
        print(f"    {spec.key:28s} {value}  (held constant)")
