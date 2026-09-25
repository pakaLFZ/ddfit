"""Command line interface.

Every command here is a thin wrapper over :class:`ddfit.study.Study`, so
anything available from a terminal is available from a notebook and returns
data rather than text. The commands are ordered the way a study is actually
run: ``init``, ``doctor``, ``fit``, ``basins``, then ``upgrade``, ``cache``
and ``export`` as needed. The work behind each lives in
:mod:`ddfit.cli_handlers`.
"""

from __future__ import annotations

import argparse
import sys

from ddfit.cli_handlers import (
    DEFAULT_CONFIG,
    run_basins,
    run_cache,
    run_doctor,
    run_export,
    run_fit,
    run_init,
    run_params,
    run_upgrade,
)
from ddfit.config.loader import ConfigError
from ddfit.simulate.simss import SimssConfigError
from ddfit.store.store import StoreError


def main(argv: list[str] | None = None) -> int:
    """Run the command line interface.

    Parameters
    ----------
    argv
        Arguments, excluding the program name. Defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        Process exit status: 0 on success, 1 on a handled error, 2 on misuse.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "handler", None):
        parser.print_help()
        return 2

    try:
        return args.handler(args)
    except (ConfigError, FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"ddfit: {exc}", file=sys.stderr)
        return 1
    except SimssConfigError as exc:
        # The solver refused the whole configuration rather than one trial.
        # It already explained itself; repeating the exit code adds nothing.
        print(f"ddfit: {exc}", file=sys.stderr)
        return 1
    except KeyError as exc:
        # Raised by the parameter lookup behind --fix, --free and --known,
        # where the message already names the closest matches.
        print(f"ddfit: {exc.args[0] if exc.args else exc}", file=sys.stderr)
        return 1
    except StoreError as exc:
        print(f"ddfit: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nddfit: interrupted", file=sys.stderr)
        return 1


def _build_parser() -> argparse.ArgumentParser:
    """Assemble the argument parser and its subcommands."""
    parser = argparse.ArgumentParser(
        prog="ddfit",
        description=(
            "Fit drift-diffusion device models to JV data, and find the "
            "distinct parameter combinations that fit equally well."
        ),
    )
    subparsers = parser.add_subparsers(dest="command")

    _add_init(subparsers)
    _add_doctor(subparsers)
    _add_params(subparsers)
    _add_fit(subparsers)
    _add_basins(subparsers)
    _add_upgrade(subparsers)
    _add_cache(subparsers)
    _add_export(subparsers)
    return parser


def _config_argument(parser: argparse.ArgumentParser) -> None:
    """Add the shared study-configuration argument."""
    parser.add_argument(
        "config",
        nargs="?",
        default=DEFAULT_CONFIG,
        help="path to study.toml, or a directory containing it",
    )
    parser.add_argument(
        "--store", help="cache file to use instead of the one in study.toml"
    )


def _hold_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the flags that decide what is fitted and what is assumed."""
    parser.add_argument(
        "--fix",
        action="append",
        metavar="NAME[=VALUE]",
        help=(
            "hold a parameter constant, e.g. --fix mu_n=8.1e-10. Without a "
            "value it is held at the default in params.csv. Repeatable."
        ),
    )
    parser.add_argument(
        "--free",
        action="append",
        metavar="NAME",
        help="search over a parameter that params.csv holds constant. Repeatable.",
    )
    parser.add_argument(
        "--known",
        action="append",
        metavar="GROUP",
        help=(
            "hold a named [known.GROUP] set from study.toml, so measured "
            "values are written down once instead of retyped. Repeatable; "
            "see 'ddfit params --known-list'."
        ),
    )


def _add_init(subparsers) -> None:
    """Register the ``init`` command."""
    parser = subparsers.add_parser(
        "init", help="create study.toml and params.csv for an existing case folder"
    )
    parser.add_argument("--data-dir", required=True, help="folder with the .txt files")
    parser.add_argument("--simss-dir", required=True, help="folder with simss.exe")
    parser.add_argument("--target", default=".", help="where to write the study")
    parser.add_argument("--name", default="", help="study name")
    parser.add_argument("--jv", action="append", help="experimental JV csv (repeatable)")
    parser.add_argument("--force", action="store_true", help="overwrite existing files")
    parser.set_defaults(handler=run_init)


def _add_doctor(subparsers) -> None:
    """Register the ``doctor`` command."""
    parser = subparsers.add_parser(
        "doctor", help="check a study is ready before spending hours on it"
    )
    _config_argument(parser)
    _hold_arguments(parser)
    parser.add_argument(
        "--no-simulate", action="store_true", help="skip the test simulation"
    )
    parser.set_defaults(handler=run_doctor)


def _add_params(subparsers) -> None:
    """Register the ``params`` command."""
    parser = subparsers.add_parser(
        "params", help="show what is fitted and what is held constant"
    )
    _config_argument(parser)
    _hold_arguments(parser)
    parser.add_argument(
        "--known-list",
        action="store_true",
        help="also list the measured values recorded in study.toml",
    )
    parser.add_argument("--out", help="also write the tables as CSV to this directory")
    parser.set_defaults(handler=run_params)


def _add_fit(subparsers) -> None:
    """Register the ``fit`` command."""
    parser = subparsers.add_parser("fit", help="search for parameters that fit the data")
    _config_argument(parser)
    _hold_arguments(parser)
    parser.add_argument("--budget", type=int, help="total evaluations")
    parser.add_argument("--method", help="de_niching, sobol or turbo")
    parser.add_argument("--seed-points", type=int, dest="n_seed", help="seeding points")
    parser.add_argument(
        "--polish-points",
        type=int,
        dest="n_polish",
        help="evaluations reserved for local refinement of the best regions",
    )
    parser.add_argument("--parallel", type=int, help="worker processes")
    parser.add_argument("--seed", type=int, help="random seed")
    parser.set_defaults(handler=run_fit)


def _add_basins(subparsers) -> None:
    """Register the ``basins`` command."""
    parser = subparsers.add_parser(
        "basins", help="find the distinct parameter combinations that fit"
    )
    _config_argument(parser)
    _hold_arguments(parser)
    parser.add_argument("--threshold", type=float, help="loss level for near-optimal")
    parser.add_argument("--min-cluster-size", type=int, help="smallest candidate region")
    parser.add_argument("--barrier-points", type=int, help="simulations per pair")
    parser.add_argument("--parallel", type=int, help="worker processes")
    parser.add_argument(
        "--no-confirm",
        action="store_true",
        help="skip barrier confirmation and report raw clusters (proposals only)",
    )
    parser.add_argument("--out", help="directory for basins.csv and barriers.csv")
    parser.set_defaults(handler=run_basins)


def _add_upgrade(subparsers) -> None:
    """Register the ``upgrade`` command."""
    parser = subparsers.add_parser(
        "upgrade", help="check a study against its SIMsalabim build after an update"
    )
    _config_argument(parser)
    _hold_arguments(parser)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="rewrite params.csv with the new parameter names",
    )
    parser.set_defaults(handler=run_upgrade)


def _add_cache(subparsers) -> None:
    """Register the ``cache`` command and its actions."""
    parser = subparsers.add_parser("cache", help="inspect and maintain the trial store")
    parser.add_argument(
        "action", choices=("stats", "verify", "gc", "compact"), help="what to do"
    )
    _config_argument(parser)
    _hold_arguments(parser)
    parser.add_argument("--max-loss", type=float, help="gc: drop curves above this loss")
    parser.add_argument(
        "--drop-failed", action="store_true", help="gc: also remove failed trials"
    )
    parser.add_argument("--apply", action="store_true", help="gc: perform the deletion")
    parser.set_defaults(handler=run_cache)


def _add_export(subparsers) -> None:
    """Register the ``export`` command."""
    parser = subparsers.add_parser("export", help="write results to CSV")
    parser.add_argument("what", choices=("trials", "curves", "units"))
    _config_argument(parser)
    _hold_arguments(parser)
    parser.add_argument("--out", required=True, help="destination file")
    parser.add_argument("--key", help="curves: which trial to export")
    parser.add_argument("--max-loss", type=float, help="trials: upper bound on loss")
    parser.add_argument("--limit", type=int, help="trials: row limit")
    parser.set_defaults(handler=run_export)


if __name__ == "__main__":
    raise SystemExit(main())
