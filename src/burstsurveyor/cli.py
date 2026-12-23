"""Command-line entry point. Successful commands emit a JSON document to stdout."""

import argparse
import json
from pathlib import Path
import sys


def _workers(value):
    from ._dispatch import worker_setting

    try:
        return worker_setting(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def _parser():
    parser = argparse.ArgumentParser(
        prog="burstsurveyor",
        description="Automated fitting of radio bursts and folded pulsar profiles.",
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    fit = sub.add_parser("fit", help="fit one NPZ file or a directory and export the reconstructions")
    fit.add_argument("inputs", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument('--mode', choices=('bounded', 'scintillation', 'combined', 'pulsar'), default='bounded',
                     help='bounded is the default; pulsar fits folded profiles with period metadata')
    fit.add_argument(
        "--resume",
        action="store_true",
        help="continue the original run using identical inputs",
    )
    fit.add_argument("--workers", type=_workers, default="auto", metavar="auto|N",
                     help="worker limit (default: auto)")
    fit.add_argument(
        "--exporter", choices=("internal", "fitburst"),
        help="use the internal model for bounded fits (default), or the pinned FitBurst renderer",
    )
    verify = sub.add_parser("verify", help="check saved fits and hashes")
    verify.add_argument("output", type=Path)
    example = sub.add_parser("example", help="write a synthetic test input")
    example.add_argument("destination", type=Path)
    inspect = sub.add_parser("inspect", help="read the input grid")
    inspect.add_argument("source", type=Path)
    review = sub.add_parser("review", help="list flagged fits and optional unflagged controls")
    review.add_argument("run", type=Path)
    review.add_argument(
        "--sample-clean",
        type=int,
        default=0,
        metavar="N",
        help="also include N unflagged controls",
    )
    plot = sub.add_parser("plot", help="plot a fitted event and its residuals")
    plot.add_argument("--out", required=True, type=Path)
    diag = sub.add_parser("diagnose", help="compute diagnostics for a fitted event")
    for command in (plot, diag):
        command.add_argument("run", type=Path)
        command.add_argument("--event", required=True, dest="event_id")
        command.add_argument("--input", required=True, type=Path)
    doctor = sub.add_parser("doctor", help="check the numerical runtime for an exporter")
    doctor.add_argument("--exporter", choices=("internal", "fitburst"), default="internal")
    schema = sub.add_parser("schema", help="show the results JSON schema")
    schema.add_argument("kind", choices=("results",))
    return parser


def _brief(summary, folder):
    return dict(
        output=str(folder.resolve()),
        inputs=summary["inputs"],
        exported=summary["exported"],
        statuses=summary["statuses"],
        results=str((folder / "results.json").resolve()),
    )


def _run(args):
    if args.command == "schema":
        from importlib.resources import files

        path = files("burstsurveyor").joinpath("data", args.kind + ".schema.json")
        return json.loads(path.read_text(encoding="utf-8"))
    if args.command == "doctor":
        from importlib.metadata import version
        from ._upstream import verified_sources

        packages = ["numpy", "scipy", "psutil", "threadpoolctl"]
        if args.exporter == "fitburst":
            verified_sources()
            from fitburst.analysis.model import SpectrumModeler
            renderer = SpectrumModeler.__name__
            packages.append("fitburst")
        else:
            from .science.model import pulse
            renderer = pulse.__name__

        return dict(
            product="burst surveyor",
            python=sys.version.split()[0],
            exporter=args.exporter,
            renderer=renderer,
            packages={
                n: version(n)
                for n in packages
            },
        )
    if args.command == "example":
        from .example import create_example

        return dict(synthetic_input=str(create_example(args.destination).resolve()))
    if args.command == "inspect":
        from .science import inspect_npz

        return inspect_npz(args.source)
    if args.command == "fit":
        from .batch import fit

        summary = fit(
            args.inputs, args.output, workers=args.workers, resume=args.resume,
            mode=args.mode, exporter=args.exporter,
        )
        return _brief(summary, args.output)
    if args.command == "verify":
        from .batch import verify

        return _brief(verify(args.output), args.output)
    if args.command == "review":
        from .review import queue

        return dict(
            schema_version=1, events=queue(args.run, sample_clean=args.sample_clean)
        )
    if args.command == "plot":
        from .review import plot_event

        return dict(
            plot=str(
                plot_event(args.run, args.event_id, args.input, args.out).resolve()
            )
        )
    if args.command == "diagnose":
        from .diagnostics import diagnose

        return diagnose(args.run, args.event_id, args.input)
    raise ValueError(f"Unknown command: {args.command}")


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        result = _run(args)
        print(json.dumps(result, allow_nan=False, ensure_ascii=True))
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        print(f"burstsurveyor: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
