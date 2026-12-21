"""Command line interface.

    pwsrisk evaluate --states TX LA OK AR
    pwsrisk explain TX1230001 --states TX LA OK AR
    pwsrisk rank --states TX --top 20
"""

from __future__ import annotations

import argparse
import json

from . import data, features, model

DEFAULT_STATES = ["TX", "LA", "OK", "AR", "NM", "MS", "PA", "NC"]


def _fit(states, cache):
    systems = data.load(states, cache)
    X, y, info = features.build(systems)
    return X, y, info, model.make_transparent().fit(X, y)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pwsrisk", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", default="data", help="folder for downloaded ECHO records")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (("evaluate", "leave-one-state-out evaluation"),
                       ("explain", "explain one system's score"),
                       ("rank", "list the highest-risk systems")):
        cmd = sub.add_parser(name, help=text)
        cmd.add_argument("--states", nargs="+", default=DEFAULT_STATES)
        if name == "explain":
            cmd.add_argument("pwsid")
        if name == "rank":
            cmd.add_argument("--top", type=int, default=20)

    args = parser.parse_args(argv)
    X, y, info, fitted = _fit(args.states, args.cache)
    if args.command == "evaluate":
        result = model.evaluate_by_state(X, y, info["state"])
        result.pop("scores")
        print(json.dumps(result, indent=2))
    elif args.command == "explain":
        rows = info.index[info["pwsid"] == args.pwsid.upper()]
        if len(rows) == 0:
            raise SystemExit(f"{args.pwsid} is not among the active systems of {args.states}")
        row = int(rows[0])
        print(f"{info.loc[row, 'pws_name']} ({info.loc[row, 'state']})")
        print(model.explain(fitted, X, row, info.loc[row, "pwsid"]).text(top=6))
        print("\nNote: fitted on the same records it is explaining, including this system's "
              "outcome.\nUse `pwsrisk evaluate` for out-of-sample performance.")
    else:
        ranked = info.assign(risk=fitted.predict_proba(X)[:, 1]).nlargest(args.top, "risk")
        print(ranked[["pwsid", "pws_name", "state", "population", "risk"]]
              .to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
