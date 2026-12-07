"""Interfaz de línea de comandos para preparar, entrenar y puntuar."""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from .dataset import build_dataset
from .import_snapshot import import_snapshot
from .model import rank_players, read_dataset, split_temporal, train_and_evaluate
from .sofascore import import_sofascore_pilot
from .season_panel import build_season_panel


def write_csv(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False, date_format="%Y-%m-%d")
    print(f"{len(data)} filas: {path}")


def import_data(args):
    import_snapshot(args.snapshot, args.data_dir, args.matches_from, args.matches_through)


def import_rich_data(args):
    import_sofascore_pilot(args.sofascore, args.snapshot, args.data_dir, args.cutoff, args.national_sofascore)


def import_seasons(args):
    data, audit = build_season_panel(args.sofascore, args.snapshot, args.confirmed_ids, cuts=args.cutoff, standings_path=args.standings)
    write_csv(data, args.output_dir / "dataset.csv")
    write_csv(audit, args.output_dir / "coverage.csv")
    print(f"Etiquetas disponibles: {data['target'].notna().sum()} / {len(data)}")


def research(args):
    from .research import run_research
    from .research_data import enrich

    panel = enrich(args.dataset, args.roles, args.national, args.snapshot, args.pilot,
                   keepers_path=args.keepers, cups_path=args.cups)
    write_csv(panel, args.output_dir / "enriched_dataset.csv")
    result = run_research(panel, args.test_from, args.output_dir, k=args.top)
    print(json.dumps({key:result[key] for key in ("train_rows","test_rows","trials","chosen_on_validation")},
                     indent=2, allow_nan=False))


def prepare_annual(args):
    from .annual_features import add_injury_history, add_match_history, read_injuries
    from .research_data import enrich

    panel, audit = build_season_panel(
        args.sofascore, args.snapshot, args.confirmed_ids,
        cuts=args.cutoff or [f"{year}-06-12" for year in range(2021, 2026)],
        standings_path=args.standings, months=12, history_path=args.history, max_value_age=args.max_value_age,
        last_published_target=True, chile_squads=args.chile_squads, chile_matches=args.chile_matches,
        chile_histories=args.chile_histories,
    )
    write_csv(panel.attrs["identity_audit"], args.output_dir / "identity_chile.csv")
    write_csv(panel, args.output_dir / "base.csv")
    panel = enrich(args.output_dir / "base.csv", args.roles, args.national, args.snapshot,
                   keepers_path=args.keepers, cups_path=args.cups)
    panel = add_injury_history(panel, read_injuries(args.injuries))
    panel, matches = add_match_history(panel, args.snapshot, args.sofa_matches, args.chile_matches)
    write_csv(panel, args.output_dir / "dataset.csv")
    write_csv(audit, args.output_dir / "sources.csv")
    write_csv(matches, args.output_dir / "plus_minus_matches.csv")
    print(f"Etiquetas anuales disponibles: {panel.target.notna().sum()} / {len(panel)}")


def annual(args):
    from .annual_model import run_annual

    report = run_annual(args.dataset, args.output_dir, args.test_from)
    for day, study in report.items():
        print(f"{day}: {study['selected']['family']} · MAE {study['selected_test']['mae_pp']:.1f} puntos")


def annual_up(args):
    from .annual_up import run_annual_up

    report = run_annual_up(args.dataset,args.output_dir,args.test_from)
    for date, study in report.items():
        score = study["test"]
        print(f"{date}: {study['model']['family']} · {score['true_positive']}/{score['positive']} subidas detectadas")


def annual_player(args):
    from .sofascore import normalized

    predictions = pd.read_csv(args.predictions, dtype={"player_id":str})
    query = normalized(args.player)
    mask = (predictions.name.map(normalized).str.contains(query, regex=False) | predictions.player_id.eq(args.player))
    rows = predictions.loc[mask].copy()
    if args.cutoff:
        rows = rows.loc[rows.cutoff.eq(args.cutoff)]
    if rows.empty:
        raise ValueError("El jugador o el corte no están en las predicciones anuales guardadas")
    fields = ["name","team","cutoff","horizon","current_eur","estimated_eur","value_p10_eur","value_p90_eur",
              "estimated_return","prob_rise","prob_rise_25","prob_rise_50","prob_rise_100"]
    print(rows[fields].sort_values(["cutoff","name"],ascending=[False,True]).round(3).to_string(index=False))



def build(args):
    data = build_dataset(
        args.data_dir, args.cutoff, months=args.months, threshold=args.threshold, max_value_age=args.max_value_age,
    )
    write_csv(data, args.output)
    print(f"Etiquetas disponibles: {data['target'].notna().sum()} / {len(data)}")


def train(args):
    data = read_dataset(args.dataset)
    model, metrics = train_and_evaluate(data, args.test_from, k=args.top)
    if args.splits_dir is not None:
        train_data, test_data = split_temporal(data, pd.Timestamp(args.test_from))
        write_csv(train_data, args.splits_dir / "train.csv")
        write_csv(test_data, args.splits_dir / "test.csv")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output_dir / "model.joblib")
    report = json.dumps(metrics, indent=2, allow_nan=False)
    (args.output_dir / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


def rank(args):
    output = rank_players(
        read_dataset(args.dataset), args.model, args.cutoff, order=args.order, limit=args.limit,
    )
    write_csv(output, args.output)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="futval", description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)

    command = subcommands.add_parser("import-transfermarkt", help="Adapta un snapshot DuckDB publicado por dcaribou.")
    command.add_argument("--snapshot", required=True, type=Path)
    command.add_argument("--matches-from", required=True, metavar="YYYY-MM-DD")
    command.add_argument("--matches-through", required=True, metavar="YYYY-MM-DD")
    command.add_argument("--data-dir", type=Path, default=Path("data"))
    command.set_defaults(work=import_data)

    command = subcommands.add_parser("import-sofascore", help="Cruza la captura histórica con Transfermarkt.")
    command.add_argument("--sofascore", required=True, type=Path)
    command.add_argument("--national-sofascore", type=Path)
    command.add_argument("--snapshot", required=True, type=Path)
    command.add_argument("--data-dir", type=Path, default=Path("data/pilot-sofascore"))
    command.add_argument("--cutoff", action="append", required=True, metavar="YYYY-MM-DD")
    command.set_defaults(work=import_rich_data)

    command = subcommands.add_parser("import-seasons", help="Construye el panel internacional con temporadas cerradas.")
    command.add_argument("--sofascore", required=True, type=Path)
    command.add_argument("--snapshot", required=True, type=Path)
    command.add_argument("--confirmed-ids", type=Path)
    command.add_argument("--standings", type=Path)
    command.add_argument("--cutoff", action="append", required=True, metavar="YYYY-MM-DD")
    command.add_argument("--output-dir", type=Path, default=Path("data/sofascore-affiliation"))
    command.set_defaults(work=import_seasons)

    command = subcommands.add_parser("research", help="Compara variables, selectores y modelos con cortes temporales.")
    command.add_argument("--dataset", type=Path, default=Path("data/sofascore-affiliation/dataset.csv"))
    command.add_argument("--roles", type=Path, default=Path("data/sources/sofascore-season-roles.jsonl"))
    command.add_argument("--national", type=Path, default=Path("data/sources/sofascore-national-international.jsonl"))
    command.add_argument("--keepers", type=Path, default=Path("data/sources/sofascore-season-keepers.jsonl"))
    command.add_argument("--cups", type=Path, default=Path("data/sources/sofascore-cup-finals.jsonl"))
    command.add_argument("--snapshot", type=Path, default=Path("data/sources/transfermarkt-datasets.duckdb"))
    command.add_argument("--pilot", type=Path, default=Path("data/pilot-sofascore/splits/dataset.csv"))
    command.add_argument("--test-from", default="2025-07-02")
    command.add_argument("--top", type=int, default=20)
    command.add_argument("--output-dir", type=Path, default=Path("artifacts/research-cutoff"))
    command.set_defaults(work=research)

    command = subcommands.add_parser("prepare-annual", help="Reconstruye un panel de valor a 12 meses.")
    command.add_argument("--cutoff", action="append", metavar="YYYY-MM-DD")
    command.add_argument("--max-value-age", type=int, help="Límite opcional de antigüedad de la valoración.")
    command.add_argument("--output-dir", type=Path, default=Path("data/annual-published-value"))
    sources = {
        "sofascore": "sofascore-season-expansion.jsonl", "history": "sofascore-season-history.jsonl",
        "standings": "sofascore-season-standings.jsonl", "roles": "sofascore-season-roles.jsonl",
        "keepers": "sofascore-season-keepers.jsonl", "national": "sofascore-national-international.jsonl",
        "cups": "sofascore-cup-finals.jsonl", "snapshot": "transfermarkt-datasets.duckdb",
        "injuries": "transfermarkt-player-injuries.csv",
    }
    for option, path in sources.items():
        command.add_argument(f"--{option}", type=Path, default=Path("data/sources") / path)
    command.add_argument("--confirmed-ids", type=Path, default=Path("data/pilot-sofascore/ids.csv"))
    command.add_argument("--sofa-matches", type=Path, default=Path("data/pilot-sofascore/matches.csv"))
    command.add_argument("--chile-matches", type=Path, default=Path("data/sources/sofascore-chile-match-history.jsonl"))
    command.add_argument("--chile-squads", type=Path, default=Path("data/sources/transfermarkt-chile-squads.jsonl"))
    command.add_argument("--chile-histories", type=Path, default=Path("data/sources/transfermarkt-chile-history.jsonl"))
    command.set_defaults(work=prepare_annual)

    command = subcommands.add_parser("annual", help="Evalúa regresores de valor con cortes anuales.")
    command.add_argument("--dataset", type=Path, default=Path("data/annual-published-value/dataset.csv"))
    command.add_argument("--test-from", default="2024-06-12")
    command.add_argument("--output-dir", type=Path, default=Path("artifacts/annual-published-value"))
    command.set_defaults(work=annual)

    command = subcommands.add_parser("annual-up", help="Clasifica si la valoración anual subirá.")
    command.add_argument("--dataset", type=Path, default=Path("data/annual-published-value/dataset.csv"))
    command.add_argument("--test-from", default="2024-06-12")
    command.add_argument("--output-dir", type=Path, default=Path("artifacts/annual-published-value"))
    command.set_defaults(work=annual_up)

    command = subcommands.add_parser("annual-player", help="Consulta un futbolista en las predicciones históricas.")
    command.add_argument("player")
    command.add_argument("--cutoff")
    command.add_argument("--predictions", type=Path, default=Path("artifacts/annual-published-value/predictions.csv"))
    command.set_defaults(work=annual_player)

    command = subcommands.add_parser("build", help="Construye observaciones jugador-fecha.")
    command.add_argument("--data-dir", type=Path, default=Path("data"))
    command.add_argument("--cutoff", action="append", required=True, metavar="YYYY-MM-DD")
    command.add_argument("--months", type=int, default=6)
    command.add_argument("--threshold", type=float, default=0.25)
    command.add_argument("--max-value-age", type=int, default=270)
    command.add_argument("--output", type=Path, default=Path("artifacts/dataset.csv"))
    command.set_defaults(work=build)

    command = subcommands.add_parser("train", help="Entrena y evalúa en un período posterior.")
    command.add_argument("--dataset", type=Path, default=Path("artifacts/dataset.csv"))
    command.add_argument("--test-from", required=True, metavar="YYYY-MM-DD")
    command.add_argument("--top", type=int, default=20)
    command.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    command.add_argument("--splits-dir", type=Path, help="Exporta los CSV de entrenamiento y prueba.")
    command.set_defaults(work=train)

    command = subcommands.add_parser("rank", help="Genera un ranking para el corte solicitado.")
    command.add_argument("--dataset", type=Path, default=Path("artifacts/dataset.csv"))
    command.add_argument("--model", type=Path, default=Path("artifacts/model.joblib"))
    command.add_argument("--cutoff", metavar="YYYY-MM-DD")
    command.add_argument("--order", choices=("probability", "estimated_return", "estimated_gain_eur"),
                         default="probability")
    command.add_argument("--limit", type=int, default=20)
    command.add_argument("--output", type=Path, default=Path("artifacts/ranking.csv"))
    command.set_defaults(work=rank)

    args = parser.parse_args(argv)
    try:
        args.work(args)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(2, f"futval: {error}\n")


if __name__ == "__main__":
    main()
