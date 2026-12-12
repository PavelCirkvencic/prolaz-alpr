"""Glavni CLI ulaz aplikacije Prolaz · ALPR laboratorij.

Razdvaja CLI podnaredbe (bez GUI importa) od pokretanja Qt grafičkog sučelja.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from prolaz import APP_DISPLAY_NAME, __version__
from prolaz.diagnostics import collect_diagnostics


def _cmd_doctor(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir) if args.data_dir else None
    report = collect_diagnostics(data_dir=data_dir)
    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        py = report["python"]
        ort = report["onnxruntime"]
        print(f"{APP_DISPLAY_NAME} v{__version__}")
        print(f"Python: {py['version']} ({py['architecture']}) — {py['executable']}")
        print(f"ONNX Runtime: {ort.get('version')} | provideri: {ort.get('available_providers')}")
        print(f"Napomena za providere: {ort.get('provider_note')}")
        print(f"Sukob OpenCV distribucija: {'DA' if report['opencv_distribution_conflict'] else 'NE'}")
        print("Uvoz ključnih modula:")
        for mod, info in report["imports"].items():
            status = f"OK ({info.get('version') or 'bez __version__'})" if info["importable"] else f"GREŠKA: {info.get('error')}"
            print(f"  - {mod}: {status}")
        print("Kamera nije aktivirana tijekom standardne dijagnostike.")

    all_ok = (
        not report["opencv_distribution_conflict"]
        and all(info["importable"] for info in report["imports"].values())
        and (report["data_dir_check"]["writable"] is not False)
    )
    return 0 if all_ok else 1


def _cmd_prepare_models(args: argparse.Namespace) -> int:
    from prolaz.vision.model_registry import MODEL_PROFILES  # noqa: PLC0415
    from prolaz.vision.model_store import (  # noqa: PLC0415
        ModelStoreError,
        prepare_profile_models,
        validate_ocr_config_file,
    )

    profiles = list(MODEL_PROFILES.keys()) if args.profile == "all" else [args.profile]
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    lock_path = Path(args.lock_file) if args.lock_file else None
    results = []
    seen_ids: set[str] = set()

    try:
        for prof in profiles:
            prepared = prepare_profile_models(
                prof,
                cache_dir=cache_dir,
                lock_path=lock_path,
                update_lock=not args.no_lock_update,
                force=args.force,
            )
            for item in prepared:
                if item.artifact_id in seen_ids:
                    continue
                seen_ids.add(item.artifact_id)
                entry = {
                    "artifact_id": item.artifact_id,
                    "model_name": item.model_name,
                    "role": item.role,
                    "local_path": str(item.local_path),
                    "sha256": item.sha256,
                    "size_bytes": item.size_bytes,
                    "from_cache": item.from_cache,
                    "source_url": item.source_url,
                }
                if item.role == "ocr_config_yaml":
                    cfg = validate_ocr_config_file(item.local_path)
                    entry["ocr_config_validated"] = {
                        "max_plate_slots": cfg.max_plate_slots,
                        "pad_char": cfg.pad_char,
                        "img_width": cfg.img_width,
                        "img_height": cfg.img_height,
                        "image_color_mode": cfg.image_color_mode,
                        "supports_latin_alnum": cfg.supports_latin_alnum,
                        "supports_croatian_diacritics": cfg.supports_croatian_diacritics,
                        "supports_chinese": cfg.supports_chinese,
                    }
                results.append(entry)
    except (ModelStoreError, ValueError) as exc:
        print(f"GREŠKA pripreme modela: {exc}", file=sys.stderr)
        return 1

    payload = {"profiles": profiles, "artifacts": results}
    if args.as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"Pripremljeni modeli za profile: {', '.join(profiles)}")
        for r in results:
            src_tag = "CACHE" if r["from_cache"] else "PREUZETO"
            print(
                f"  [{src_tag}] {r['artifact_id']}: {r['size_bytes']} B | "
                f"sha256={r['sha256'][:16]}… | {r['local_path']}"
            )
    return 0


def _cmd_demo_setup(args: argparse.Namespace) -> int:
    from prolaz.demo import setup_demo_database  # noqa: PLC0415

    data_dir = Path(args.data_dir) if args.data_dir else None
    result = setup_demo_database(data_dir=data_dir)
    if args.as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"Demo baza pripremljena: {result['database_path']}")
        print(f"  Dodano: {result['created']}")
        print(f"  Već postojeće: {result['already_present']}")
    return 0


def _cmd_validate_manifest(args: argparse.Namespace) -> int:
    from prolaz.evaluation.validation import validate_manifest  # noqa: PLC0415

    report = validate_manifest(
        args.manifest,
        dataset_root=args.dataset_root,
        cross_manifest_paths=args.cross_manifest or [],
        check_files=not args.skip_files,
    )
    if args.as_json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        status = "OK" if report.valid else "NEVALJAN"
        print(
            f"Manifest [{status}]: {report.manifest_path} | "
            f"slike={report.sample_count}, grupe={report.group_count}, "
            f"negativne={report.negative_count}, pregledano={report.reviewed_count}, "
            f"greške={len(report.issues)}"
        )
        print(f"  SHA-256: {report.manifest_sha256}")
        print(f"  Porijekla: {report.by_origin} | Splitovi: {report.by_split}")
        print(f"  Licence: {report.license_refs}")
        for iss in report.issues[:20]:
            print(f"  - [{iss.code}] sample={iss.sample_id} line={iss.line_no}: {iss.message}")
    return 0 if report.valid else 1


def _cmd_evaluate(args: argparse.Namespace) -> int:
    from prolaz.config import ConfigError, load_config  # noqa: PLC0415
    from prolaz.evaluation.plotting import (  # noqa: PLC0415
        generate_error_contact_sheet,
        plot_latency_distribution,
        plot_quality_by_condition,
    )
    from prolaz.evaluation.runner import Evaluator  # noqa: PLC0415
    from prolaz.evaluation.validation import validate_manifest  # noqa: PLC0415
    from prolaz.vision.fastalpr_adapter import LocalFastAlprEngine  # noqa: PLC0415
    from prolaz.vision.model_store import ModelStoreError  # noqa: PLC0415

    # 1. Validacija manifesta (nenulti izlaz na nevaljan manifest ako nije traženo --allow-unreadable)
    if not args.skip_manifest_validation:
        val_rep = validate_manifest(args.manifest, dataset_root=args.dataset_root)
        if not val_rep.valid:
            print(
                f"GREŠKA: Manifest nije valjan ({len(val_rep.issues)} grešaka). "
                "Pokrenite 'python -m prolaz validate-manifest' za detalje.",
                file=sys.stderr,
            )
            return 2

    # 2. Učitaj konfiguraciju
    try:
        cfg = load_config(overrides_path=args.config) if args.config else load_config()
    except ConfigError as exc:
        print(f"GREŠKA konfiguracije: {exc}", file=sys.stderr)
        return 2

    # 3. Inicijaliziraj lokalni offline ALPR engine (nikad kamera, GUI ni rampa!)
    try:
        engine = LocalFastAlprEngine(
            detector_model=cfg.vision.detector_model,
            ocr_model=cfg.vision.ocr_model,
            provider=cfg.vision.provider,
            detection_threshold=cfg.vision.detection_threshold,
            ocr_score_threshold=cfg.vision.ocr_score_threshold,
            char_min_score_threshold=cfg.vision.char_min_score_threshold,
            crop_margin_ratio=cfg.vision.crop_margin_ratio,
            onnx_intra_op_threads=cfg.vision.onnx_intra_op_threads,
            onnx_inter_op_threads=cfg.vision.onnx_inter_op_threads,
        )
    except ModelStoreError as exc:
        print(f"GREŠKA lokalnog modela: {exc}", file=sys.stderr)
        return 3

    evaluator = Evaluator(engine, cfg)
    try:
        outcome = evaluator.run(
            manifest_path=args.manifest,
            dataset_root=args.dataset_root,
            output_dir=args.output,
            mode=args.mode,
            use_gt_corners_in_oracle=args.use_gt_corners,
        )
    except (ValueError, OSError) as exc:
        print(f"GREŠKA evaluacije: {exc}", file=sys.stderr)
        return 2

    if args.generate_plots:
        out_dir = Path(args.output).expanduser().resolve()
        generate_error_contact_sheet(
            outcome.output_files["predictions_jsonl"],
            dataset_root=args.dataset_root,
            output_path=out_dir / "errors_contact_sheet.png",
        )
        warm_totals = [
            json.loads(ln)["total_ms"]
            for ln in outcome.output_files["predictions_jsonl"].read_text(encoding="utf-8").splitlines()
            if ln.strip()
            and not json.loads(ln).get("is_cold_start")
            and json.loads(ln).get("total_ms") is not None
        ]
        if warm_totals:
            plot_latency_distribution(
                {f"{cfg.vision.profile} ({args.mode})": warm_totals},
                output_png=out_dir / "latency.png",
                output_svg=out_dir / "latency.svg",
            )
        try:
            plot_quality_by_condition(
                outcome.metrics,
                output_png=out_dir / "quality_by_condition.png",
                output_svg=out_dir / "quality_by_condition.svg",
            )
        except ValueError:
            pass

    if args.as_json:
        print(json.dumps({"run": outcome.run_info, "metrics_overall": outcome.metrics["overall_all_samples"]}, ensure_ascii=False, indent=2))
    else:
        ov = outcome.metrics["overall_all_samples"]
        e2e = ov["e2e_plate_accuracy"]
        print(
            f"Evaluacija [{args.mode}] završena (incomplete={outcome.incomplete}): "
            f"E2E EM = {e2e['exact_matches']}/{e2e['total_gt_plates']} ({e2e['rate']}) | "
            f"izlaz: {args.output}"
        )

    return 4 if outcome.incomplete else 0


def _cmd_export(args: argparse.Namespace) -> int:
    from prolaz.exports import (  # noqa: PLC0415
        export_events_csv,
        export_events_json,
        export_visits_csv,
        export_visits_json,
    )
    from prolaz.paths import writable_data_dir  # noqa: PLC0415
    from prolaz.persistence.database import Database  # noqa: PLC0415
    from prolaz.persistence.repositories import EventAndOutboxRepository, VisitRepository  # noqa: PLC0415

    data_dir = Path(args.data_dir) if args.data_dir else writable_data_dir()
    db_path = data_dir / "prolaz.sqlite3"
    if not db_path.exists():
        print(f"GREŠKA: Baza podataka ne postoji na putanji {db_path}", file=sys.stderr)
        return 1
    db = Database(db_path)
    db.apply_migrations()
    try:
        out_path = Path(args.output)
        if args.kind == "events":
            repo = EventAndOutboxRepository(db)
            rows = []
            offset = 0
            while True:
                batch = repo.list_events_with_commands(limit=500, offset=offset)
                rows.extend(batch)
                if len(batch) < 500:
                    break
                offset += 500
            if args.format == "csv":
                export_events_csv(rows, out_path)
            else:
                export_events_json(rows, out_path)
        else:
            repo_v = VisitRepository(db)
            rows_v = []
            offset = 0
            while True:
                batch_v = repo_v.list_visits(limit=500, offset=offset)
                rows_v.extend(batch_v)
                if len(batch_v) < 500:
                    break
                offset += 500
            if args.format == "csv":
                export_visits_csv(rows_v, out_path)
            else:
                export_visits_json(rows_v, out_path)
    finally:
        db.close()
    print(f"Izvezeno ({args.kind}, {args.format}): {args.output}")
    return 0


def _launch_gui(args: argparse.Namespace) -> int:
    # Odgođeni uvoz Qt sučelja tek kad korisnik traži GUI način rada.
    from prolaz.app import run_gui  # noqa: PLC0415

    data_dir = Path(args.data_dir) if getattr(args, "data_dir", None) else None
    return run_gui(data_dir=data_dir, demo_mode=bool(getattr(args, "demo", False)))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prolaz",
        description=f"{APP_DISPLAY_NAME} — lokalni ALPR sustav i simulator kontrole pristupa.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    sub = parser.add_subparsers(dest="command")

    p_doctor = sub.add_parser(
        "doctor",
        help="Provjeri okruženje, ovisnosti i ONNX providere bez aktiviranja kamere.",
    )
    p_doctor.add_argument("--json", action="store_true", dest="as_json", help="Ispiši JSON izlaz.")
    p_doctor.add_argument("--data-dir", help="Opcionalni direktorij za provjeru prava pisanja.")
    p_doctor.set_defaults(func=_cmd_doctor)

    p_prep = sub.add_parser(
        "prepare-models",
        help="Preuzmi i provjeri službene lokalne ONNX modele i konfiguracije.",
    )
    p_prep.add_argument(
        "--profile",
        default="balanced",
        choices=["balanced", "fast", "accurate", "all"],
        help="Profil modela za pripremu (zadano: balanced).",
    )
    p_prep.add_argument("--cache-dir", help="Opcionalni lokalni direktorij za spremanje modela.")
    p_prep.add_argument("--lock-file", help="Opcionalna putanja do models.lock.json.")
    p_prep.add_argument("--force", action="store_true", help="Ponovno preuzmi čak i ako postoji u cacheu.")
    p_prep.add_argument("--no-lock-update", action="store_true", help="Ne ažuriraj models.lock.json.")
    p_prep.add_argument("--json", action="store_true", dest="as_json", help="Ispiši JSON izlaz.")
    p_prep.set_defaults(func=_cmd_prepare_models)

    p_demo = sub.add_parser(
        "demo-setup",
        help="Idempotentno pripremi izmišljene demonstracijske oznake u odvojenoj demo bazi.",
    )
    p_demo.add_argument("--data-dir", help="Opcionalni podatkovni direktorij za demo bazu.")
    p_demo.add_argument("--json", action="store_true", dest="as_json", help="Ispiši JSON izlaz.")
    p_demo.set_defaults(func=_cmd_demo_setup)

    p_val = sub.add_parser(
        "validate-manifest",
        help="Provjeri JSONL manifest slika, hashove, anotacije i curenje splitova.",
    )
    p_val.add_argument("--manifest", type=Path, required=True, help="Putanja do JSONL manifesta.")
    p_val.add_argument("--dataset-root", type=Path, required=True, help="Korijenski direktorij slika.")
    p_val.add_argument(
        "--cross-manifest",
        type=Path,
        action="append",
        help="Dodatni manifest (npr. drugi split) za provjeru curenja identiteta.",
    )
    p_val.add_argument("--skip-files", action="store_true", help="Preskoči provjeru datoteka na disku.")
    p_val.add_argument("--json", action="store_true", dest="as_json", help="Ispiši JSON izlaz.")
    p_val.set_defaults(func=_cmd_validate_manifest)

    p_eval = sub.add_parser(
        "evaluate",
        help="Pokreni offline reproducibilnu evaluaciju nad JSONL manifestom (bez GUI-a i rampe).",
    )
    p_eval.add_argument("--manifest", type=Path, required=True)
    p_eval.add_argument("--dataset-root", type=Path, required=True)
    p_eval.add_argument("--output", type=Path, required=True)
    p_eval.add_argument("--config", type=Path, default=None, help="Opcionalni TOML override.")
    p_eval.add_argument("--mode", default="image_e2e", choices=["image_e2e", "ocr_oracle"])
    p_eval.add_argument("--use-gt-corners", action="store_true", help="Koristi 4 GT kuta u ocr_oracle režimu.")
    p_eval.add_argument("--skip-manifest-validation", action="store_true")
    p_eval.add_argument("--generate-plots", action="store_true", help="Generiraj galeriju pogrešaka i grafove.")
    p_eval.add_argument("--json", action="store_true", dest="as_json")
    p_eval.set_defaults(func=_cmd_evaluate)

    p_exp = sub.add_parser(
        "export",
        help="Izvezi događaje ili boravke iz SQLite baze u UTF-8 CSV ili JSON.",
    )
    p_exp.add_argument("--kind", choices=["events", "visits"], default="events")
    p_exp.add_argument("--format", choices=["csv", "json"], default="csv")
    p_exp.add_argument("--output", type=Path, required=True)
    p_exp.add_argument("--data-dir", help="Opcionalni podatkovni direktorij s prolaz.sqlite3.")
    p_exp.set_defaults(func=_cmd_export)

    p_gui = sub.add_parser(
        "gui",
        help="Pokreni grafičko sučelje Prolaz · ALPR laboratorij.",
    )
    p_gui.add_argument("--data-dir", help="Opcionalni podatkovni direktorij aplikacije.")
    p_gui.add_argument("--demo", action="store_true", help="Otvori odvojenu demo bazu usklađenu s PNG galerijom.")
    p_gui.set_defaults(func=_launch_gui)

    return parser


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # macOS Finder / LaunchServices može proslijediti -psn_0_XXXXXX pri dvokliku .app paketa
    filtered_argv = [a for a in raw_argv if not a.startswith("-psn_")]
    parser = build_parser()
    args = parser.parse_args(filtered_argv)
    if args.command is None:
        return _launch_gui(args)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
