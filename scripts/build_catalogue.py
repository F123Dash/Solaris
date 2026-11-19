"""Assemble a versioned, provisional HXR master catalogue from completed event tables."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml

from config import sha256
from detect.merge import CatalogueAssembly, assemble_catalogue, enrich_catalogue


def build_catalogue(
    *,
    sxr_path: Path,
    hxr_path: Path,
    config_path: Path,
    output_dir: Path,
    allow_provisional: bool,
    context_path: Path | None = None,
):
    """Write a NEW output directory with full provenance; never overwrite runs."""
    if not allow_provisional:
        raise ValueError("Only provisional assembly is implemented; explicitly acknowledge allow_provisional")
    paths = {"sxr": Path(sxr_path), "hxr": Path(hxr_path), "config": Path(config_path)}
    if context_path is not None:
        paths["context"] = Path(context_path)
    before = {key: sha256(path) for key, path in paths.items()}
    settings = yaml.safe_load(paths["config"].read_text(encoding="utf-8-sig"))
    if not isinstance(settings, dict) or not isinstance(settings.get("merge"), dict):
        raise ValueError("config requires merge.pre_start; a production value has not been chosen yet")
    pre_start = settings["merge"].get("pre_start")
    if not isinstance(pre_start, str):
        raise ValueError("merge.pre_start must be an explicit duration string, e.g. the issue's initial 5min rule")
    sxr, hxr = pd.read_parquet(paths["sxr"]), pd.read_parquet(paths["hxr"])
    result = assemble_catalogue(sxr, hxr, pre_start=pre_start)
    context_rules = None
    if context_path is not None:
        context_rules = {name: settings["merge"].get(name) for name in ("min_coverage", "neupert_min_corr")}
        if any(value is None for value in context_rules.values()):
            raise ValueError("context requires explicit merge.min_coverage and merge.neupert_min_corr")
        result = CatalogueAssembly(
            enrich_catalogue(result.master, pd.read_parquet(paths["context"]), **context_rules), result.links
        )
    after = {key: sha256(path) for key, path in paths.items()}
    if before != after:
        raise RuntimeError("An input changed during assembly; retry with stable source files")
    counts = {
        "sxr_events": len(sxr),
        "hxr_events": len(hxr),
        "master_flares": len(result.master),
        "association_rows": len(result.links),
        "detected_by": result.master.detected_by.value_counts().to_dict(),
    }
    metadata = {
        "catalogue_status": "provisional",
        "created_utc": datetime.now(UTC).isoformat(),
        "inputs": {key: {"path": str(path.resolve()), "sha256": after[key]} for key, path in paths.items()},
        "merge": {"pre_start": pre_start},
        "counts": counts,
        "context_rules": context_rules,
        "confidence_status": "provisional categorical rules, not calibrated probabilities",
        "id_policy": "UTC earliest source-start date plus sequence within this fixed input version",
        "hxr_peak_policy": "highest M-band peak rate; earliest peak then event ID on ties",
        "pending": (
            (["incomplete flare-wide coverage measurements"] if result.master.coverage_frac.isna().any() else [])
            + (
                ["incomplete Neupert evidence"]
                if result.master.loc[result.master.detected_by.eq("both"), "neupert_corr"].isna().any()
                else []
            )
            + ["validated confidence rules", "broader matching calibration and real-catalogue acceptance"]
        ),
    }
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    result.master.to_parquet(destination / "master_catalogue.parquet", index=False)
    result.links.to_parquet(destination / "event_associations.parquet", index=False)
    result.master.to_csv(destination / "master_catalogue.csv", index=False)
    result.links.to_csv(destination / "event_associations.csv", index=False)
    (destination / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (destination / "README.md").write_text(
        "# Provisional master catalogue\n\n"
        f"Source events: {len(sxr)} SXR and {len(hxr)} HXR. Assembled flare rows: {len(result.master)}.\n\n"
        "This is an intermediate catalogue, not an accepted scientific result. Each HXR burst is retained "
        "in event_associations. Unknown context remains missing. Confidence, coverage and Neupert checks "
        "remain pending unless explicitly measured context is supplied. With context, categorical confidence "
        "rules remain uncalibrated and the catalogue remains provisional. "
        "Classification is copied only from SXR's supplied estimates.\n\n"
        "Rates are counts/s. Timestamps and observation dates are UTC. IDs can change when earlier input "
        "events are added. See provenance.json for source hashes, settings and unresolved stages.\n",
        encoding="utf-8",
    )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sxr", type=Path, required=True, help="SXR's SXR event parquet, or an explicit stand-in")
    parser.add_argument("--hxr", type=Path, required=True, help="Completed HXR detector event parquet")
    parser.add_argument("--context", type=Path, help="Optional measured context parquet keyed by flare_id")
    parser.add_argument("--config", type=Path, required=True, help="YAML with explicit merge.pre_start")
    parser.add_argument(
        "--out", type=Path, required=True, help="New output directory; existing directories are refused"
    )
    parser.add_argument("--allow-provisional", action="store_true", help="Acknowledge unassessed scientific context")
    args = parser.parse_args(argv)
    if not args.allow_provisional:
        parser.error("--allow-provisional is required: accepted catalogue generation is not implemented yet")
    result = build_catalogue(
        sxr_path=args.sxr,
        hxr_path=args.hxr,
        config_path=args.config,
        output_dir=args.out,
        allow_provisional=args.allow_provisional,
        context_path=args.context,
    )
    print(f"Saved {len(result.master)} PROVISIONAL flare rows and {len(result.links)} source links to {args.out}")
    return result


if __name__ == "__main__":
    main()
