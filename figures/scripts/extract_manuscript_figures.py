#!/usr/bin/env python3
"""Extract the manuscript's embedded figures without page text."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

# One-based page, image index, output stem.
FIGURES = {
    1: (5, 0, "experiment_design"),
    2: (6, 0, "convlstm_architectures"),
    3: (7, 0, "study_domain"),
    4: (12, 0, "ameriflux_et"),
    5: (13, 0, "scan_sm"),
    6: (13, 1, "modis_et"),
    7: (14, 0, "smap_sm"),
    8: (14, 1, "endpoint_fields"),
    9: (16, 0, "gridcell_temporal_rmse"),
    10: (16, 1, "gridcell_temporal_kge"),
    11: (17, 0, "rmse_gain_vs_persistence"),
    12: (18, 0, "kge_gain_vs_persistence"),
    13: (19, 0, "daily_spatial_metrics"),
    14: (20, 0, "joint_et_sm_dryness"),
    15: (20, 1, "usdm_comparison"),
    16: (22, 0, "application"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manuscript", type=Path)
    parser.add_argument("--figures", type=int, nargs="+", default=list(FIGURES))
    parser.add_argument("--output", type=Path, default=Path("outputs/manuscript_figures"))
    args = parser.parse_args()
    import pymupdf

    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    with pymupdf.open(args.manuscript) as document:
        for number in args.figures:
            page, index, stem = FIGURES[number]
            image = document[page - 1].get_images()[index]
            pixmap = pymupdf.Pixmap(document, image[0])
            if image[1]:
                pixmap = pymupdf.Pixmap(pixmap, pymupdf.Pixmap(document, image[1]))
            path = args.output / f"figure{number:02d}_{stem}.png"
            pixmap.save(path)
            records.append({"figure": number, "page": page, "image_index": index,
                            "file": path.name, "width": pixmap.width, "height": pixmap.height,
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    provenance = {"manuscript": args.manuscript.name,
                  "manuscript_sha256": hashlib.sha256(args.manuscript.read_bytes()).hexdigest(),
                  "method": "embedded image extraction; no resampling", "figures": records}
    (args.output / "extraction.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
