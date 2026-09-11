#!/usr/bin/env python3
"""Render endpoint and USDM case maps from compact published fields."""

from __future__ import annotations

import argparse
from pathlib import Path

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
from generate_figure14 import map_axis
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", type=int, choices=[8, 15], required=True)
    parser.add_argument("--output", type=Path, default=root.parent / "outputs/case_maps")
    args = parser.parse_args()
    path = root / "data" / ("endpoint_fields_2020.npz" if args.figure == 8 else "usdm_2020.npz")
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    columns = 4 if args.figure == 8 else 3
    fig, axes = plt.subplots(2, columns, figsize=(8.6, 5.4), subplot_kw={"projection": ccrs.PlateCarree()})
    fig.subplots_adjust(left=0.08, right=0.91, bottom=0.13, top=0.92, wspace=0.10, hspace=0.28)
    lon = (data["lon"] + 180) % 360 - 180
    if args.figure == 8:
        for row, target in enumerate(("et", "sm")):
            fields = [data[f"{target}_observed"]] + [data[f"{target}_{lead}d"] for lead in (7, 30, 90)]
            limits = (0, 8) if target == "et" else (0, 0.6)
            for col, (field, title) in enumerate(zip(fields, ("ELM", "7-day", "30-day", "90-day"), strict=True)):
                image = axes[row, col].pcolormesh(lon, data["lat"], field, cmap="viridis", vmin=limits[0], vmax=limits[1], rasterized=True)
                axes[row, col].set_title(title, fontsize=9)
            bar = fig.colorbar(image, ax=list(axes[row]), fraction=0.022, pad=0.025)
            bar.set_label("ET (mm/day)" if target == "et" else "SM (m³/m³)", fontsize=8)
        fig.suptitle(f"Endpoint fields · {data['date']}", fontsize=11)
        stem = "figure08_endpoint_fields"
    else:
        colors = ["#FFFFFF", "#FFFF00", "#FCD37F", "#FFAA00", "#E60000", "#730000"]
        cmap = ListedColormap(colors)
        cmap.set_bad("#D2D5D8")
        norm = BoundaryNorm(np.arange(-0.5, 6.5), 6)
        for row, date in enumerate(data["dates"]):
            for col, (key, title) in enumerate((("usdm_category", "USDM"), ("elm_category", "ELM"), ("emulator_category", "SEED · 7-day"))):
                values = np.where(data["common_mask"][row], data[key][row], np.nan)
                axes[row, col].pcolormesh(lon, data["lat"], values, cmap=cmap, norm=norm, rasterized=True)
                axes[row, col].set_title(f"{title}\n{date}", fontsize=8)
        fig.legend([Patch(facecolor=c, edgecolor="gray") for c in colors],
                   ["None", "D0", "D1", "D2", "D3", "D4"], loc="lower center", ncol=6, frameon=False)
        stem = "figure15_usdm_comparison"
    for row in range(2):
        for col in range(columns):
            map_axis(axes[row, col], col == 0, row == 1)
    args.output.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(args.output / f"{stem}.{extension}", dpi=600, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
