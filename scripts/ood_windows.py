"""Tier R-OOD forcing windows (structural only: pair positions and t0, no residuals).

Basins (frozen 2026-11-08 before any OOD run): Kuroshio Extension and Gulf Stream, the two GDP basins outside the
Gulf of Mexico (GLAD/LASER) and the East China Sea (Tier S) with the most unique chance pairs and launch days.
One episode per unique pair at its first valid t0 (results/gdp_m0/pairs_v0.jsonl). Windows = launch days padded
-2 d / +2 d, merged when closer than 5 d. Writes results/ood_m0/{windows.json, subset_args.txt}."""
import hashlib
import json
import pathlib
import time

G0 = pathlib.Path("/home/ubuntu-a/data/spb-gate0")
OUT = G0 / "results/ood_m0"
BASINS = {"kuroshio": dict(sel=(135, 160, 28, 42), box=(138.0, 162.0, 28.0, 39.0)),
          "gulfstream": dict(sel=(-80, -50, 25, 45), box=(-82.0, -52.0, 24.0, 47.0))}
DAY = 86400


def main():
    src = G0 / "results/gdp_m0/pairs_v0.jsonl"
    rows = [json.loads(x) for x in open(src)]
    out, args = dict(pairs_file=str(src), pairs_sha256=hashlib.sha256(src.read_bytes()).hexdigest(), basins={}), []
    for name, b in BASINS.items():
        x0, x1, y0, y1 = b["sel"]
        first = {}
        for r in rows:
            if x0 <= r["lon"] <= x1 and y0 <= r["lat"] <= y1:
                k = tuple(r["ids"])
                if k not in first or r["t0_utc"] < first[k]["t0_utc"]:
                    first[k] = r
        eps = sorted(first.values(), key=lambda r: (r["t0_utc"], r["ids"]))
        wins = []
        for d in sorted({r["t0_utc"] // DAY for r in eps}):
            a, z = (d - 2) * DAY, (d + 3) * DAY
            if wins and a <= wins[-1][1] + 5 * DAY:
                wins[-1][1] = max(wins[-1][1], z)
            else:
                wins.append([a, z])
        lo0, lo1, la0, la1 = b["box"]
        files = []
        for a, z in wins:
            s, e = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(a)), time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(z - 3600))
            tag = f"{name}_{s[:10]}_{e[:10]}"
            box = f"--minimum-longitude {lo0} --maximum-longitude {lo1} --minimum-latitude {la0} --maximum-latitude {la1}"
            args.append(f"--dataset-id cmems_obs-mob_glo_phy-cur_my_0.25deg_PT1H-i --dataset-version 202411 --variable uo "
                        f"--variable vo --variable utide --variable vtide {box} --start-datetime {s} --end-datetime {e} "
                        f"--minimum-depth 0 --maximum-depth 0 --output-directory raw/forcing/ood --output-filename multiobs_{tag}.nc")
            args.append(f"--dataset-id cmems_obs-wind_glo_phy_my_l4_0.125deg_PT1H --dataset-version 202211 --variable eastward_wind "
                        f"--variable northward_wind {box} --start-datetime {s} --end-datetime {e} "
                        f"--output-directory raw/forcing/ood --output-filename wind_l4_{tag}.nc")
            files.append(dict(start_utc=a, end_utc=z - 3600, current=f"raw/forcing/ood/multiobs_{tag}.nc",
                              wind=f"raw/forcing/ood/wind_l4_{tag}.nc"))
        out["basins"][name] = dict(select_box=b["sel"], forcing_box=b["box"], n_episodes=len(eps),
                                   n_days=len({r["t0_utc"] // DAY for r in eps}), windows=files,
                                   episodes=[dict(ids=r["ids"], t0_utc=r["t0_utc"], r0_km=r["r0"], lon=r["lon"], lat=r["lat"]) for r in eps])
        print(name, len(eps), "episodes", out["basins"][name]["n_days"], "days", len(files), "windows", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "windows.json").write_text(json.dumps(out, indent=1))
    (OUT / "subset_args.txt").write_text("\n".join(args) + "\n")


if __name__ == "__main__":
    main()
