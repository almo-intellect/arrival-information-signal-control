"""
Readers for the two CityArtery formats (used on the rented machine only).

ssh_data_*.csv (Processed Data): one row per vehicle and sample, comma separated, SUMO coordinates
    (x_sumo, y_sumo, m), pixel coordinates, Time [s] restarting in each ~290.7 s video segment,
    Time [s]-new continuous over the file, Track ID-new continuous over the file, video id, lane id.
Intersection*_k.csv (Intersection_trajectory): DataFromSky export, one row per vehicle, ';' separated
    with decimal commas, 8 fixed fields then groups of 6 (x [m], y [m] UTM, speed km/h, tangential and
    lateral acceleration, time [s]).
"""

import numpy as np
import pandas as pd

SSH_COLUMNS = ["track", "type", "entry_gate", "entry_time", "exit_gate", "exit_time", "dist", "avg_kmh",
               "x", "y", "kmh", "tan_acc", "lat_acc", "t", "x_px", "y_px", "t_new", "track_new", "video", "lane"]
VEHICLES = ("Car", "Bus", "Heavy Vehicle", "Medium Vehicle")  # counted as vehicles (motorcycles: see README)


def load_ssh(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, header=0, names=SSH_COLUMNS, skipinitialspace=True)
    df["type"] = df["type"].str.strip()
    # a handful of exact duplicate samples (same vehicle, same time) exist; keep the first
    df = df.drop_duplicates(["track_new", "t_new"]).sort_values(["track_new", "t_new"]).reset_index(drop=True)
    return df


def load_dfs(path: str) -> pd.DataFrame:
    """DataFromSky wide export -> long table (track, type, x, y, kmh, t)"""
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        f.readline()
        for line in f:
            parts = [p.strip() for p in line.rstrip("\n").split(";")]
            while parts and parts[-1] == "":
                parts.pop()
            if len(parts) < 14:
                continue
            track, vtype = int(parts[0]), parts[1]
            vals = [float(p.replace(",", ".")) for p in parts[8:]]
            n = len(vals) // 6
            a = np.asarray(vals[:n * 6]).reshape(n, 6)
            for x, y, kmh, _, _, t in a:
                rows.append((track, vtype, x, y, kmh, t))
    return pd.DataFrame(rows, columns=["track", "type", "x", "y", "kmh", "t"])
