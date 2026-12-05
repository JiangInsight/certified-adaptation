import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from data import CLOCK, RIVER, river_pairs, save_grids

API = "https://api.waterdata.usgs.gov/ogcapi/v0/collections/continuous/items"
HOUR_NS = 3_600_000_000_000


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "certified-adaptation", "Accept": "application/json"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.load(response)
        except OSError:
            if attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))


def observations(gauge, first, last):
    query = dict(monitoring_location_id="USGS-" + gauge, parameter_code="00060", statistic_id="00011",
                 datetime=f"{first}Z/{last}Z", limit=10000, f="json", skipGeometry="true",
                 properties="time,value,unit_of_measure")
    url = API + "?" + urllib.parse.urlencode(query)
    records = {}
    while url:
        page = fetch(url)
        rows = [feature["properties"] for feature in page["features"]]
        if rows:
            stamps = pd.to_datetime([r["time"] for r in rows], utc=True, format="mixed").as_unit("ns").asi8
            for row, stamp in zip(rows, stamps):
                if row["unit_of_measure"] != "ft^3/s":
                    raise ValueError(f"{gauge}: unexpected unit {row['unit_of_measure']}")
                try:
                    value = float(row["value"])
                except (TypeError, ValueError):
                    continue
                if not np.isfinite(value) or value == -999999:
                    continue
                if records.get(stamp, value) != value:
                    raise ValueError(f"{gauge}: conflicting values at one time")
                records[stamp] = value
        links = [link["href"] for link in page.get("links", []) if link["rel"] == "next"]
        url = urllib.parse.urljoin(url, links[0]) if links else None
    times = np.array(sorted(records), dtype=np.int64)
    return times, np.array([records[t] for t in times], dtype=np.float64)


def hourly(times, values):
    clock = CLOCK.astype("datetime64[ns]").astype(np.int64)
    keep = (times >= clock[0]) & (times <= clock[-1])
    times, values = times[keep], values[keep]
    slot = -((clock[0] - times) // HOUR_NS)
    latest = np.r_[slot[1:] != slot[:-1], True]
    raw = np.full(len(clock), np.nan, np.float32)
    ss = np.full(len(clock), np.datetime64("NaT", "ns"))
    raw[slot[latest]] = values[latest]
    ss[slot[latest]] = times[latest].astype("datetime64[ns]")
    return raw, ss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(RIVER / "grids_usgs.npz"))
    args = parser.parse_args()
    gauges = sorted({g for pair in river_pairs().values() for g in (pair["target"], pair["upstream"])})
    first, last = (str(t.astype("datetime64[s]")) for t in (CLOCK[0], CLOCK[-1]))
    raw, ss = [], []
    for gauge in gauges:
        r, s = hourly(*observations(gauge, first, last))
        raw.append(r)
        ss.append(s)
        print(gauge, int(np.isfinite(r).sum()), "of", len(r), "hours observed", flush=True)
    save_grids(Path(args.out), gauges, np.stack(raw), np.stack(ss))


if __name__ == "__main__":
    main()
