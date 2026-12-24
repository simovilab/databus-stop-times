# Quickstart

Go from nothing to a trained model and a validation score, on a tiny made-up feed, with no
network and no real agency.

## Install

You need [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/simovilab/databus-stop-times stoptimes && cd stoptimes
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install './packages/cli[core,record,train,serve,val]'
```

The newest code may not be on `main` yet; [Project status](STATUS.md) names the branch.
Use `uv pip`, not `pip`: only uv finds the sibling packages in the clone. To work on
StopTimes itself, run `uv sync --group dev` instead.

The first run of a heavy command can take about a minute while Python compiles its
libraries. Later runs are much faster.

## 1. Make a test feed

Save this as `make_fixtures.py`:

```python
import zipfile
from pathlib import Path
import pandas as pd

SOURCE, SERVICE_DAY = "demo", "20260917"

def build_static_zip(path):
    stops = ["stop_id,stop_name,stop_lat,stop_lon"]
    stops += [f"s{i+1},Stop {i+1},0.0,{i*0.01:.5f}" for i in range(4)]
    trips = ["route_id,service_id,trip_id,direction_id,shape_id"]
    stop_times = ["trip_id,arrival_time,departure_time,stop_id,stop_sequence,shape_dist_traveled"]
    for t in range(4):
        trip_id = f"t{t+1}"
        trips.append(f"r1,svc,{trip_id},0,sh1")
        for i in range(4):
            clock = f"{8+t:02d}:{i*2:02d}:00"
            stop_times.append(f"{trip_id},{clock},{clock},s{i+1},{i+1},{i*1113}")
    shapes = ["shape_id,shape_pt_lat,shape_pt_lon,shape_pt_sequence,shape_dist_traveled"]
    shapes += [f"sh1,0.0,{i*0.01:.5f},{i+1},{i*1113}" for i in range(4)]
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("stops.txt", "\n".join(stops) + "\n")
        zf.writestr("trips.txt", "\n".join(trips) + "\n")
        zf.writestr("stop_times.txt", "\n".join(stop_times) + "\n")
        zf.writestr("shapes.txt", "\n".join(shapes) + "\n")
        zf.writestr("routes.txt", "route_id,route_short_name,route_long_name\nr1,1,Line One\n")

def build_archive(root):
    rows = []
    for t in range(4):
        start = pd.Timestamp(f"2026-09-17T{8+t:02d}:00:00Z")
        for step in range(25):
            rows.append({
                "source_id": SOURCE, "kind": "vehicle_position", "trip_id": f"t{t+1}",
                "route_id": "r1", "vehicle_id": f"v{t+1}", "start_date": SERVICE_DAY,
                "ts": start + pd.Timedelta(seconds=15 * step),
                "lat": 0.0, "lon": round(step * 0.00125, 6), "bearing": 90.0,
            })
    partition = root / "year=2026" / "month=09" / "day=17" / "route_id=r1"
    partition.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(partition / "part-0.parquet")

def build_agency_yaml(directory):
    directory.mkdir(exist_ok=True, parents=True)
    (directory / f"{SOURCE}.yaml").write_text(
        f"name: {SOURCE}\ngtfs_static_url: gtfs.zip\n"
        "vehicle_positions_url: https://example.invalid/vp.json\n"
        "trip_updates_url: https://example.invalid/tu.json\n"
        "poll_interval_s: 15\ntimezone: UTC\n"
        "arrival_radius_m: 60.0\ndwell_s: 0.0\nshape_threshold_m: 50.0\n",
    )

if __name__ == "__main__":
    here = Path(__file__).parent
    build_static_zip(here / "gtfs.zip")
    build_archive(here / "archive")
    build_agency_yaml(here / "agencies")
    print("fixtures written")
```

```bash
python make_fixtures.py
```

You now have `gtfs.zip` (four stops, four trips), `archive/` (recorded vehicle positions)
and `agencies/demo.yaml` (the *agency file*).

## 2. Register the positions

```bash
stoptimes data add positions ./archive --source demo --kind observations
stoptimes data list
```

`data list` shows one dataset, `positions`, with 100 rows.

## 3. Derive arrivals

Match the positions to the schedule to find when each bus reached each stop:

```bash
stoptimes data arrivals \
    --observations positions --static ./gtfs.zip --source demo \
    --sources-dir ./agencies --out ./arrivals.parquet --register arrivals
```

Result: 16 arrivals, one per trip and stop.

## 4. Build the frame

The *frame* is the table a model learns from: one row per vehicle position and upcoming
stop.

```bash
stoptimes data frame \
    --observations positions --arrivals arrivals --static ./gtfs.zip --source demo \
    --sources-dir ./agencies --out ./frame.parquet --register frame
```

Result: 252 rows.

## 5. Train a model

Save this as `experiment.yaml`:

```yaml
name: quickstart-historical-mean
data:
  datasets: [frame]
target: arrival_delay_s
model:
  family: historical_mean
  params: {}
features: [distance_to_stop, stops_ahead, hour]
split:
  kind: time
  train_fraction: 0.7
  test_fraction: 0.3
seed: 7
outputs:
  registry_dir: ./registry
  tags: [quickstart]
baselines: []
```

```bash
stoptimes train run experiment.yaml
stoptimes models list --registry ./registry
stoptimes models card quickstart-historical-mean --registry ./registry
```

The test error (MAE) is about 81 s. The card shows it by horizon. Running `train run`
again with the same name is refused unless you add `--overwrite`.

`baselines: []` keeps this example small. Leave it out on real data, so every model is
compared with the timetable. See [Baselines](concepts/models.md#baselines).

## 6. Score against what happened

```bash
stoptimes val replay \
    --source demo --sources-dir ./agencies --archive ./archive --gtfs ./gtfs.zip \
    --from 2026-09-17 --to 2026-09-18 --predictor baseline:schedule --out ./scores.parquet
stoptimes val report ./scores.parquet
```

```text
                         Per-Predictor Metrics
┏━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━┓
┃ Predictor         ┃ MAE (s) ┃ RMSE (s) ┃ MAPE (%) ┃ Bias (s) ┃ Count ┃
┡━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━┩
│ baseline:schedule │     0.0 │      0.0 │      0.0 │      0.0 │   176 │
└───────────────────┴─────────┴──────────┴──────────┴──────────┴───────┘
```

The timetable scores 0 only because the made-up buses run exactly on time. To score your
model as well, point at your registry and add its ID:

```bash
STOPTIMES_MODEL_REGISTRY_DIR=./registry stoptimes val replay ... \
    --predictor stoptimes:quickstart-historical-mean
```

`Provenance: ... unknown[?]` in the output only means the code was not run from a git
checkout.

## Now use your own feed

1. Copy `agencies/demo.yaml`, then set your name, URLs and time zone.
2. Record for a while (here, one hour):

    ```bash
    stoptimes record start --source myagency --sources-dir ./agencies --duration 3600 \
      --status-dir ./status
    ```

3. Repeat steps 2 to 6 with your source, archive and GTFS zip.

Next: [Record a feed](guides/record-a-feed.md), [Live features](guides/live-features.md)
(what makes a model accurate on real data), or [Studio](studio/index.md) to do the same in
a web app.
