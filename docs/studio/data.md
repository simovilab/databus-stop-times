# Data

Register datasets and agencies, check their quality, and build what training needs.

The area has four tabs: **Sources**, **Build**, **Agencies** and **Recorder**. Viewers can
read; only operators can change things.

## Datasets

A dataset is a name pointing at data: `observations`, `arrivals`, `static` (a GTFS zip) or
`frame`. Experiments and replays refer to data by name.

**Register** takes a name, agency and kind, then:

- for observations or arrivals, a server path, `s3://` URI or feed URL (nothing is copied);
- for a static feed, a server path, an uploaded zip, or a URL to download.

Uploaded and downloaded zips are checked before registration: a valid zip with the required
GTFS tables, at most 1000 files and 20 GiB uncompressed, and within the
[size limits](access.md#environment-variables).

Open a dataset to see:

- **Coverage:** rows, days (in UTC), trips, routes and gaps. For observations, choose a
  static feed to see how many trips match it.
- **Diagnosis:** the [feed check](../guides/diagnose-a-feed.md), run as a job. The latest
  report is kept.

Removing a dataset removes the catalog entry only, never your files.

## Build

Both forms take registered dataset names and register the result as `<name>.parquet`.

**Arrivals** derives real stop arrivals from vehicle positions.

**Training frame** has two modes:

| Mode | You give | Options |
|---|---|---|
| Plain | arrivals dataset | stops ahead (1 to 100, default 5), keep unlabeled rows |
| Live | observations, static feed, train days `START:END` | validation days (after the training days), rows per day, seed (42), arrival radius (30 m; 0 = interpolated crossing only) |

A live build also writes `<name>.parquet.assets/`; keep the two together. It uses one
static feed, skips positions of trips not in it, and reports how many under
`skipped.unknown_trip_pings`. It is slow on large archives.

## Agencies

An [agency file](../guides/record-a-feed.md#1-write-an-agency-file) holds the time zone,
feed URLs and arrival settings. Operators can create, edit and delete them here.

- Files are written to the first directory in `STOPTIMES_SOURCES`, else
  `./examples/agencies`. If it is not writable, the page is read-only.
- Unknown keys are rejected. Saving rewrites the YAML, so comments are lost.
- `headers`, `auth` and `serving` survive an edit even though the form does not show them.
  Viewers see `***` instead of header and auth values.
- An agency that a dataset uses cannot be deleted.

**Check** next to a feed URL fetches it and reports what it is (positions, trip updates,
alerts and their age, or the GTFS tables). It stores nothing.

## Recorder

Shows the state of each recorder from its status files. Studio does not start or stop
recorders. Set `STUDIO_SPOOL_DIR` to see spool sizes.

**Compact** moves recorded files into daily archives. It starts as a **dry run**; unticking
that **writes to the object store**, with the server's own credentials.

## Limits

- Datasets named `build` or `recorder` cannot be opened in the web app.
- A build form may need a reload to list a dataset you just registered.
