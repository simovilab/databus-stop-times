"""``python -m stoptimes.serve.databus [--once] [--cycles N]``: the prediction-engine container entry point."""

from __future__ import annotations

import argparse
import json
import logging
import sys


def build_engine(config):  # noqa: ANN001,ANN201 - kept import-light for --help
    from stoptimes.serve.databus.engine import PredictionEngine
    from stoptimes.serve.databus.resp import RedisAddress, RespClient
    from stoptimes.serve.databus.sources import ModelSource, StaticSource

    client = RespClient(RedisAddress.from_env())
    return PredictionEngine(
        config,
        client,
        ModelSource(config.model_ref),
        StaticSource(config.static_location, config.cache_dir / "static", source_id=config.source_id),
    )


def run(*, once: bool = False, cycles: int | None = None, overrides: dict | None = None) -> int:
    from stoptimes.serve.databus.engine import EngineConfig, EngineConfigError

    try:
        config = EngineConfig.from_env(**(overrides or {}))
    except (EngineConfigError, ValueError) as exc:
        print(f"prediction-engine: bad configuration: {exc}", file=sys.stderr)
        return 2
    engine = build_engine(config)
    engine.start()
    logging.getLogger("stoptimes.serve.databus").info(
        "started: model=%s static=%s suffix=%r interval=%ss horizon<=%ss uncertainty=%s",
        engine.loaded.label, config.static_location, config.key_suffix, config.interval_s,
        config.max_horizon_s, engine.uncertainty.source,
    )
    if once:
        print(json.dumps(engine.cycle(), sort_keys=True))
        return 0
    try:
        engine.run_forever(max_cycles=cycles)
    except KeyboardInterrupt:
        pass
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m stoptimes.serve.databus", description=__doc__)
    parser.add_argument("--once", action="store_true", help="one cycle, print the heartbeat payload, exit")
    parser.add_argument("--cycles", type=int, default=None, help="stop after N cycles (default: forever)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("mlflow", "urllib3", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return run(once=args.once, cycles=args.cycles)


if __name__ == "__main__":
    raise SystemExit(main())
