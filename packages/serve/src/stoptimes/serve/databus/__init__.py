"""databus prediction engine (DATABUS_INTEGRATION §3, "O3").

Reads in-progress runs and their latest pings from databus's Redis, serves them through the same
:class:`~stoptimes.serve.live_session.LiveSession` ``val`` scores, and writes databus's five-field
``run:<id>:stop_time_updates`` projection (with a configurable key suffix, ``:shadow`` by default),
its ``:meta`` sibling and a ``prediction-engine:heartbeat``.

No Django, no redis-py: databus's key and contract modules are vendored (``vendored/``) and the
Redis client is a small stdlib RESP client (``resp``). Entry points: ``python -m
stoptimes.serve.databus`` (the container) and ``stoptimes serve --databus``.
"""
