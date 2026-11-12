"""Container health check: is the server answering on its port?"""

import os
import sys
import urllib.error
import urllib.request

url = f"http://127.0.0.1:{os.environ.get('STUDIO_PORT', '8020')}/api/health"
try:
    urllib.request.urlopen(url, timeout=4)
except urllib.error.HTTPError as exc:
    # Token mode: 401 without a token still means the server is up.
    sys.exit(0 if exc.code < 500 else 1)
except OSError:
    sys.exit(1)
