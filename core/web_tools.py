# -*- coding: utf-8 -*-
"""
Web tools: Serper (search) + Jina Reader (visit/read URL).

Stripped-down version — only search and read_url are needed for this pipeline.
"""

import http.client
import json
import time

import requests
import urllib3

# Suppress SSL warnings for Jina Reader
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,*/*",
}


class WebTools:
    def __init__(self, serper_key: str, jina_key: str):
        self.serper_key = serper_key
        self.jina_key = jina_key
        self._sess = requests.Session()
        self._sess.headers.update(_HEADERS)

    def search(self, query: str, num: int = 5) -> list[dict]:
        """Search via Serper API. Returns list of {title, link, snippet}.

        Retries up to 3 times with exponential backoff.
        """
        last_exc: Exception | None = None
        for attempt in range(1, 4):
            try:
                conn = http.client.HTTPSConnection("google.serper.dev", timeout=15)
                conn.request(
                    "POST", "/search",
                    body=json.dumps({"q": query, "num": num}),
                    headers={
                        "X-API-KEY": self.serper_key,
                        "Content-Type": "application/json",
                    },
                )
                data = conn.getresponse().read()
                return json.loads(data).get("organic", [])
            except Exception as e:
                last_exc = e
                if attempt < 3:
                    time.sleep(1 * attempt)
                    continue
        print(f"  [Serper Error] {last_exc}")
        return []

    def read_url(self, url: str, timeout: int = 50) -> str | None:
        """Fetch URL content as markdown via Jina Reader.

        - SSL verification disabled for r.jina.ai intermittent SSL EOF errors.
        - Split connect/read timeout: connect 10s, read uses `timeout` param.
        - Up to 3 retries with exponential backoff.
        """
        connect_timeout = 10
        max_attempts = 3
        last_exc: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                resp = self._sess.get(
                    f"https://r.jina.ai/{url}",
                    headers={
                        "Authorization": f"Bearer {self.jina_key}",
                        "X-Return-Format": "markdown",
                    },
                    timeout=(connect_timeout, timeout),
                    verify=False,
                )
                if resp.status_code == 200 and len(resp.text) > 100:
                    return resp.text[:25000]
                return None
            except Exception as e:
                last_exc = e
                if attempt < max_attempts:
                    time.sleep(1.5 * attempt)
                    continue
        print(f"  [Jina Error] {last_exc}")
        return None
