from http.client import IncompleteRead
from pathlib import Path
import tempfile
import unittest

from game.llm import downloader


class FakeHeaders(dict):
    def get(self, key, default=None):
        return super().get(key, default)


class FakeResponse:
    status = 206

    def __init__(self, chunks, headers):
        self._chunks = list(chunks)
        self.headers = FakeHeaders(headers)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self, size):
        del size
        if not self._chunks:
            return b""
        item = self._chunks.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class ResumableDownloadTests(unittest.TestCase):
    def test_download_resumes_after_incomplete_read(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "model.gguf.part"
            calls = []

            def fake_urlopen(req, timeout):
                del timeout
                range_header = req.headers.get("Range")
                calls.append(range_header)
                if len(calls) == 1:
                    return FakeResponse(
                        [b"abc", IncompleteRead(b"", 10)],
                        {"Content-Length": "10"},
                    )
                self.assertEqual(range_header, "bytes=3-")
                return FakeResponse(
                    [b"defghij"],
                    {"Content-Range": "bytes 3-9/10", "Content-Length": "7"},
                )

            original = downloader.request.urlopen
            downloader.request.urlopen = fake_urlopen
            try:
                downloader._download_url_resumable("https://example.test/model.gguf", target, max_attempts=2)
            finally:
                downloader.request.urlopen = original

            self.assertEqual(target.read_bytes(), b"abcdefghij")
            self.assertEqual(calls, [None, "bytes=3-"])


if __name__ == "__main__":
    unittest.main()
