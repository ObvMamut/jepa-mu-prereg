"""Resumable downloads (jepa_mu.data.download.fetch_url), tested against a local HTTP server.

The server honours ``Range`` (206 + ``Content-Range``, 416 past the end) and can be told to cut a
response short, ignore ``Range``, or fail, so interruption and resume are exercised for real
without leaving the machine.
"""

import hashlib
import http.server
import threading
from pathlib import Path

import pytest

from jepa_mu.data.download import DownloadError, fetch_url
from jepa_mu.data.registry import IntegrityError

DATA = bytes(range(256)) * 80  # 20,480 bytes
SHA = hashlib.sha256(DATA).hexdigest()


class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # silence
        pass

    def do_GET(self):
        st = self.server.state
        rng = self.headers.get("Range")
        st["ranges"].append(rng)
        if st["status"]:
            self.send_response(st["status"])
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        data = st["data"]
        start = 0
        if rng and not st["ignore_range"]:
            start = int(rng.removeprefix("bytes=").rstrip("-"))
            if start >= len(data):
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(data)}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
        else:
            self.send_response(200)
        body = data[start:]
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        cut = st["cut"].pop(0) if st["cut"] else None
        self.wfile.write(body if cut is None else body[:cut])
        self.wfile.flush()
        self.close_connection = True


@pytest.fixture
def server():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    srv.state = {"data": DATA, "cut": [], "ranges": [], "ignore_range": False, "status": None}
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    srv.url = f"http://127.0.0.1:{srv.server_address[1]}/file.bin"
    yield srv
    srv.shutdown()
    srv.server_close()


def test_downloads_and_verifies_the_pinned_sha256(server, tmp_path):
    dest = tmp_path / "downloads" / "file.bin"
    assert fetch_url(server.url, dest, sha256=SHA, progress=False) == dest
    assert dest.read_bytes() == DATA
    assert not dest.with_name("file.bin.part").exists()
    assert server.state["ranges"] == [None]


def test_interrupted_transfer_leaves_a_part_and_the_next_call_resumes_with_range(server, tmp_path):
    dest = tmp_path / "d" / "file.bin"
    server.state["cut"] = [3000]
    with pytest.raises(DownloadError):
        fetch_url(server.url, dest, sha256=SHA, retries=0, backoff=0, progress=False)
    part = dest.with_name("file.bin.part")
    assert part.stat().st_size == 3000 and part.read_bytes() == DATA[:3000]
    assert not dest.exists()
    server.state["ranges"].clear()
    fetch_url(server.url, dest, sha256=SHA, retries=0, backoff=0, progress=False)
    assert server.state["ranges"] == ["bytes=3000-"]  # only the missing tail was requested
    assert dest.read_bytes() == DATA and hashlib.sha256(dest.read_bytes()).hexdigest() == SHA
    assert not part.exists()


def test_retries_with_exponential_backoff_and_resumes_each_time(server, tmp_path):
    server.state["cut"] = [2000, 2500]
    sleeps: list[float] = []
    dest = tmp_path / "file.bin"
    fetch_url(server.url, dest, sha256=SHA, retries=3, backoff=0.5, sleep=sleeps.append,
              progress=False)  # fmt: skip
    assert dest.read_bytes() == DATA
    assert server.state["ranges"] == [None, "bytes=2000-", "bytes=4500-"]
    # progress was made each time, so the failure counter resets: the delay does not grow
    assert sleeps == [0.5, 0.5]


def test_consecutive_failures_without_progress_back_off_exponentially_then_give_up(
    server, tmp_path
):
    server.state["status"] = 503
    sleeps: list[float] = []
    with pytest.raises(DownloadError, match="503"):
        fetch_url(server.url, tmp_path / "f.bin", retries=3, backoff=1.0, sleep=sleeps.append,
                  progress=False)  # fmt: skip
    assert sleeps == [1.0, 2.0, 4.0]
    assert len(server.state["ranges"]) == 4


def test_client_errors_are_not_retried(server, tmp_path):
    server.state["status"] = 404
    sleeps: list[float] = []
    with pytest.raises(DownloadError, match="404"):
        fetch_url(server.url, tmp_path / "f.bin", retries=5, sleep=sleeps.append, progress=False)
    assert sleeps == [] and len(server.state["ranges"]) == 1


def test_a_server_that_ignores_range_restarts_from_zero(server, tmp_path):
    dest = tmp_path / "file.bin"
    server.state["cut"] = [1000]
    with pytest.raises(DownloadError):
        fetch_url(server.url, dest, sha256=SHA, retries=0, progress=False)
    server.state["ignore_range"] = True
    fetch_url(server.url, dest, sha256=SHA, retries=0, progress=False)
    assert dest.read_bytes() == DATA  # not DATA[:1000] + DATA


def test_a_part_that_is_already_complete_is_finished_by_the_416(server, tmp_path):
    dest = tmp_path / "file.bin"
    part = dest.with_name("file.bin.part")
    part.write_bytes(DATA)  # crashed between the last byte and the rename
    fetch_url(server.url, dest, sha256=SHA, progress=False)
    assert dest.read_bytes() == DATA and not part.exists()


def test_a_corrupt_download_fails_the_sha_check_and_is_discarded(server, tmp_path):
    dest = tmp_path / "file.bin"
    server.state["data"] = DATA[:-1] + b"\x00"  # a flipped last byte, same length
    with pytest.raises(IntegrityError, match="sha256"):
        fetch_url(server.url, dest, sha256=SHA, progress=False)
    assert not dest.exists() and not dest.with_name("file.bin.part").exists()
    server.state["data"] = DATA  # the next attempt starts clean and succeeds
    fetch_url(server.url, dest, sha256=SHA, progress=False)
    assert dest.read_bytes() == DATA


def test_a_corrupt_resumed_prefix_is_caught_by_the_sha_check(server, tmp_path):
    dest = tmp_path / "file.bin"
    dest.with_name("file.bin.part").write_bytes(b"\xff" * 500)  # garbage from an earlier run
    with pytest.raises(IntegrityError, match="sha256"):
        fetch_url(server.url, dest, sha256=SHA, progress=False)
    assert not dest.exists() and not dest.with_name("file.bin.part").exists()


def test_an_existing_complete_file_is_verified_and_not_downloaded_again(server, tmp_path):
    dest = tmp_path / "file.bin"
    dest.write_bytes(DATA)
    fetch_url(server.url, dest, sha256=SHA, progress=False)
    assert server.state["ranges"] == []  # no request at all


def test_an_existing_corrupt_file_fails_the_sha_check(server, tmp_path):
    dest = tmp_path / "file.bin"
    dest.write_bytes(DATA[:-1] + b"\x00")
    with pytest.raises(IntegrityError, match="sha256"):
        fetch_url(server.url, dest, sha256=SHA, progress=False)
    assert not dest.exists()
    assert server.state["ranges"] == []


def test_without_a_pinned_sha_the_download_is_accepted_as_is(server, tmp_path):
    dest = tmp_path / "file.bin"
    fetch_url(server.url, dest, progress=False)
    assert dest.read_bytes() == DATA


def test_file_urls_work_for_offline_callers(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(DATA)
    dest = tmp_path / "out" / "src.bin"
    fetch_url(Path(src).as_uri(), dest, sha256=SHA, progress=False)
    assert dest.read_bytes() == DATA
