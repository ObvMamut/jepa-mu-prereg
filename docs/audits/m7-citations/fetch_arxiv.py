import datetime
import json
import pathlib
import re
import time
import urllib.parse
import urllib.request

out = pathlib.Path("docs/audits/m7-citations")
bib = pathlib.Path("docs/paper/references.bib").read_text()
ids = sorted(set(re.findall(r"eprint\s*=\s*\{([^}]*)\}", bib)))
print(len(ids), "ids")
UA = "citation-check/1.0 (arXiv Atom API client)"
log = []
for n in range(0, len(ids), 50):
    batch = ids[n : n + 50]
    url = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        {"id_list": ",".join(batch), "max_results": len(batch)}
    )
    if n:
        time.sleep(4)
    t = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        body = r.read()
        status = r.status
    fn = f"arxiv-batch-{n // 50 + 1:02d}.xml"
    (out / fn).write_bytes(body)
    log.append(
        {"file": fn, "utc": t, "status": status, "url": url, "ids": len(batch), "bytes": len(body)}
    )
    print(fn, status, len(body))
with open(out / "fetch-log.json", "w") as fh:
    json.dump(log, fh, indent=1)
