"""Parse every branch marker in the drafts with build.py's own parser. Writes nothing."""
import importlib.util, re, sys, collections
root = sys.argv[1]
spec = importlib.util.spec_from_file_location("build", f"{root}/docs/paper/latex/build.py")
b = importlib.util.module_from_spec(spec); sys.modules["build"] = b; spec.loader.exec_module(b)
for name in ["introduction", "abstract", "discussion", "conclusion"]:
    kinds = collections.Counter(); bad = []
    for i, line in enumerate(open(f"{root}/docs/paper/drafts/{name}.md", encoding="utf-8"), 1):
        m = b.MARKER_LINE.match(line)
        if not m:
            m2 = re.match(r"^(\s*(?:[-*+]|\d+[.)])\s+)<!--\s*(?P<spec>[BU]\d.*?)\s*-->", line)
            if not m2: continue
            m = m2
        mk = b.parse_marker(m.group("spec"))
        if mk is None: bad.append((i, line.strip())); continue
        kinds[(mk.kind, ",".join(sorted(mk.ids)))] += 1
        unknown = sorted(set(mk.ids) - set(b.BRANCHES))
        if unknown: kinds[("not in BRANCHES", ",".join(unknown))] += 1
    print(name, dict(sorted(kinds.items())), "unparsed:", bad)
