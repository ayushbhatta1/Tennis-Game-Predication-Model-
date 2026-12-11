"""Check every PyPI version in a pip installation report for published advisories."""
import json
import sys
from urllib.parse import quote
from urllib.request import urlopen

with open(sys.argv[1], encoding="utf-8") as handle:
    installs = json.load(handle)["install"]
if not installs:
    sys.exit("Dependency resolution produced an empty report")

findings = 0
for install in installs:
    package = install["metadata"]["name"]
    # CPU wheel suffixes identify a distribution of the same upstream release.
    version = install["metadata"]["version"].split("+", 1)[0]
    url = f"https://pypi.org/pypi/{quote(package, safe='')}/{quote(version, safe='')}/json"
    with urlopen(url, timeout=45) as response:
        release = json.load(response)
    advisories = sorted(v["id"] for v in release["vulnerabilities"] if not v.get("withdrawn"))
    if advisories:
        findings += 1
        print(f"{package} {version}: {', '.join(advisories)}")
print(f"Checked {len(installs)} resolved distributions; {findings} with a published advisory.")
sys.exit(bool(findings))
