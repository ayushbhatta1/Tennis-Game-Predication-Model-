"""Check every PyPI version in a pip installation report for published advisories."""
import json
import sys
from urllib.parse import quote
from urllib.request import urlopen

# Accepted advisories: (package, exact version) -> advisory IDs. Keep this short.
# Added 2026-12-28: Pillow 13.0.0 GHSA-rr9w-vmjp-9cg9 / CVE-2026-137940 (ImageMath
# INT32_MIN // -1 crash). No fixed release exists yet. Pillow arrives only through
# catboost -> matplotlib, and no repo code imports PIL or ImageMath. The entry is
# pinned to 13.0.0, so the audit fails once a newer Pillow resolves: then delete it.
ACCEPTED = {
    ("pillow", "13.0.0"): {"GHSA-rr9w-vmjp-9cg9", "CVE-2026-137940"},
}


def fetch_release(package, version):
    url = f"https://pypi.org/pypi/{quote(package, safe='')}/{quote(version, safe='')}/json"
    with urlopen(url, timeout=45) as response:
        return json.load(response)


def audit(installs, fetch=fetch_release):
    """Return the problems found; an empty list means the audit passes."""
    problems = []
    resolved = set()
    for install in installs:
        package = install["metadata"]["name"]
        # CPU wheel suffixes identify a distribution of the same upstream release.
        version = install["metadata"]["version"].split("+", 1)[0]
        key = (package.lower(), version)
        resolved.add(key)
        accepted = ACCEPTED.get(key, set())
        advisories = sorted(
            v["id"] for v in fetch(package, version)["vulnerabilities"]
            if not v.get("withdrawn") and not ({v["id"], *v.get("aliases", [])} & accepted)
        )
        if advisories:
            problems.append(f"{package} {version}: {', '.join(advisories)}")
    for package, version in sorted(set(ACCEPTED) - resolved):
        problems.append(f"{package} {version} no longer resolves: remove its ACCEPTED entry")
    return problems


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as handle:
        installs = json.load(handle)["install"]
    if not installs:
        sys.exit("Dependency resolution produced an empty report")
    problems = audit(installs)
    for problem in problems:
        print(problem)
    print(f"Checked {len(installs)} resolved distributions; {len(problems)} problem(s).")
    sys.exit(bool(problems))
