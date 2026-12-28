"""The dependency audit accepts only the listed advisory at the listed version."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "audit_dependencies", Path(__file__).parent.parent / "scripts" / "audit_dependencies.py")
audit_dependencies = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit_dependencies)
audit = audit_dependencies.audit


def report(*pairs):
    return [{"metadata": {"name": name, "version": version}} for name, version in pairs]


def fake_pypi(advisories):
    return lambda package, version: {"vulnerabilities": advisories.get((package, version), [])}


PILLOW_ADVISORY = {"id": "GHSA-rr9w-vmjp-9cg9", "aliases": ["CVE-2026-137940"]}


def test_accepted_pillow_advisory_passes():
    pypi = fake_pypi({("Pillow", "13.0.0"): [PILLOW_ADVISORY]})
    assert audit(report(("Pillow", "13.0.0"), ("numpy", "2.0")), pypi) == []


def test_alias_reported_as_primary_id_is_also_accepted():
    pypi = fake_pypi({("pillow", "13.0.0"): [{"id": "CVE-2026-137940", "aliases": ["GHSA-rr9w-vmjp-9cg9"]}]})
    assert audit(report(("pillow", "13.0.0")), pypi) == []


def test_other_advisory_on_same_package_still_fails():
    pypi = fake_pypi({("pillow", "13.0.0"): [PILLOW_ADVISORY, {"id": "GHSA-synt-heti-c000"}]})
    assert audit(report(("pillow", "13.0.0")), pypi) == ["pillow 13.0.0: GHSA-synt-heti-c000"]


def test_advisory_on_other_package_still_fails():
    pypi = fake_pypi({("flask", "9.9"): [{"id": "GHSA-synt-heti-c001"}]})
    problems = audit(report(("pillow", "13.0.0"), ("flask", "9.9")), pypi)
    assert problems == ["flask 9.9: GHSA-synt-heti-c001"]


def test_same_advisory_on_newer_pillow_is_not_accepted_and_entry_goes_stale():
    pypi = fake_pypi({("pillow", "13.0.1"): [PILLOW_ADVISORY]})
    problems = audit(report(("pillow", "13.0.1")), pypi)
    assert problems == ["pillow 13.0.1: GHSA-rr9w-vmjp-9cg9",
                        "pillow 13.0.0 no longer resolves: remove its ACCEPTED entry"]


def test_withdrawn_advisory_is_ignored():
    pypi = fake_pypi({("numpy", "2.0"): [{"id": "GHSA-old", "withdrawn": "2026-01-01"}]})
    assert audit(report(("pillow", "13.0.0"), ("numpy", "2.0")), pypi) == []
