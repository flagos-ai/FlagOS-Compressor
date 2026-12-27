import re

import pytest

from flagos_compressor.core.validation import _DynamicGPTQRules


def previous_match(dynamic, prefix):
    for pattern, overrides in dynamic.items():
        if re.match(pattern.removeprefix("+:").removeprefix("-:"), prefix):
            return pattern, overrides
    return None


@pytest.mark.parametrize(
    "rules",
    [
        [(r"^model\.a$", {"bits": 4}), (r"^model\.b$", {"bits": 8})],
        [(r"-:^model\..*", {}), (r"+:^model\.a$", {"bits": 4})],
        [(r"+:^model\.a$", {"bits": 4}), (r"-:^model\..*", {})],
        [(r"^model\.a$", {"bits": 4}), (r"+:^model\.a$", {"bits": 8})],
        [(r"(?i)^MODEL\.A$", {"bits": 8}), (r"^model\.a$", {"bits": 4})],
        [(r"^model\.a$", {"bits": 4}), (r"^model\.a", {"bits": 8})],
    ],
)
def test_dynamic_rule_order_and_exclusion_match_previous(rules):
    names = ["model.a", "model.b", "model.ab", "other"]
    dynamic = dict(rules)
    index = _DynamicGPTQRules(dynamic, names)
    for name in names + ["unindexed"]:
        assert index.match(name) == previous_match(dynamic, name)


def test_dollar_final_newline_semantics_are_preserved():
    dynamic = {r"^model\.a$": {"bits": 4}, r"-:.*": {}}
    names = ["model.a", "model.a\n", "model.b"]
    index = _DynamicGPTQRules(dynamic, names)
    for name in names:
        assert index.match(name) == previous_match(dynamic, name)


def test_unreachable_invalid_regex_is_not_compiled():
    index = _DynamicGPTQRules({r"^model\.a$": {"bits": 4}, "[": {}}, ["model.a"])
    assert index.match("model.a") == (r"^model\.a$", {"bits": 4})


def test_exported_large_moe_table_does_not_scan_regexes(monkeypatch):
    names = [
        f"model.layers.{i // 768}.mlp.experts.{i % 768}.proj" for i in range(33024)
    ]
    dynamic = {
        f"^{re.escape(name)}$": {"bits": 4 if i % 2 else 8}
        for i, name in enumerate(names)
    }
    index = _DynamicGPTQRules(dynamic, names)

    def unexpected(*args, **kwargs):
        raise AssertionError("Literal per-module table should use indexed lookup")

    monkeypatch.setattr(re, "match", unexpected)
    for i, name in enumerate(names):
        assert index.match(name)[1] == {"bits": 4 if i % 2 else 8}
