"""Check representative valid and invalid SiteDOM objects against the JSON schema."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = PROJECT_ROOT / "configs" / "eval" / "schema.json"


@pytest.fixture(scope="module")
def schema() -> dict:
    """Load the SiteDOM SiteData JSON Schema."""
    with open(SCHEMA_PATH, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def validator(schema: dict) -> jsonschema.protocols.Validator:
    """Build a Draft 2020-12 validator."""
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema)


def test_missing_pages_is_rejected(
    validator: jsonschema.protocols.Validator,
) -> None:
    """Verify the instance is rejected when the required key `pages` is absent."""
    invalid = {"symbols": []}
    # Match on the validator kind: a message substring is brittle to jsonschema
    # wording changes and to unrelated errors.
    required_errors = [
        e for e in validator.iter_errors(invalid) if e.validator == "required"
    ]
    assert required_errors, "no required violation detected"
    assert any("pages" in e.message for e in required_errors)


def test_symbols_is_optional(
    validator: jsonschema.protocols.Validator,
) -> None:
    # symbols is optional in real data (21/1251 outputs omit it); only pages is required.
    assert not list(validator.iter_errors({"pages": []}))


def test_unknown_content_type_is_rejected(
    validator: jsonschema.protocols.Validator,
) -> None:
    invalid = {
        "pages": [
            {
                "id": "p",
                "view": {
                    "content": {"type": "totally_unknown_dom_type"},
                    "children": [],
                },
            }
        ],
        "symbols": [],
    }
    errors = list(validator.iter_errors(invalid))
    assert any("enum" in e.validator for e in errors), (
        "no enum violation detected: " + str([e.message for e in errors])
    )


def test_known_content_types_pass(
    validator: jsonschema.protocols.Validator,
    schema: dict,
) -> None:
    """Test every content type declared by the schema."""
    enum = schema["$defs"]["DomContent"]["properties"]["type"]["enum"]
    assert len(enum) == 28  # pinned so schema/enum drift is noticed
    for t in enum:
        instance = {
            "pages": [
                {
                    "id": "p",
                    "view": {
                        "content": {"type": t},
                        "children": [],
                    },
                }
            ],
            "symbols": [],
        }
        errors = list(validator.iter_errors(instance))
        assert not errors, f"type={t!r} was rejected: {[e.message for e in errors]}"


def test_deeply_nested_children_pass(
    validator: jsonschema.protocols.Validator,
) -> None:
    """Verify deep children recursion validates (3 levels)."""
    nested = {
        "pages": [
            {
                "id": "p",
                "view": {
                    "content": {"type": "box"},
                    "children": [
                        {
                            "content": {"type": "box"},
                            "children": [
                                {
                                    "content": {"type": "text", "data": "hello"},
                                    "children": [],
                                }
                            ],
                        }
                    ],
                },
            }
        ],
        "symbols": [],
    }
    errors = list(validator.iter_errors(nested))
    assert not errors, f"recursive validation failed: {[e.message for e in errors]}"


def test_unknown_structural_key_is_rejected(
    validator: jsonschema.protocols.Validator,
) -> None:
    """Check that additionalProperties is false for structural DomNode objects."""
    invalid = {
        "pages": [
            {
                "id": "p",
                "view": {
                    "content": {"type": "box"},
                    "children": [],
                    "not_a_real_dom_field": 1,
                },
            }
        ],
        "symbols": [],
    }
    errors = list(validator.iter_errors(invalid))
    assert any("additionalProperties" in e.validator for e in errors), (
        "no additionalProperties violation detected: "
        + str([e.message for e in errors])
    )


def test_unknown_root_key_is_rejected(
    validator: jsonschema.protocols.Validator,
) -> None:
    """Verify the root object is closed (additionalProperties:false)."""
    invalid = {"pages": [], "not_a_real_root_field": 1}
    errors = list(validator.iter_errors(invalid))
    assert any("additionalProperties" in e.validator for e in errors), (
        "no additionalProperties violation detected: "
        + str([e.message for e in errors])
    )


def test_value_object_keys_are_unconstrained(
    validator: jsonschema.protocols.Validator,
) -> None:
    """Verify style / attrs value objects accept arbitrary keys.

    Value details stay unconstrained (additionalProperties:true) so the schema
    never rejects valid output over CSS / attribute key names it has not seen.
    """
    instance = {
        "pages": [
            {
                "id": "p",
                "view": {
                    "content": {"type": "box"},
                    "children": [],
                    "style": {"--custom-var": "1px", "anyCssKey": "value"},
                    "attrs": {"data-arbitrary": "x", "whatever": 1},
                },
            }
        ],
        "symbols": [],
    }
    assert not list(validator.iter_errors(instance))


def test_content_fill_accepts_number_and_string(
    validator: jsonschema.protocols.Validator,
) -> None:
    """Verify content.fill accepts both number and string (type: [number, string])."""
    for fill in (1, "red"):
        instance = {
            "pages": [
                {
                    "id": "p",
                    "view": {
                        "content": {"type": "icon", "fill": fill},
                        "children": [],
                    },
                }
            ],
            "symbols": [],
        }
        errors = list(validator.iter_errors(instance))
        assert not errors, f"fill={fill!r} was rejected: {[e.message for e in errors]}"


def test_known_slot_value_passes(
    validator: jsonschema.protocols.Validator,
) -> None:
    """Verify the declared slot enum members ('before' / 'after') validate."""
    for slot in ("before", "after"):
        instance = {
            "pages": [
                {
                    "id": "p",
                    "view": {
                        "content": {"type": "box"},
                        "children": [],
                        "slot": slot,
                    },
                }
            ],
            "symbols": [],
        }
        errors = list(validator.iter_errors(instance))
        assert not errors, f"slot={slot!r} was rejected: {[e.message for e in errors]}"


def test_unknown_slot_value_is_rejected(
    validator: jsonschema.protocols.Validator,
) -> None:
    """Verify an out-of-enum slot value raises an enum violation."""
    invalid = {
        "pages": [
            {
                "id": "p",
                "view": {
                    "content": {"type": "box"},
                    "children": [],
                    "slot": "middle",
                },
            }
        ],
        "symbols": [],
    }
    errors = list(validator.iter_errors(invalid))
    assert any("enum" in e.validator for e in errors), (
        "no enum violation detected: " + str([e.message for e in errors])
    )
