"""Test the XGrammar grammar compiled from the SiteDOM schema.

The fixtures follow the schema's alphabetical property order. They cover
every declared content type, representative nested objects, and invalid or
incomplete examples. Separate tests in test_schema.py use jsonschema.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest


xgrammar = pytest.importorskip("xgrammar")
_testing = pytest.importorskip("xgrammar.testing")
_is_grammar_accept_string = _testing._is_grammar_accept_string


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = PROJECT_ROOT / "configs" / "eval" / "schema.json"


@pytest.fixture(scope="module")
def schema_str() -> str:
    return SCHEMA_PATH.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def schema_obj(schema_str: str) -> dict:
    return json.loads(schema_str)


@pytest.fixture(scope="module")
def grammar(schema_str: str):
    """Grammar compiled from the schema; raises on constructs XGrammar cannot handle."""
    return xgrammar.Grammar.from_json_schema(schema_str)


def _content_type_enum(schema_obj: dict) -> list[str]:
    return schema_obj["$defs"]["DomContent"]["properties"]["type"]["enum"]


EXPECTED_CONTENT_TYPES = {
    "",
    "text",
    "img",
    "image",
    "box",
    "icon",
    "icon-fa",
    "icon-symbol",
    "icon-solid",
    "icon-brands",
    "iframe",
    "sandbox",
    "input",
    "textarea",
    "select",
    "button",
    "form",
    "video",
    "lottie",
    "section",
    "check",
    "radio",
    "inputPassword",
    "inputSearch",
    "inputFile",
    "checkbox",
    "file",
    "richText",
}


def _instance_with_type(t: str) -> str:
    return json.dumps(
        {
            "pages": [{"id": "p", "view": {"children": [], "content": {"type": t}}}],
            "symbols": [],
        }
    )


def test_schema_compiles_as_xgrammar_grammar(grammar) -> None:
    assert grammar is not None


def test_all_content_types_are_accepted(grammar, schema_obj: dict) -> None:
    enum = _content_type_enum(schema_obj)
    for t in enum:
        assert _is_grammar_accept_string(grammar, _instance_with_type(t)), (
            f"valid content.type={t!r} was rejected"
        )


def test_invalid_content_type_is_rejected(grammar) -> None:
    assert not _is_grammar_accept_string(
        grammar, _instance_with_type("totally_unknown_dom_type")
    )


def test_deeply_nested_children_accepted(grammar) -> None:
    deep: dict = {"children": [], "content": {"data": "leaf", "type": "text"}}
    for _ in range(6):
        deep = {"children": [deep], "content": {"type": "box"}}
    instance = json.dumps({"pages": [{"id": "p", "view": deep}], "symbols": []})
    assert _is_grammar_accept_string(grammar, instance)


def test_realistic_full_instance_accepted(grammar) -> None:
    """A full instance with optional sections, DomLink, value objects and symbols
    (keys alphabetical, declared vocabulary only)."""
    full = {
        "breakPoints": [{"maxWidth": 768, "name": "tablet"}],
        "colors": [{"color": "#ffffff", "name": "white"}],
        "pages": [
            {
                "id": "home",
                "name": "Home",
                "view": {
                    "children": [
                        {"children": [], "content": {"data": "Hello", "type": "text"}},
                        {
                            "children": [],
                            "content": {
                                "alt": "x",
                                "name": "hero",
                                "src": "x.png",
                                "type": "img",
                            },
                            "link": {"newTab": True, "path": "/about"},
                            "tagName": "a",
                        },
                    ],
                    "content": {"type": "box"},
                    "style": {"display": "flex"},
                    "tagName": "div",
                },
            }
        ],
        "symbols": [
            {"name": "Header", "view": {"children": [], "content": {"type": "section"}}}
        ],
    }
    assert _is_grammar_accept_string(grammar, json.dumps(full))


def test_extended_vocabulary_and_features_accepted(grammar) -> None:
    """Exercise string-valued renderIf and optional symbols with less common types."""
    instance = {
        "pages": [
            {
                "id": "p",
                "position": {"x": 0},
                "view": {
                    "children": [
                        {"children": [], "content": {"data": "x", "type": "richText"}},
                        {
                            "children": [],
                            "content": {
                                "fill": 1,
                                "type": "checkbox",
                                "weight": "bold",
                            },
                        },
                        {
                            "children": [],
                            "content": {"lottie": {"src": "a.json"}, "type": "file"},
                        },
                    ],
                    "content": {"type": "box"},
                    "renderIf": "boolean1.value",
                },
            }
        ]
    }
    assert _is_grammar_accept_string(grammar, json.dumps(instance))


def test_content_type_enum_is_exactly_expected(schema_obj: dict) -> None:
    """An independent set catches renames that preserve the enum size."""
    assert set(_content_type_enum(schema_obj)) == EXPECTED_CONTENT_TYPES


def test_truncated_valid_instance_is_rejected(grammar) -> None:
    """Acceptance requires a complete object, even when the prefix is valid."""
    valid = _instance_with_type("text")
    assert _is_grammar_accept_string(grammar, valid)
    assert not _is_grammar_accept_string(grammar, valid[:-1])


def test_think_structural_tag_enforces_enum(schema_obj: dict) -> None:
    """An alternative grammar with a reasoning prefix still enforces content.type.

    The reported SGLang schema runs pass the JSON schema directly.
    """
    st = pytest.importorskip("xgrammar.structural_tag")
    tag = st.StructuralTag(
        type="structural_tag",
        format=st.SequenceFormat(
            type="sequence",
            elements=[
                st.SequenceFormat(
                    type="sequence",
                    elements=[
                        st.TagFormat(
                            type="tag",
                            begin="",
                            content=st.AnyTextFormat(type="any_text"),
                            end="</think>",
                        ),
                        st.ConstStringFormat(type="const_string", value="\n\n"),
                    ],
                ),
                st.JSONSchemaFormat(type="json_schema", json_schema=schema_obj),
            ],
        ),
    )
    think_grammar = xgrammar.Grammar.from_structural_tag(tag.model_dump_json())

    def doc(t: str) -> str:
        return "<think>reasoning</think>\n\n" + _instance_with_type(t)

    assert _is_grammar_accept_string(think_grammar, doc("text"))
    assert not _is_grammar_accept_string(think_grammar, doc("totally_unknown_dom_type"))
