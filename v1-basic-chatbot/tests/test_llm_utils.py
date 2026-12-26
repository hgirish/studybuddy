from api.llm_utils import parse_json_response, normalize_llm_content
import pytest


def test_parse_plain_json():
    assert parse_json_response('{"approved": true}') == {"approved": True}


@pytest.mark.parametrize(
    "content",
    [
        '```json\n{"score": 5}\n```',
        '```\n{"score": 5}\n```',
    ],
)
def test_parse_fenced_json(content):
    assert parse_json_response(content) == {"score": 5}


def test_normalize_structured_content():
    content = [{"text": '{"cards": '}, {"text": "[]}"}]
    assert normalize_llm_content(content) == '{"cards": []}'
