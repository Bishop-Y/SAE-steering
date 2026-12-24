import pytest

from app.ui_client import registration_error_message


@pytest.mark.parametrize(
    ("errors", "expected"),
    [
        (
            [{"loc": ["body", "password"], "type": "too_short", "input": "123"}],
            "Пароль должен содержать не менее 8 символов.",
        ),
        (
            [
                {"loc": ["body", "username"], "type": "string_pattern_mismatch"},
                {"loc": ["body", "password"], "type": "too_short", "input": "123"},
            ],
            (
                "Допустимы только латинские буквы, цифры и знак подчёркивания.\n"
                "Пароль должен содержать не менее 8 символов."
            ),
        ),
    ],
)
def test_registration_validation_messages(errors: list[dict], expected: str) -> None:
    message = registration_error_message(errors)

    assert message == expected
    assert "123" not in message
