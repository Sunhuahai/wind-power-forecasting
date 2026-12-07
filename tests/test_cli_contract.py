from inspect import Parameter, signature
from typing import get_type_hints

from windpower.cli import app


def test_optional_boolean_options_have_python_boolean_defaults():
    for command in app.registered_commands:
        callback = command.callback
        annotations = get_type_hints(callback)
        for name, parameter in signature(callback).parameters.items():
            if annotations.get(name) is bool and parameter.default is not Parameter.empty:
                assert type(parameter.default) is bool, f"{callback.__name__}.{name}"
