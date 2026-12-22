"""Publish only explicitly registered functions and check every call locally."""
import json

from jsonschema import Draft202012Validator

from ..spec_validation import check_numbers, unique_object


class Registry:
    def __init__(self):
        self._tools = {}

    def register(self, fn, description, properties=None, required=()):
        schema = dict(type="object", properties=properties or {}, required=list(required),
                      additionalProperties=False)
        definition = dict(name=fn.__name__, description=description, parameters=schema)
        self._tools[fn.__name__] = (fn, definition, Draft202012Validator(schema))

    def definitions(self):
        return [dict(type="function", function=definition)
                for _, definition, _ in self._tools.values()]

    def execute(self, name, arguments):
        if name not in self._tools:
            raise ValueError("Unknown tool")
        if not isinstance(arguments, str) or len(arguments) > 32000:
            raise ValueError("Expected JSON arguments up to 32000 characters")
        args = json.loads(arguments, object_pairs_hook=unique_object)
        check_numbers(args)
        fn, _, validator = self._tools[name]
        error = next(validator.iter_errors(args), None)
        if error:
            raise ValueError(error.message[:400])
        return fn(**args)
