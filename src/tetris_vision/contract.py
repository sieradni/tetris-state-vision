"""Public contract constants: the tool name, the API version and the document schemas.

This module imports nothing that needs the optional `train` extra, so a base
install can read what a document will say before it installs torch. The values
here are the ones a consumer pins against:

- `API_VERSION` is the Python surface (`tetris_vision.api`) and changes only when
  a function is removed, renamed or changes meaning.
- `DOCUMENT_SCHEMA` is the JSON document `read` writes (docs/READ_TOOL.md section 6).
- `SCHEMA_VERSION` in `tetris_vision.state` is the `state` object inside it.

The version policy and the release steps are in docs/RELEASES.md.
"""

TOOL = "tetris-state-vision"
API_VERSION = "1.0"
DOCUMENT_SCHEMA = "1.4"
