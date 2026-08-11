import json
from typing import Any


SCALAR_TYPES = (str, int, float, bool, type(None))
TYPE_NAMES = {"str", "int", "float", "bool", "null", "json"}
HYBRID_PREAMBLE = (
    "# typed TSV; dotted headers are nested fields; named sections are arrays"
)


def to_minified_json(data: Any) -> str:
    return json.dumps(
        data,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _safe_key(key: Any) -> bool:
    """
    V0.7 keeps dotted paths deliberately simple and human-readable.

    Keys containing path/header delimiters fall back to JSON rather than
    inventing another escaping language.
    """
    return (
        isinstance(key, str)
        and key != ""
        and not any(ch in key for ch in (".", ":", "\t", "\n", "\r", "\\"))
    )


def _infer_type(values: list[Any]) -> str:
    kinds = set()

    for value in values:
        if value is None:
            kinds.add("null")
        elif isinstance(value, bool):
            kinds.add("bool")
        elif isinstance(value, int):
            kinds.add("int")
        elif isinstance(value, float):
            kinds.add("float")
        else:
            kinds.add("str")

    return next(iter(kinds)) if len(kinds) == 1 else "json"


def _escape_string(value: str) -> str:
    return (
        value
        .replace("\\", "\\\\")
        .replace("\t", "\\t")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
    )


def _unescape_string(value: str) -> str:
    out = []
    i = 0

    while i < len(value):
        if value[i] != "\\":
            out.append(value[i])
            i += 1
            continue

        if i + 1 >= len(value):
            raise ValueError("dangling escape in typed TSV string")

        code = value[i + 1]
        mapping = {
            "\\": "\\",
            "t": "\t",
            "n": "\n",
            "r": "\r",
        }

        if code not in mapping:
            raise ValueError(f"invalid typed TSV escape: \\{code}")

        out.append(mapping[code])
        i += 2

    return "".join(out)


def _encode_cell(value: Any, type_name: str) -> str:
    if type_name == "str":
        return _escape_string(str(value))

    if type_name == "int":
        return str(value)

    if type_name == "float":
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

    if type_name == "bool":
        return "true" if value else "false"

    if type_name == "null":
        return "\\N"

    if type_name == "json":
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

    raise ValueError(f"unsupported typed TSV type: {type_name}")


def _decode_cell(value: str, type_name: str) -> Any:
    if type_name == "str":
        return _unescape_string(value)

    if type_name == "int":
        parsed = int(value)
        if str(parsed) != value and value not in {f"+{parsed}", f"-{abs(parsed)}"}:
            # int() accepts whitespace and a few forms we never emit.
            # Validation should reject malformed candidates rather than guess.
            if value.strip() != value:
                raise ValueError("invalid int cell")
        return parsed

    if type_name == "float":
        parsed = json.loads(value)
        if not isinstance(parsed, (int, float)) or isinstance(parsed, bool):
            raise ValueError("invalid float cell")
        return float(parsed)

    if type_name == "bool":
        if value == "true":
            return True
        if value == "false":
            return False
        raise ValueError("invalid bool cell")

    if type_name == "null":
        if value != "\\N":
            raise ValueError("invalid null cell")
        return None

    if type_name == "json":
        return json.loads(value)

    raise ValueError(f"unsupported typed TSV type: {type_name}")


def _flatten_object(
    obj: dict[str, Any],
    prefix: str = "",
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """
    Flatten scalar leaves to dotted paths and collect complex leaves.

    Returns (scalars, complex_values, safe_paths).
    Empty objects are preserved as compact-JSON complex leaves.
    """
    flat: dict[str, Any] = {}
    complex_values: dict[str, Any] = {}

    if not obj and prefix:
        complex_values[prefix] = {}
        return flat, complex_values, True

    for key, value in obj.items():
        if not _safe_key(key):
            return {}, {}, False

        path = f"{prefix}.{key}" if prefix else key

        if isinstance(value, dict):
            child_flat, child_complex, safe = _flatten_object(value, path)
            if not safe:
                return {}, {}, False
            flat.update(child_flat)
            complex_values.update(child_complex)
        elif isinstance(value, list):
            complex_values[path] = value
        elif isinstance(value, SCALAR_TYPES):
            flat[path] = value
        else:
            # JSON-like input should normally never reach this branch.
            complex_values[path] = value

    return flat, complex_values, True


def _flatten_table_rows(
    rows: Any,
) -> tuple[list[dict[str, Any]], list[str]] | None:
    if not isinstance(rows, list) or not rows:
        return None

    if not all(isinstance(row, dict) for row in rows):
        return None

    flattened = []
    fields: list[str] | None = None
    field_set: set[str] | None = None

    for row in rows:
        flat, complex_values, safe = _flatten_object(row)

        # Arrays/irregular leaves inside a row make the whole array ineligible
        # for TSV in V0.7. The compiler will safely keep it as JSON.
        if not safe or complex_values:
            return None

        if fields is None:
            fields = list(flat.keys())
            field_set = set(fields)
        elif set(flat.keys()) != field_set:
            # Missing vs null must remain distinguishable. Do not invent cells.
            return None

        flattened.append(flat)

    return flattened, (fields or [])


def is_tsv_eligible_array(value: Any) -> bool:
    return _flatten_table_rows(value) is not None


def array_to_typed_tsv(rows: list[dict[str, Any]]) -> str | None:
    prepared = _flatten_table_rows(rows)
    if prepared is None:
        return None

    flattened, fields = prepared
    if not fields:
        return None

    types = {
        field: _infer_type([row[field] for row in flattened])
        for field in fields
    }

    lines = [
        "\t".join(f"{field}:{types[field]}" for field in fields)
    ]

    for row in flattened:
        lines.append(
            "\t".join(
                _encode_cell(row[field], types[field])
                for field in fields
            )
        )

    return "\n".join(lines)


def _split_typed_header(header: str) -> list[tuple[str, str]]:
    columns = []

    for token in header.split("\t"):
        if ":" not in token:
            raise ValueError("typed TSV header is missing type")

        field, type_name = token.rsplit(":", 1)

        if not field or type_name not in TYPE_NAMES:
            raise ValueError("invalid typed TSV header")

        # Paths emitted by V0.7 are dot-separated safe keys.
        if any(not _safe_key(part) for part in field.split(".")):
            raise ValueError("unsafe typed TSV field path")

        columns.append((field, type_name))

    if not columns:
        raise ValueError("empty typed TSV header")

    return columns


def _set_path(root: dict[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    cursor = root

    for part in parts[:-1]:
        existing = cursor.get(part)
        if existing is None:
            child = {}
            cursor[part] = child
            cursor = child
        elif isinstance(existing, dict):
            cursor = existing
        else:
            raise ValueError("path collision while restoring hybrid TSV")

    leaf = parts[-1]
    if leaf in cursor:
        raise ValueError("duplicate path while restoring hybrid TSV")

    cursor[leaf] = value


def typed_tsv_to_array(text: str) -> list[dict[str, Any]]:
    lines = text.splitlines()
    if not lines:
        raise ValueError("empty typed TSV table")

    columns = _split_typed_header(lines[0])
    rows = []

    for line in lines[1:]:
        cells = line.split("\t")
        if len(cells) != len(columns):
            raise ValueError("typed TSV column count mismatch")

        row: dict[str, Any] = {}
        for (field, type_name), raw in zip(columns, cells):
            _set_path(row, field, _decode_cell(raw, type_name))
        rows.append(row)

    return rows


def _render_hybrid_dict(data: dict[str, Any]) -> tuple[str, list[dict]] | None:
    flat, complex_values, safe = _flatten_object(data)
    if not safe:
        return None

    blocks = []
    regions = []

    if flat:
        scalar_lines = []
        for path, value in flat.items():
            type_name = _infer_type([value])
            scalar_lines.append(
                f"{path}:{type_name}\t{_encode_cell(value, type_name)}"
            )
        blocks.append("\n".join(scalar_lines))

    for path, value in complex_values.items():
        table = array_to_typed_tsv(value) if isinstance(value, list) else None

        if table is not None:
            header = table.splitlines()[0]
            columns = len(_split_typed_header(header))
            blocks.append(f"{path}:\n{table}")
            regions.append(
                {
                    "path": "$." + path,
                    "kind": "typed_tsv",
                    "rows": len(value),
                    "columns": columns,
                    "applied": True,
                    "valid": True,
                }
            )
        else:
            blocks.append(
                f"{path}:\n"
                + json.dumps(
                    value,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )

    if not blocks:
        return None

    return HYBRID_PREAMBLE + "\n" + "\n\n".join(blocks), regions


def data_to_hybrid_tsv(data: Any) -> tuple[str, list[dict]] | None:
    """
    Compile informational JSON to a familiar hybrid representation.

    - root homogeneous arrays -> typed TSV
    - nested scalar objects -> dotted paths
    - homogeneous nested arrays -> named typed-TSV sections
    - irregular arrays/objects -> compact JSON fallback
    """
    table = array_to_typed_tsv(data) if isinstance(data, list) else None
    if table is not None:
        columns = len(_split_typed_header(table.splitlines()[0]))
        return (
            HYBRID_PREAMBLE + "\n" + table,
            [
                {
                    "path": "$",
                    "kind": "typed_tsv",
                    "rows": len(data),
                    "columns": columns,
                    "applied": True,
                    "valid": True,
                }
            ],
        )

    if isinstance(data, dict):
        return _render_hybrid_dict(data)

    return None


def _strip_preamble(text: str) -> str:
    if text == HYBRID_PREAMBLE:
        return ""
    prefix = HYBRID_PREAMBLE + "\n"
    if not text.startswith(prefix):
        raise ValueError("missing typed TSV preamble")
    return text[len(prefix):]


def hybrid_tsv_to_data(text: str, root_is_list: bool = False) -> Any:
    body = _strip_preamble(text)

    if root_is_list:
        return typed_tsv_to_array(body)

    result: dict[str, Any] = {}
    if not body:
        return result

    blocks = body.split("\n\n")

    for block in blocks:
        lines = block.splitlines()
        if not lines:
            continue

        first = lines[0]

        # Named complex section: path:\n<table-or-json>
        if first.endswith(":") and "\t" not in first:
            path = first[:-1]
            if not path:
                raise ValueError("empty hybrid section path")
            if any(not _safe_key(part) for part in path.split(".")):
                raise ValueError("unsafe hybrid section path")
            if len(lines) < 2:
                raise ValueError("empty hybrid section")

            payload = "\n".join(lines[1:])
            stripped = payload.lstrip()
            if stripped.startswith("[") or stripped.startswith("{"):
                value = json.loads(payload)
            else:
                value = typed_tsv_to_array(payload)

            _set_path(result, path, value)
            continue

        # Scalar block: one or more path:type<TAB>value lines.
        for line in lines:
            if "\t" not in line:
                raise ValueError("invalid hybrid scalar line")

            typed_path, raw = line.split("\t", 1)
            if ":" not in typed_path:
                raise ValueError("hybrid scalar path is missing type")

            path, type_name = typed_path.rsplit(":", 1)
            if type_name not in TYPE_NAMES:
                raise ValueError("invalid hybrid scalar type")
            if any(not _safe_key(part) for part in path.split(".")):
                raise ValueError("unsafe hybrid scalar path")

            _set_path(result, path, _decode_cell(raw, type_name))

    return result


def validate_hybrid_tsv(original: Any, candidate: str) -> bool:
    try:
        restored = hybrid_tsv_to_data(
            candidate,
            root_is_list=isinstance(original, list),
        )
    except Exception:
        return False

    return canonical_json(restored) == canonical_json(original)
