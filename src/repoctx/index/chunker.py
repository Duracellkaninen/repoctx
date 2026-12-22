"""Splits source files into chunks along symbols, using tree-sitter.

- Functions, methods and types become one chunk each, with the comments and decorators above them.
- A class chunk is an outline: its own code, with each method reduced to its signature. The methods
  are chunks of their own that start with the class's signature line.
- Code between symbols (constants, module docstrings, registrations) becomes `module` chunks.
  Imports and license headers are left out.
- Chunks over 120 lines are split at blank lines. Files without symbols are cut into windows.

Line numbers are 1-based and always refer to the original file.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from functools import cache

import tree_sitter as ts
import tree_sitter_go
import tree_sitter_javascript
import tree_sitter_python
import tree_sitter_typescript

# Raise when the chunks or their terms change: existing indexes are then rebuilt.
CHUNKER_VERSION = 1

MAX_LINES = 120
MIN_SPLIT_LINES = 60  # look for a blank line between here and MAX_LINES
WINDOW_LINES = 80
WINDOW_OVERLAP = 10

_LANGUAGES = {
    "python": tree_sitter_python.language,
    "go": tree_sitter_go.language,
    "typescript": tree_sitter_typescript.language_typescript,
    "tsx": tree_sitter_typescript.language_tsx,
    "javascript": tree_sitter_javascript.language,
}
_IDENTIFIER_TYPES = {
    "python": ("identifier",),
    "go": ("identifier", "field_identifier", "type_identifier", "package_identifier"),
    "typescript": (
        "identifier",
        "property_identifier",
        "private_property_identifier",
        "shorthand_property_identifier",
        "type_identifier",
    ),
    "javascript": (
        "identifier",
        "property_identifier",
        "private_property_identifier",
        "shorthand_property_identifier",
    ),
}
_IDENTIFIER_TYPES["tsx"] = _IDENTIFIER_TYPES["typescript"]

_IMPORTS = {
    "import_statement",
    "import_from_statement",
    "future_import_statement",
    "import_declaration",
    "package_clause",
}
_LICENSE_RE = re.compile(r"copyright|licen[sc]e|permission is hereby granted", re.IGNORECASE)
# Blocks that don't make a scope of their own: definitions inside still belong to the parent.
_TRANSPARENT = {
    "if_statement",
    "elif_clause",
    "else_clause",
    "try_statement",
    "except_clause",
    "finally_clause",
    "with_statement",
    "block",
    "ambient_declaration",
    "expression_statement",
}
_FUNCTIONS = {
    "function_definition",
    "function_declaration",
    "generator_function_declaration",
    "function_signature",
    "method_definition",
}
_CLASSES = {"class_definition", "class_declaration", "abstract_class_declaration", "class"}
_TYPES = {
    "interface_declaration": "interface",
    "type_alias_declaration": "type",
    "enum_declaration": "enum",
    "type_alias_statement": "type",
}
_FUNCTION_VALUES = {"arrow_function", "function_expression", "generator_function", "class"}


@dataclass(frozen=True)
class Definition:
    name: str  # bare name, e.g. `match`
    qualified: str  # with its class or namespace, e.g. `TrieRouter.match`
    kind: str
    line: int


@dataclass(frozen=True)
class Chunk:
    start_line: int
    end_line: int
    kind: str
    text: str
    symbol: str | None = None
    part: int = 0  # 0, 1, ... when a symbol is split
    definitions: tuple[Definition, ...] = ()

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


@dataclass
class ParsedFile:
    chunks: list[Chunk] = field(default_factory=list)
    identifiers: Counter[str] = field(default_factory=Counter)  # name -> times it occurs
    lines: int = 0
    has_errors: bool = False


@dataclass
class _Item:
    """A symbol: the rows it covers (0-based, inclusive), and its members if it's a class."""

    start: int  # including the comments above
    code_start: int  # the first row of the declaration itself
    end: int
    signature_end: int
    definition: Definition
    members: list[_Item] = field(default_factory=list)
    context: tuple[str, ...] = ()  # signature lines of the classes around it


@cache
def _parser(grammar: str) -> ts.Parser:
    return ts.Parser(ts.Language(_LANGUAGES[grammar]()))


@cache
def _identifier_query(grammar: str) -> ts.Query:
    pattern = "[" + " ".join(f"({t})" for t in _IDENTIFIER_TYPES[grammar]) + "] @id"
    return ts.Query(ts.Language(_LANGUAGES[grammar]()), pattern)


def parse_file(data: bytes, grammar: str) -> ParsedFile:
    text = data.decode("utf-8-sig", "replace").replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    if lines and not lines[-1]:
        lines.pop()
    out = ParsedFile(lines=len(lines))
    if not text.strip():
        return out
    root = _parser(grammar).parse(text.encode("utf-8")).root_node
    out.has_errors = root.has_error
    captured = ts.QueryCursor(_identifier_query(grammar)).captures(root).get("id", [])
    out.identifiers = Counter(_text(n) for n in captured)

    items = _merge_overloads(list(_items(root, (), ())))
    if not items:
        variables = tuple(_variables(root, ()))
        out.chunks = _windows(lines, variables)
        return out
    for item in items:
        out.chunks += _item_chunks(item, lines)
    out.chunks += _module_chunks(root, items, lines)
    out.chunks.sort(key=lambda c: (c.start_line, c.part))
    return out


# ---------------------------------------------------------------- finding symbols


def _text(node: ts.Node) -> str:
    return (node.text or b"").decode("utf-8", "replace")


def _rows(node: ts.Node) -> tuple[int, int]:
    start, end = node.start_point.row, node.end_point.row
    if node.end_point.column == 0 and end > start:
        end -= 1  # ends with the newline of the row before
    return start, end


def _unwrap(node: ts.Node) -> ts.Node:
    """The declaration inside a decorator or `export`."""
    if node.type in ("decorated_definition", "export_statement"):
        for name in ("definition", "declaration", "value"):
            if inner := node.child_by_field_name(name):
                return inner
    return node


def _items(
    parent: ts.Node, scope: tuple[str, ...], context: tuple[str, ...], in_class: bool = False
) -> Iterator[_Item]:
    for outer in parent.named_children:
        node = _unwrap(outer)
        if node.type in _TRANSPARENT:
            if node.type == "expression_statement" and (found := _assigned_function(node)):
                yield _item(outer, node, found[0], scope, "function", context, found[1])
            else:
                yield from _items(node, scope, context, in_class)
        elif node.type in _CLASSES:
            name = _name(node) or "default"
            item = _item(outer, node, name, scope, "class", context)
            if body := node.child_by_field_name("body"):
                signature = _signature_line(node)
                item.members = _merge_overloads(
                    list(_items(body, (*scope, name), (*context, signature), in_class=True))
                )
            yield item
        elif node.type in _FUNCTIONS:
            kind = "method" if in_class else "function"
            yield _item(outer, node, _name(node) or "default", scope, kind, context)
        elif node.type == "method_declaration":  # Go
            receiver = _receiver_type(node)
            yield _item(outer, node, _name(node) or "?", (*scope, receiver), "method", context)
        elif node.type == "type_declaration":  # Go, possibly a group
            specs = [c for c in node.named_children if c.type in ("type_spec", "type_alias")]
            for spec in specs:
                around = outer if len(specs) == 1 else spec
                yield _item(around, spec, _name(spec) or "?", scope, _go_kind(spec), context)
        elif node.type in _TYPES:
            yield _item(outer, node, _name(node) or "?", scope, _TYPES[node.type], context)
        elif node.type in ("internal_module", "module"):  # namespace X {} / declare module 'x' {}
            name = (_name(node) or "").strip("'\"")
            if body := node.child_by_field_name("body"):
                yield from _items(body, (*scope, name) if name else scope, context)
        elif node.type in ("public_field_definition", "field_definition"):
            if (value := node.child_by_field_name("value")) and value.type in _FUNCTION_VALUES:
                name = _name(node) or _text(node.child_by_field_name("property") or node)
                yield _item(outer, node, name, scope, "method", context, value)
        elif node.type in ("lexical_declaration", "variable_declaration"):
            declarators = [c for c in node.named_children if c.type == "variable_declarator"]
            if len(declarators) == 1 and (value := _function_value(declarators[0])):
                name = _name(declarators[0]) or "?"
                yield _item(outer, node, name, scope, "function", context, value)
        elif node.type in ("arrow_function", "function_expression") and outer is not node:
            yield _item(outer, node, _name(node) or "default", scope, "function", context)


def _item(
    outer: ts.Node,
    node: ts.Node,
    name: str,
    scope: tuple[str, ...],
    kind: str,
    context: tuple[str, ...],
    value: ts.Node | None = None,
) -> _Item:
    code_start, end = _rows(outer)
    body = (value or node).child_by_field_name("body")
    if body is None:
        signature_end = code_start
    elif body.start_point.row > node.start_point.row and body.type == "block":
        # Python: the block starts below the signature. Go: `{` is on its last row.
        opens_on_row = _text(body).startswith("{")
        signature_end = body.start_point.row - (0 if opens_on_row else 1)
    else:
        signature_end = body.start_point.row
    line = node.start_point.row + 1
    return _Item(
        start=_comment_start(outer, code_start),
        code_start=code_start,
        end=end,
        signature_end=min(signature_end, end),
        definition=Definition(name, ".".join((*scope, name)), kind, line),
        context=context,
    )


def _comment_start(node: ts.Node, row: int) -> int:
    """The first row of the comments directly above a node (no blank line in between)."""
    prev = node.prev_named_sibling
    while prev is not None and prev.type == "comment":
        start, end = _rows(prev)
        before = prev.prev_named_sibling
        trailing = (
            before is not None and before.end_point.row == start and _rows(before)[1] == start
        )
        if end != row - 1 or trailing:
            break
        row, prev = start, before
    return row


def _name(node: ts.Node) -> str | None:
    n = node.child_by_field_name("name")
    return _text(n) if n is not None else None


def _signature_line(node: ts.Node) -> str:
    return _text(node).split("\n", 1)[0].rstrip()


def _receiver_type(node: ts.Node) -> str:
    receiver = node.child_by_field_name("receiver")
    m = re.search(r"([\w]+)\s*(\[[^)]*\])?\s*\)$", _text(receiver)) if receiver else None
    return m.group(1) if m else "?"


def _go_kind(spec: ts.Node) -> str:
    inner = spec.child_by_field_name("type")
    return {"struct_type": "struct", "interface_type": "interface"}.get(
        inner.type if inner else "", "type"
    )


def _function_value(declarator: ts.Node) -> ts.Node | None:
    """The function in `const f = () => ...`, also when wrapped: `memo(() => ...)`."""
    value = declarator.child_by_field_name("value")
    while value is not None and value.type in (
        "as_expression",
        "satisfies_expression",
        "parenthesized_expression",
    ):
        value = value.named_child(0)
    if value is None:
        return None
    if value.type in _FUNCTION_VALUES:
        return value
    if value.type == "call_expression" and (args := value.child_by_field_name("arguments")):
        return next((a for a in args.named_children if a.type in _FUNCTION_VALUES), None)
    return None


def _assigned_function(statement: ts.Node) -> tuple[str, ts.Node] | None:
    """`exports.name = function () {}` in JavaScript."""
    node = statement.named_child(0)
    if node is None or node.type != "assignment_expression":
        return None
    left, right = node.child_by_field_name("left"), node.child_by_field_name("right")
    if left is None or right is None or right.type not in _FUNCTION_VALUES:
        return None
    return _text(left).rsplit(".", 1)[-1], right


def _merge_overloads(items: list[_Item]) -> list[_Item]:
    """TypeScript overloads (`function f(a: string): void`) belong to the function below them."""
    out: list[_Item] = []
    for item in items:
        last = out[-1] if out else None
        if (
            last
            and last.definition.qualified == item.definition.qualified
            and last.definition.kind == item.definition.kind
            and item.start <= last.end + 2
        ):
            last.end, last.signature_end = item.end, item.signature_end
        else:
            out.append(item)
    return out


def _variables(parent: ts.Node, scope: tuple[str, ...]) -> Iterator[Definition]:
    """Names of module-level constants and variables."""
    for outer in parent.named_children:
        node = _unwrap(outer)
        names: list[ts.Node] = []
        if node.type in _TRANSPARENT:
            if (inner := node.named_child(0)) is not None and inner.type == "assignment":
                left = inner.child_by_field_name("left")
                names = [left] if left is not None and left.type == "identifier" else []
            else:
                yield from _variables(node, scope)
        elif node.type in ("lexical_declaration", "variable_declaration"):
            declared = [c.child_by_field_name("name") for c in node.named_children]
            names = [n for n in declared if n is not None and n.type == "identifier"]
        elif node.type in ("const_declaration", "var_declaration", "var_spec_list"):
            for spec in node.named_children:
                if spec.type == "var_spec_list":
                    yield from _variables(node, scope)
                names += spec.children_by_field_name("name")
        elif node.type == "var_spec":
            names = node.children_by_field_name("name")
        for n in names:
            name = _text(n)
            if name != "_":
                qualified = ".".join((*scope, name))
                yield Definition(name, qualified, "variable", n.start_point.row + 1)


# ---------------------------------------------------------------- making chunks

_Line = tuple[int, str]  # (0-based row, text)


def _item_chunks(item: _Item, lines: list[str]) -> list[Chunk]:
    d = item.definition
    body = _outline(item, lines) if item.members else _slice(lines, item.start, item.end)
    signature = lines[item.code_start].rstrip()
    chunks = _split(body, d.kind, d.qualified, item.context, signature, (d,))
    if item.members:  # the outline can stop before the last method does
        chunks[-1] = replace(chunks[-1], end_line=min(item.end, len(lines) - 1) + 1)
    for m in item.members:
        chunks += _item_chunks(m, lines)
    return chunks


def _slice(lines: list[str], start: int, end: int) -> list[_Line]:
    return [(r, lines[r].rstrip()) for r in range(start, min(end, len(lines) - 1) + 1)]


def _outline(item: _Item, lines: list[str]) -> list[_Line]:
    """A class without the bodies and comments of its methods."""
    out: list[_Line] = []
    row = item.start
    for m in item.members:
        out += _slice(lines, row, m.start - 1)
        signature = _slice(lines, m.code_start, m.signature_end)
        if signature and m.end > m.signature_end:
            r, last = signature[-1]
            signature[-1] = (r, last.removesuffix("{").rstrip() + " ...")
        out += signature
        row = max(row, m.end + 1)
    return out + _slice(lines, row, item.end)


def _split(
    body: list[_Line],
    kind: str,
    symbol: str | None,
    context: tuple[str, ...],
    signature: str,
    definitions: tuple[Definition, ...],
) -> list[Chunk]:
    chunks = []
    for part, piece in enumerate(_pieces(body)):
        head = [*context, signature, "..."] if part and signature else [*context]
        text = "\n".join([*head, *(t for _, t in piece)])
        chunks.append(
            Chunk(
                start_line=piece[0][0] + 1,
                end_line=piece[-1][0] + 1,
                kind=kind,
                text=text,
                symbol=symbol,
                part=part,
                definitions=definitions if part == 0 else (),
            )
        )
    return chunks


def _pieces(body: list[_Line]) -> Iterator[list[_Line]]:
    """At most MAX_LINES lines each, cut at a blank line where possible."""
    body = _strip_blank(body)
    while len(body) > MAX_LINES:
        cut = next(
            (i for i in range(MAX_LINES, MIN_SPLIT_LINES, -1) if not body[i - 1][1].strip()),
            MAX_LINES,
        )
        yield _strip_blank(body[:cut])
        body = _strip_blank(body[cut:])
    if body:
        yield body


def _strip_blank(body: list[_Line]) -> list[_Line]:
    start, end = 0, len(body)
    while start < end and not body[start][1].strip():
        start += 1
    while end > start and not body[end - 1][1].strip():
        end -= 1
    return body[start:end]


def _module_chunks(root: ts.Node, items: list[_Item], lines: list[str]) -> list[Chunk]:
    covered = {r for i in items for r in range(i.start, i.end + 1)}
    comments: set[int] = set()
    for node in root.named_children:
        start, end = _rows(node)
        if node.type in _IMPORTS or (
            node.type == "export_statement" and node.child_by_field_name("source")
        ):
            covered.update(range(start, end + 1))
        elif node.type == "comment":
            comments.update(range(start, end + 1))
    variables = sorted(_variables(root, ()), key=lambda d: d.line)
    chunks = []
    run: list[_Line] = []
    for row in range(len(lines) + 1):
        if row < len(lines) and row not in covered:
            run.append((row, lines[row].rstrip()))
            continue
        run = _strip_blank(run)
        if run:
            names = tuple(d for d in variables if run[0][0] < d.line <= run[-1][0] + 1)
            if _worth_indexing(run, names, comments):
                chunks += _module_pieces(run, names)
        run = []
    return chunks


def _module_pieces(run: list[_Line], names: tuple[Definition, ...]) -> list[Chunk]:
    out = []
    for piece in _pieces(run):
        inside = tuple(d for d in names if piece[0][0] < d.line <= piece[-1][0] + 1)
        symbol = inside[0].qualified if len(inside) == 1 else None
        out.append(
            Chunk(
                start_line=piece[0][0] + 1,
                end_line=piece[-1][0] + 1,
                kind="module",
                text="\n".join(t for _, t in piece),
                symbol=symbol,
                definitions=inside,
            )
        )
    return out


def _worth_indexing(run: list[_Line], names: tuple[Definition, ...], comments: set[int]) -> bool:
    if names:
        return True
    text = [(r, t) for r, t in run if t.strip()]
    if all(r in comments for r, _ in text) and _LICENSE_RE.search("\n".join(t for _, t in text)):
        return False
    return len(text) >= 3 or any(len(t.split()) >= 6 for _, t in text)


def _windows(lines: list[str], variables: tuple[Definition, ...]) -> list[Chunk]:
    chunks = []
    start = 0
    while start < len(lines):
        piece = _strip_blank(_slice(lines, start, start + WINDOW_LINES - 1))
        if piece:
            inside = tuple(d for d in variables if start < d.line <= start + WINDOW_LINES)
            chunks.append(
                Chunk(
                    start_line=piece[0][0] + 1,
                    end_line=piece[-1][0] + 1,
                    kind="window",
                    text="\n".join(t for _, t in piece),
                    symbol=inside[0].qualified if len(inside) == 1 else None,
                    part=len(chunks),
                    definitions=inside,
                )
            )
        if start + WINDOW_LINES >= len(lines):
            break
        start += WINDOW_LINES - WINDOW_OVERLAP
    return chunks
