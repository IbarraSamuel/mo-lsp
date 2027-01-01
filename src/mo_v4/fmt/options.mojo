"""Formatter configuration (`FormatOptions`) and result types (`FormatResult`)."""

comptime FMT_ERR_NONE: UInt8 = 0
comptime FMT_ERR_SYNTAX: UInt8 = 1
comptime FMT_ERR_CANCELLED: UInt8 = 2
comptime FMT_ERR_SAFETY: UInt8 = 3
comptime FMT_ERR_INTERNAL: UInt8 = 4


struct FormatOptions(Copyable, Equatable, Movable):
    """Formatting options defaulting to `mojo format` (`mblack`) parity."""

    var line_length: Int
    var tab_size: Int
    var insert_spaces: Bool
    var quote_style: String
    var magic_trailing_comma: Bool
    var trim_trailing_whitespace: Bool
    var insert_final_newline: Bool
    var trim_final_newlines: Bool
    var safe_verify: Bool

    def __init__(
        out self,
        line_length: Int = 80,
        tab_size: Int = 4,
        insert_spaces: Bool = True,
        quote_style: String = "double",
        magic_trailing_comma: Bool = True,
        trim_trailing_whitespace: Bool = True,
        insert_final_newline: Bool = True,
        trim_final_newlines: Bool = True,
        safe_verify: Bool = True,
    ):
        self.line_length = line_length if line_length > 0 else 80
        self.tab_size = tab_size if tab_size > 0 else 4
        self.insert_spaces = insert_spaces
        self.quote_style = quote_style
        self.magic_trailing_comma = magic_trailing_comma
        self.trim_trailing_whitespace = trim_trailing_whitespace
        self.insert_final_newline = insert_final_newline
        self.trim_final_newlines = trim_final_newlines
        self.safe_verify = safe_verify

    def __init__(out self, *, copy: Self):
        self.line_length = copy.line_length
        self.tab_size = copy.tab_size
        self.insert_spaces = copy.insert_spaces
        self.quote_style = copy.quote_style
        self.magic_trailing_comma = copy.magic_trailing_comma
        self.trim_trailing_whitespace = copy.trim_trailing_whitespace
        self.insert_final_newline = copy.insert_final_newline
        self.trim_final_newlines = copy.trim_final_newlines
        self.safe_verify = copy.safe_verify

    def __eq__(self, other: Self) -> Bool:
        return (
            self.line_length == other.line_length
            and self.tab_size == other.tab_size
            and self.insert_spaces == other.insert_spaces
            and self.quote_style == other.quote_style
            and self.magic_trailing_comma == other.magic_trailing_comma
            and self.trim_trailing_whitespace == other.trim_trailing_whitespace
            and self.insert_final_newline == other.insert_final_newline
            and self.trim_final_newlines == other.trim_final_newlines
            and self.safe_verify == other.safe_verify
        )

    def __ne__(self, other: Self) -> Bool:
        return not (self == other)


struct FormatResult(Copyable, Movable):
    """Outcome of formatting a source string, CST, or byte range."""

    var ok: Bool
    var changed: Bool
    var text: String
    var error: String
    var error_kind: UInt8

    def __init__(
        out self,
        ok: Bool,
        changed: Bool,
        text: String,
        error: String = "",
        error_kind: UInt8 = FMT_ERR_NONE,
    ):
        self.ok = ok
        self.changed = changed
        self.text = text
        self.error = error
        self.error_kind = error_kind

    def __init__(out self, *, copy: Self):
        self.ok = copy.ok
        self.changed = copy.changed
        self.text = copy.text
        self.error = copy.error
        self.error_kind = copy.error_kind

    @staticmethod
    def success(text: String, changed: Bool) -> Self:
        return Self(True, changed, text, "", FMT_ERR_NONE)

    @staticmethod
    def failure(kind: UInt8, message: String, orig_text: String = "") -> Self:
        return Self(False, False, orig_text, message, kind)
