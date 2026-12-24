"""Isolated comptime FFI policy, allowlist, and guarded dispatcher.

Enforces fail-closed isolation so LSP sessions (`DISABLED_LSP`) and default CLI
invocations (`DISABLED_CLI`) never execute external host calls. Even when
`ALLOW_CLI` is explicitly opted in, only allowlisted symbols pass the policy
gate, and this analyzer performs zero direct native `dlopen`/`dlsym` calls.

# upstream: Mojo/docs/compiler/overviews/Interpreter.md
# upstream: Mojo/include/Mojo/POPDialect/POPOps.td (pop.external_call)
"""

from std.collections import List, Optional
from std.hash import Hashable, Hasher

from mo_v4.base import AnalysisStatus, IndeterminateReason
from mo_v4.interp.value import ComptimeValue, ComptimeValueStore


comptime E_COMPTIME_FFI_DISABLED: StaticString = "E_COMPTIME_FFI_DISABLED"
comptime E_COMPTIME_FFI_NOT_ALLOWED: StaticString = "E_COMPTIME_FFI_NOT_ALLOWED"
comptime E_COMPTIME_FFI_UNSUPPORTED: StaticString = "E_COMPTIME_FFI_UNSUPPORTED"


@fieldwise_init
struct ComptimeFFIPolicy(
    Defaultable, Equatable, Hashable, TrivialRegisterPassable, Writable
):
    """Execution policy controlling compile-time external FFI calls.

    Defaults to `DISABLED_LSP` (most restrictive / fail-closed).
    """

    var code: UInt8

    comptime DISABLED_LSP = Self(0)
    comptime DISABLED_CLI = Self(1)
    comptime ALLOW_CLI = Self(2)

    def __init__(out self):
        self.code = 0

    @always_inline
    def is_enabled(self) -> Bool:
        """Return True only when CLI FFI execution was explicitly opted in."""
        return self.code == Self.ALLOW_CLI.code

    @always_inline
    def is_lsp_disabled(self) -> Bool:
        return self.code == Self.DISABLED_LSP.code

    @always_inline
    def is_disabled(self) -> Bool:
        return not self.is_enabled()

    def as_str(self) -> StaticString:
        if self.code == 0:
            return "disabled_lsp"
        if self.code == 1:
            return "disabled_cli"
        if self.code == 2:
            return "allow_cli"
        return "disabled_unknown"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


struct ComptimeFFIAllowlist(Copyable, Defaultable, Movable, Sized):
    """Explicit symbol allowlist consulted only under `ComptimeFFIPolicy.ALLOW_CLI`.

    Fail-closed by default: an empty allowlist denies every external symbol.
    """

    var symbols: List[String]
    var allow_all_when_enabled: Bool

    def __init__(out self):
        self.symbols = List[String]()
        self.allow_all_when_enabled = False

    def __init__(out self, allow_all_when_enabled: Bool):
        self.symbols = List[String]()
        self.allow_all_when_enabled = allow_all_when_enabled

    def __len__(self) -> Int:
        return len(self.symbols)

    def is_empty(self) -> Bool:
        return len(self.symbols) == 0

    def clear(mut self):
        self.symbols.clear()

    def allow(mut self, symbol: String):
        """Register `symbol` in the allowlist if not already present."""
        for i in range(len(self.symbols)):
            if self.symbols[i] == symbol:
                return
        self.symbols.append(symbol)

    def allow_many(mut self, symbols: Span[String, _]):
        for i in range(len(symbols)):
            self.allow(symbols[i])

    def is_allowed(self, symbol: String) -> Bool:
        """Return True iff `symbol` is explicitly permitted."""
        if self.allow_all_when_enabled:
            return True
        for i in range(len(self.symbols)):
            if self.symbols[i] == symbol:
                return True
        return False


struct FFIResult(Copyable, Movable):
    """Outcome of a guarded `dispatch_comptime_ffi` call."""

    var value: ComptimeValue
    var status: AnalysisStatus
    var reason: IndeterminateReason
    var diag_code: String
    var diag_message: String

    def __init__(
        out self,
        value: ComptimeValue,
        status: AnalysisStatus,
        reason: IndeterminateReason,
        diag_code: String = "",
        diag_message: String = "",
    ):
        self.value = value
        self.status = status
        self.reason = reason
        self.diag_code = diag_code
        self.diag_message = diag_message

    @staticmethod
    def ok(value: ComptimeValue) -> Self:
        return Self(
            value=value,
            status=AnalysisStatus.KNOWN,
            reason=IndeterminateReason.NONE,
        )

    @staticmethod
    def denied(diag_code: String, diag_message: String) -> Self:
        return Self(
            value=ComptimeValue.indeterminate(IndeterminateReason.UNSUPPORTED_OP),
            status=AnalysisStatus.FAILED,
            reason=IndeterminateReason.UNSUPPORTED_OP,
            diag_code=diag_code,
            diag_message=diag_message,
        )

    @staticmethod
    def indeterminate(
        reason: IndeterminateReason,
        diag_code: String = "",
        diag_message: String = "",
    ) -> Self:
        return Self(
            value=ComptimeValue.indeterminate(reason),
            status=AnalysisStatus.INDETERMINATE,
            reason=reason,
            diag_code=diag_code,
            diag_message=diag_message,
        )

    @always_inline
    def is_ok(self) -> Bool:
        return self.status == AnalysisStatus.KNOWN

    @always_inline
    def is_denied(self) -> Bool:
        return self.status == AnalysisStatus.FAILED

    @always_inline
    def is_indeterminate(self) -> Bool:
        return self.status == AnalysisStatus.INDETERMINATE


def check_ffi_policy(
    policy: ComptimeFFIPolicy,
    allowlist: ComptimeFFIAllowlist,
    symbol: String,
) -> Optional[FFIResult]:
    """Validate whether `symbol` may pass the FFI boundary under `policy`.

    Returns `None` only when `policy == ALLOW_CLI` and `allowlist.is_allowed(symbol)`.
    Otherwise returns a clean policy-denied `FFIResult`.
    """
    if policy == ComptimeFFIPolicy.DISABLED_LSP:
        return Optional(
            FFIResult.denied(
                String(E_COMPTIME_FFI_DISABLED),
                String(
                    "comptime FFI call '",
                    symbol,
                    "' is disabled in LSP mode",
                ),
            )
        )
    if policy == ComptimeFFIPolicy.DISABLED_CLI or not policy.is_enabled():
        return Optional(
            FFIResult.denied(
                String(E_COMPTIME_FFI_DISABLED),
                String(
                    "comptime FFI call '",
                    symbol,
                    "' is disabled; pass --allow-comptime-ffi to enable",
                ),
            )
        )
    if not allowlist.is_allowed(symbol):
        return Optional(
            FFIResult.denied(
                String(E_COMPTIME_FFI_NOT_ALLOWED),
                String(
                    "comptime FFI call '",
                    symbol,
                    "' is not permitted by the comptime FFI allowlist",
                ),
            )
        )
    return None


def dispatch_comptime_ffi(
    policy: ComptimeFFIPolicy,
    allowlist: ComptimeFFIAllowlist,
    symbol: String,
    args: Span[ComptimeValue, _],
    mut store: ComptimeValueStore,
) -> FFIResult:
    """Guarded comptime FFI dispatcher for `pop.external_call` / `interp.call`.

    Performs zero external host calls when `policy` disables FFI or when
    `symbol` is absent from `allowlist`. Allowed symbols currently have no
    native host bridge inside the static analyzer and return
    `INDETERMINATE(UNSUPPORTED_OP)` with a clean diagnostic.

    # upstream: Mojo/include/Mojo/POPDialect/POPOps.td (pop.external_call)
    """
    _ = args
    _ = store
    if case .some(denied) = check_ffi_policy(policy, allowlist, symbol):
        return denied.copy()
    return FFIResult.indeterminate(
        IndeterminateReason.UNSUPPORTED_OP,
        String(E_COMPTIME_FFI_UNSUPPORTED),
        String(
            "allowed comptime FFI call '",
            symbol,
            "' has no registered interpreter implementation",
        ),
    )
