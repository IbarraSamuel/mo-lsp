"""Two-pool DiagnosticEngine supporting committed records, stack-reclaimed speculative records, and Rules E1-E4."""

from std.collections import Dict, List, Optional
from mo_check.ir.ids import DiagId, FileId, FileSpan

comptime DIAG_SPEC_BIT: UInt32 = 0x4000_0000
comptime FileDiagEngine = DiagnosticEngine


@fieldwise_init
struct StmtErrorRange(Equatable, Hashable, TrivialRegisterPassable):
    """Lightweight AST statement containment range for AST-scoped cascade suppression.

    Passed from `syntax`/`driver` into `DiagnosticEngine.suppress_secondary_cascades`
    so `diag` (Layer L1a) never imports `syntax` (Layer L1b).
    """

    var file_id: FileId
    var stmt_start: UInt32
    var stmt_end: UInt32
    var has_error_child: Bool


def is_spec_diag_id(id: DiagId) -> Bool:
    """Return True iff `id` targets the stack-reclaimed speculative `spec_records` pool.
    """
    return (
        id.is_valid()
        and not id.is_internal_fallback()
        and (id.raw & DIAG_SPEC_BIT) != 0
    )


def spec_diag_index(id: DiagId) -> Int:
    """Extract the 0-based `spec_records` index from a speculative `DiagId`."""
    return Int(id.raw & ~DIAG_SPEC_BIT)


def _severity_sort_rank(sev: DiagnosticSeverity) -> Int:
    match sev:
        case .error:
            return 0
        case .warning:
            return 1
        case .note:
            return 2


def _cascade_tier(code: String) -> Int:
    """Return cascade suppression tier: 0 = primary root cause, 2 = secondary cascade, 1 = neutral.
    """
    if (
        code.startswith("E-PARSE-")
        or code.startswith("E-LEX-")
        or code == "syntax-error"
        or code == "parse-error"
        or code == "import-not-found"
        or code.startswith("mpkg-")
        or code == "mlir-decode-error"
        or code == "recursive-decl-cycle"
        or code == "param-two-star-markers"
        or code == "param-unbound-member-alias"
        or code == "invalid-param-passing-kind"
        or code == "trait-not-implemented"
        or code == "unsatisfied-where"
        or code == "where-violated"
        or code == "tuple-unpack-mismatch"
        or code == "implicit-convert-disallowed"
        or code == "comptime-assert-failed"
        or code == "comptime-step-limit"
        or code == "comptime-recursion-limit"
        or code == "comptime-non-implicitly-copyable"
        or code == "comptime-async-call"
        or code == "E-ENUM-CASE-PAYLOAD"
        or code == "E-UNION-CASE-PARENS"
        or code == "E-UNION-NON-MOVABLE"
        or code == "E-CONDITIONAL-TRP"
        or code == "E-MUTATE-IMMUTABLE"
        or code == "cannot-mutate-immutable"
    ):
        return 0
    if (
        code == "no-matching-overload"
        or code == "type-mismatch"
        or code == "undefined-member"
        or code == "undeclared-identifier"
        or code == "not-callable"
        or code == "not-subscriptable"
        or code == "cannot-infer-type"
        or code == "cannot-infer-capture-convention"
        or code == "missing-required-param"
        or code == "invalid-param-value"
    ):
        return 2
    return 1


def _fnv1a_mix_u64(h: UInt64, v: UInt64) -> UInt64:
    return (h ^ v) * UInt64(1099511628211)


def _fnv1a_mix_str(h_in: UInt64, s: String) -> UInt64:
    var h = h_in
    var bs = s.as_bytes()
    for i in range(len(bs)):
        h = (h ^ UInt64(bs[i])) * UInt64(1099511628211)
    return _fnv1a_mix_u64(h, UInt64(0xFF))


enum DiagnosticSeverity(Equatable, Hashable, ImplicitlyCopyable, Writable):
    case error
    case warning
    case note

    def as_str(self) -> StaticString:
        match self:
            case .error:
                return "error"
            case .warning:
                return "warning"
            case .note:
                return "note"


@fieldwise_init
struct DiagnosticNote(Copyable, Deinitable, Equatable):
    var span: FileSpan
    var message: String


@fieldwise_init
struct DiagnosticRecord(Copyable, Deinitable):
    var id: DiagId
    var severity: DiagnosticSeverity
    var code: String
    var span: FileSpan
    var message: String
    var custom_else_msg: Optional[String]
    var notes: List[DiagnosticNote]


struct DiagnosticEngine(Movable):
    """Two-pool diagnostic engine issuing globally unique DiagIds (Rules E1-E4).

    - Permanent committed `records`: IDs `0..N-1`.
    - Stack-reclaimed speculative `spec_records`: IDs `DIAG_SPEC_BIT | i`,
      O(1) reclaimed via `rollback_and_reclaim(mark)` (`spec_records.shrink`).
    """

    comptime DIAG_SPEC_BIT: UInt32 = DIAG_SPEC_BIT

    var records: List[DiagnosticRecord]
    var is_committed: List[Bool]
    var is_discarded: List[Bool]
    var spec_records: List[DiagnosticRecord]
    var _spec_discarded: List[Bool]
    var _spec_promoted: List[DiagId]
    var spec_depth: UInt32
    var _uncommitted_record_count: Int
    var _fallback_record: DiagnosticRecord

    def __init__(out self):
        self.records = List[DiagnosticRecord]()
        self.is_committed = List[Bool]()
        self.is_discarded = List[Bool]()
        self.spec_records = List[DiagnosticRecord]()
        self._spec_discarded = List[Bool]()
        self._spec_promoted = List[DiagId]()
        self.spec_depth = 0
        self._uncommitted_record_count = 0
        self._fallback_record = DiagnosticRecord(
            id=DiagId.INVALID,
            severity=DiagnosticSeverity.note,
            code=String(""),
            span=FileSpan.INVALID,
            message=String(""),
            custom_else_msg=None,
            notes=List[DiagnosticNote](),
        )

    @staticmethod
    def is_spec_diag_id(id: DiagId) -> Bool:
        return is_spec_diag_id(id)

    def emit_committed(
        mut self,
        code: String,
        span: FileSpan,
        message: String,
        severity: DiagnosticSeverity = DiagnosticSeverity.error,
        custom_else_msg: Optional[String] = None,
    ) -> DiagId __accesses(
        mut self.records, mut self.is_committed, mut self.is_discarded
    ):
        """Appends a committed diagnostic directly to permanent `records`."""
        var did = DiagId(UInt32(len(self.records)))
        self.records.append(
            DiagnosticRecord(
                id=did,
                severity=severity,
                code=code.copy(),
                span=span,
                message=message.copy(),
                custom_else_msg=custom_else_msg.copy(),
                notes=List[DiagnosticNote](),
            )
        )
        self.is_committed.append(True)
        self.is_discarded.append(False)
        return did

    def emit_spec(
        mut self,
        code: String,
        span: FileSpan,
        message: String,
        severity: DiagnosticSeverity = DiagnosticSeverity.error,
        custom_else_msg: Optional[String] = None,
    ) -> DiagId __accesses(
        mut self.spec_records,
        mut self._spec_discarded,
        mut self._spec_promoted,
    ):
        """Allocates a stack-reclaimed speculative diagnostic in `spec_records`
        with ID `DIAG_SPEC_BIT | i`.
        """
        var did = DiagId(Self.DIAG_SPEC_BIT | UInt32(len(self.spec_records)))
        self.spec_records.append(
            DiagnosticRecord(
                id=did,
                severity=severity,
                code=code.copy(),
                span=span,
                message=message.copy(),
                custom_else_msg=custom_else_msg.copy(),
                notes=List[DiagnosticNote](),
            )
        )
        self._spec_discarded.append(False)
        self._spec_promoted.append(DiagId.INVALID)
        return did

    def emit(
        mut self,
        code: String,
        span: FileSpan,
        message: String,
        severity: DiagnosticSeverity = DiagnosticSeverity.error,
        custom_else_msg: Optional[String] = None,
    ) -> DiagId:
        """Emits into permanent `records` when `spec_depth == 0`, or into
        stack-reclaimed `spec_records` while inside an active `begin_spec_scope`.
        """
        if self.spec_depth > 0:
            return self.emit_spec(
                code, span, message, severity, custom_else_msg
            )
        return self.emit_committed(
            code, span, message, severity, custom_else_msg
        )

    def reserve_speculative(
        mut self,
        code: String,
        span: FileSpan,
        message: String,
        severity: DiagnosticSeverity = DiagnosticSeverity.error,
        custom_else_msg: Optional[String] = None,
    ) -> DiagId:
        """Reserves a canonical DiagId for speculative/deferred evaluation (Rule E1).

        Inside an active `begin_spec_scope()` (`spec_depth > 0`), allocates in
        stack-reclaimed `spec_records` (`DIAG_SPEC_BIT | i`). At `spec_depth == 0`,
        preserves legacy uncommitted slot allocation in `records` for existing
        callers until Wave 1B migrates them.
        """
        if self.spec_depth > 0:
            return self.emit_spec(
                code, span, message, severity, custom_else_msg
            )
        var did = DiagId(UInt32(len(self.records)))
        self.records.append(
            DiagnosticRecord(
                id=did,
                severity=severity,
                code=code.copy(),
                span=span,
                message=message.copy(),
                custom_else_msg=custom_else_msg.copy(),
                notes=List[DiagnosticNote](),
            )
        )
        self.is_committed.append(False)
        self.is_discarded.append(False)
        self._uncommitted_record_count += 1
        return did

    def checkpoint(self) -> UInt32 __accesses(imm self.spec_records):
        """Returns the current `spec_records` stack watermark for O(1) rollback.
        """
        return UInt32(len(self.spec_records))

    def rollback_and_reclaim(
        mut self, mark: UInt32
    ) __accesses(
        mut self.spec_records,
        mut self._spec_discarded,
        mut self._spec_promoted,
    ):
        """O(1) stack reclamation: shrinks `spec_records` back to `mark`,
        leaving zero dead speculative records behind.
        """
        var target = Int(mark & ~Self.DIAG_SPEC_BIT)
        if target < 0:
            target = 0
        if target < len(self.spec_records):
            self.spec_records.shrink(target)
            self._spec_discarded.shrink(target)
            self._spec_promoted.shrink(target)

    def promote_spec_diag(mut self, spec_id: DiagId) -> DiagId:
        """Promotes a speculative record from `spec_records` into permanent
        `records`, updating `record.id` to its new committed `DiagId(0..N-1)`.

        Idempotent on already-promoted IDs. Returns `DiagId.INVALID` if
        `spec_id` is invalid, reclaimed, or discarded.
        """
        if is_spec_diag_id(spec_id):
            var sidx = spec_diag_index(spec_id)
            if (
                sidx < 0
                or sidx >= len(self.spec_records)
                or self._spec_discarded[sidx]
            ):
                return DiagId.INVALID
            if self._spec_promoted[sidx].is_valid():
                return self._spec_promoted[sidx]
            var new_id = DiagId(UInt32(len(self.records)))
            var rec = self.spec_records[sidx].copy()
            rec.id = new_id
            self.records.append(rec^)
            self.is_committed.append(True)
            self.is_discarded.append(False)
            self._spec_promoted[sidx] = new_id
            return new_id
        if (
            spec_id.is_valid()
            and not spec_id.is_internal_fallback()
            and Int(spec_id.raw) < len(self.records)
        ):
            var idx = Int(spec_id.raw)
            if not self.is_discarded[idx]:
                if not self.is_committed[idx]:
                    self.is_committed[idx] = True
                    if self._uncommitted_record_count > 0:
                        self._uncommitted_record_count -= 1
                return spec_id
        return DiagId.INVALID

    def promote_spec_range(mut self, mark: UInt32):
        """Promotes all non-discarded, non-promoted entries in `spec_records[mark..]`
        into permanent `records`.
        """
        var start = Int(mark & ~Self.DIAG_SPEC_BIT)
        if start < 0:
            start = 0
        for i in range(start, len(self.spec_records)):
            if (
                not self._spec_discarded[i]
                and not self._spec_promoted[i].is_valid()
            ):
                _ = self.promote_spec_diag(
                    DiagId(Self.DIAG_SPEC_BIT | UInt32(i))
                )

    def begin_spec_scope(
        mut self,
    ) -> UInt32 __accesses(mut self.spec_depth, imm self.spec_records):
        """Enters a nested speculative scope (`spec_depth += 1`) and returns
        the current `checkpoint()` watermark.
        """
        self.spec_depth += 1
        return self.checkpoint()

    def end_spec_scope_rollback(
        mut self, mark: UInt32
    ) __accesses(
        mut self.spec_depth,
        mut self.spec_records,
        mut self._spec_discarded,
        mut self._spec_promoted,
    ):
        """Exits a speculative scope and O(1)-reclaims `spec_records` back to `mark`.
        """
        if self.spec_depth > 0:
            self.spec_depth -= 1
        self.rollback_and_reclaim(mark)

    def end_spec_scope_commit(mut self, mark: UInt32):
        """Exits a speculative scope. When the outermost scope closes
        (`spec_depth == 0`), promotes all non-discarded records in
        `spec_records[mark..]` into permanent `records` and reclaims
        `spec_records` back to `mark`. When still nested (`spec_depth > 0`),
        retains `spec_records[mark..]` under the enclosing speculative scope.
        """
        if self.spec_depth > 0:
            self.spec_depth -= 1
        if self.spec_depth == 0:
            self.promote_spec_range(mark)
            self.rollback_and_reclaim(mark)

    def is_in_spec_scope(self) -> Bool __accesses(imm self.spec_depth):
        return self.spec_depth > 0

    def spec_count(self) -> Int __accesses(imm self.spec_records):
        return len(self.spec_records)

    def spec_error_count_since(
        self, mark: UInt32
    ) -> Int __accesses(imm self.spec_records, imm self._spec_discarded):
        """Counts non-discarded error records in `spec_records[mark..]`."""
        var start = Int(mark & ~Self.DIAG_SPEC_BIT)
        if start < 0:
            start = 0
        var n = 0
        for i in range(start, len(self.spec_records)):
            if (
                not self._spec_discarded[i]
                and self.spec_records[i].severity == DiagnosticSeverity.error
            ):
                n += 1
        return n

    def has_spec_errors_since(
        self, mark: UInt32
    ) -> Bool __accesses(imm self.spec_records, imm self._spec_discarded):
        return self.spec_error_count_since(mark) > 0

    def commit_speculative(mut self, diag_id: DiagId):
        if is_spec_diag_id(diag_id):
            if self.spec_depth > 0:
                return
            _ = self.promote_spec_diag(diag_id)
            return
        if (
            diag_id.is_valid()
            and not diag_id.is_internal_fallback()
            and Int(diag_id.raw) < len(self.is_committed)
        ):
            var idx = Int(diag_id.raw)
            if not self.is_discarded[idx] and not self.is_committed[idx]:
                self.is_committed[idx] = True
                if self._uncommitted_record_count > 0:
                    self._uncommitted_record_count -= 1

    def discard_speculative(mut self, diag_id: DiagId):
        if is_spec_diag_id(diag_id):
            var sidx = spec_diag_index(diag_id)
            if (
                sidx >= 0
                and sidx < len(self._spec_discarded)
                and not self._spec_promoted[sidx].is_valid()
            ):
                self._spec_discarded[sidx] = True
            return
        if (
            diag_id.is_valid()
            and not diag_id.is_internal_fallback()
            and Int(diag_id.raw) < len(self.is_committed)
        ):
            var idx = Int(diag_id.raw)
            if not self.is_committed[idx] and not self.is_discarded[idx]:
                self.is_discarded[idx] = True
                if self._uncommitted_record_count > 0:
                    self._uncommitted_record_count -= 1

    def rollback_speculative(mut self, mark: UInt32):
        self.rollback_and_reclaim(mark)
        if self._uncommitted_record_count == 0:
            return
        var start = Int(mark & ~Self.DIAG_SPEC_BIT)
        if start < 0:
            start = 0
        for i in range(start, len(self.records)):
            if not self.is_committed[i] and not self.is_discarded[i]:
                self.is_discarded[i] = True
                if self._uncommitted_record_count > 0:
                    self._uncommitted_record_count -= 1

    def commit_since(mut self, mark: UInt32):
        if self.spec_depth == 0:
            self.promote_spec_range(mark)
        if self._uncommitted_record_count == 0:
            return
        var start = Int(mark & ~Self.DIAG_SPEC_BIT)
        if start < 0:
            start = 0
        for i in range(start, len(self.records)):
            if not self.is_discarded[i] and not self.is_committed[i]:
                self.is_committed[i] = True
                if self._uncommitted_record_count > 0:
                    self._uncommitted_record_count -= 1

    def add_note(mut self, diag_id: DiagId, span: FileSpan, message: String):
        if is_spec_diag_id(diag_id):
            var sidx = spec_diag_index(diag_id)
            if sidx >= 0 and sidx < len(self.spec_records):
                self.spec_records[sidx].notes.append(
                    DiagnosticNote(span=span, message=message.copy())
                )
                if self._spec_promoted[sidx].is_valid():
                    var pidx = Int(self._spec_promoted[sidx].raw)
                    if pidx >= 0 and pidx < len(self.records):
                        self.records[pidx].notes.append(
                            DiagnosticNote(span=span, message=message.copy())
                        )
            return
        if (
            diag_id.is_valid()
            and not diag_id.is_internal_fallback()
            and Int(diag_id.raw) < len(self.records)
        ):
            self.records[Int(diag_id.raw)].notes.append(
                DiagnosticNote(span=span, message=message.copy())
            )

    def set_custom_else_msg(mut self, diag_id: DiagId, custom_else_msg: String):
        if is_spec_diag_id(diag_id):
            var sidx = spec_diag_index(diag_id)
            if sidx >= 0 and sidx < len(self.spec_records):
                self.spec_records[sidx].custom_else_msg = Optional[String](
                    custom_else_msg.copy()
                )
                if self._spec_promoted[sidx].is_valid():
                    var pidx = Int(self._spec_promoted[sidx].raw)
                    if pidx >= 0 and pidx < len(self.records):
                        self.records[pidx].custom_else_msg = Optional[String](
                            custom_else_msg.copy()
                        )
            return
        if (
            diag_id.is_valid()
            and not diag_id.is_internal_fallback()
            and Int(diag_id.raw) < len(self.records)
        ):
            self.records[Int(diag_id.raw)].custom_else_msg = Optional[String](
                custom_else_msg.copy()
            )

    def has_record(
        self, diag_id: DiagId
    ) -> Bool __accesses(imm self.records, imm self.spec_records):
        """Return True iff `diag_id` refers to a live record in `records` or
        `spec_records` (returns False for invalid or reclaimed IDs).
        """
        if is_spec_diag_id(diag_id):
            var sidx = spec_diag_index(diag_id)
            return sidx >= 0 and sidx < len(self.spec_records)
        return (
            diag_id.is_valid()
            and not diag_id.is_internal_fallback()
            and Int(diag_id.raw) < len(self.records)
        )

    def is_valid_id(
        self, diag_id: DiagId
    ) -> Bool __accesses(imm self.records, imm self.spec_records):
        return self.has_record(diag_id)

    def is_record_committed(self, diag_id: DiagId) -> Bool:
        if is_spec_diag_id(diag_id):
            var sidx = spec_diag_index(diag_id)
            if sidx >= 0 and sidx < len(self._spec_promoted):
                var pid = self._spec_promoted[sidx]
                if pid.is_valid():
                    return self.is_record_committed(pid)
            return False
        if not self.has_record(diag_id):
            return False
        var idx = Int(diag_id.raw)
        return self.is_committed[idx] and not self.is_discarded[idx]

    def is_record_discarded(self, diag_id: DiagId) -> Bool:
        if is_spec_diag_id(diag_id):
            var sidx = spec_diag_index(diag_id)
            if sidx >= 0 and sidx < len(self._spec_discarded):
                var pid = self._spec_promoted[sidx]
                if pid.is_valid():
                    return self.is_record_discarded(pid)
                return self._spec_discarded[sidx]
            return True
        if not self.has_record(diag_id):
            return False
        return self.is_discarded[Int(diag_id.raw)]

    def get_record(
        ref self, diag_id: DiagId
    ) -> ref[
        origin_of(
            List[DiagnosticRecord]._InteriorOrigin[origin_of(self.records)],
            List[DiagnosticRecord]._InteriorOrigin[
                origin_of(self.spec_records)
            ],
            self._fallback_record,
        )
    ] DiagnosticRecord:
        if is_spec_diag_id(diag_id):
            var sidx = spec_diag_index(diag_id)
            if sidx >= 0 and sidx < len(self.spec_records):
                var pid = self._spec_promoted[sidx]
                if (
                    pid.is_valid()
                    and not pid.is_internal_fallback()
                    and Int(pid.raw) < len(self.records)
                ):
                    return self.records[Int(pid.raw)]
                return self.spec_records[sidx]
            return self._fallback_record
        if (
            diag_id.is_valid()
            and not diag_id.is_internal_fallback()
            and Int(diag_id.raw) < len(self.records)
        ):
            return self.records[Int(diag_id.raw)]
        return self._fallback_record

    def total_count(
        self,
    ) -> Int __accesses(imm self.records, imm self.spec_records):
        return len(self.records) + len(self.spec_records)

    def committed_count(self) -> Int:
        var n = 0
        for i in range(len(self.records)):
            if self.is_committed[i] and not self.is_discarded[i]:
                n += 1
        return n

    def committed_error_count(self) -> Int:
        var n = 0
        for i in range(len(self.records)):
            if self.is_committed[i] and not self.is_discarded[i]:
                if self.records[i].severity == DiagnosticSeverity.error:
                    n += 1
        return n

    def error_count(self) -> Int:
        return self.committed_error_count()

    def committed_warning_count(self) -> Int:
        var n = 0
        for i in range(len(self.records)):
            if self.is_committed[i] and not self.is_discarded[i]:
                if self.records[i].severity == DiagnosticSeverity.warning:
                    n += 1
        return n

    def warning_count(self) -> Int:
        return self.committed_warning_count()

    def has_errors(self, warnings_as_errors: Bool = False) -> Bool:
        for i in range(len(self.records)):
            if self.is_committed[i] and not self.is_discarded[i]:
                if self.records[i].severity == DiagnosticSeverity.error:
                    return True
                if (
                    warnings_as_errors
                    and self.records[i].severity == DiagnosticSeverity.warning
                ):
                    return True
        return False

    def committed_record_indices(self) -> List[UInt32]:
        var out = List[UInt32]()
        for i in range(len(self.records)):
            if self.is_committed[i] and not self.is_discarded[i]:
                out.append(UInt32(i))
        return out^

    def committed_records(self) -> List[DiagnosticRecord]:
        """Returns a snapshot of committed, non-discarded records from `records`
        (never includes uncommitted `spec_records`).
        """
        var out = List[DiagnosticRecord]()
        for i in range(len(self.records)):
            if self.is_committed[i] and not self.is_discarded[i]:
                out.append(self.records[i].copy())
        return out^

    @staticmethod
    def _same_optional_str(a: Optional[String], b: Optional[String]) -> Bool:
        if case .some(sa) = a:
            if case .some(sb) = b:
                return sa == sb
            return False
        if case .some(_) = b:
            return False
        return True

    @staticmethod
    def _same_notes(a: List[DiagnosticNote], b: List[DiagnosticNote]) -> Bool:
        if len(a) != len(b):
            return False
        for i in range(len(a)):
            if a[i] != b[i]:
                return False
        return True

    @staticmethod
    def _hash_record_key(rec: DiagnosticRecord) -> UInt64:
        var h = UInt64(14695981039346656037)
        h = _fnv1a_mix_u64(h, UInt64(_severity_sort_rank(rec.severity)))
        h = _fnv1a_mix_u64(h, UInt64(rec.span.file.raw))
        h = _fnv1a_mix_u64(h, UInt64(rec.span.start_byte))
        h = _fnv1a_mix_u64(h, UInt64(rec.span.end_byte))
        h = _fnv1a_mix_str(h, rec.code)
        h = _fnv1a_mix_str(h, rec.message)
        return h

    def deduplicated_committed_indices(self) -> List[UInt32]:
        """O(N) hash-bucketed deduplication over committed records, preserving first-seen order.
        """
        var out = List[UInt32]()
        var buckets = Dict[UInt64, List[UInt32]]()
        for i in range(len(self.records)):
            if not self.is_committed[i] or self.is_discarded[i]:
                continue
            ref rec = self.records[i]
            var h = Self._hash_record_key(rec)
            ref bucket = buckets.setdefault(h, List[UInt32]())
            var dup = False
            for j in range(len(bucket)):
                ref prev = self.records[Int(bucket[j])]
                if (
                    prev.severity == rec.severity
                    and prev.code == rec.code
                    and prev.span == rec.span
                    and prev.message == rec.message
                    and Self._same_optional_str(
                        prev.custom_else_msg, rec.custom_else_msg
                    )
                    and Self._same_notes(prev.notes, rec.notes)
                ):
                    dup = True
                    break
            if not dup:
                bucket.append(UInt32(i))
                out.append(UInt32(i))
        return out^

    def _record_less_than(
        self, a_idx: UInt32, b_idx: UInt32, file_paths: List[String]
    ) -> Bool:
        ref ra = self.records[Int(a_idx)]
        ref rb = self.records[Int(b_idx)]
        var fa = file_paths[Int(ra.span.file.raw)] if (
            ra.span.file.is_valid() and Int(ra.span.file.raw) < len(file_paths)
        ) else String("<unknown>")
        var fb = file_paths[Int(rb.span.file.raw)] if (
            rb.span.file.is_valid() and Int(rb.span.file.raw) < len(file_paths)
        ) else String("<unknown>")
        if fa != fb:
            return fa < fb
        var sa = ra.span.start_byte if (
            ra.span.file.is_valid()
            and ra.span.start_byte != FileSpan.INVALID.start_byte
        ) else UInt32(0)
        var sb = rb.span.start_byte if (
            rb.span.file.is_valid()
            and rb.span.start_byte != FileSpan.INVALID.start_byte
        ) else UInt32(0)
        if sa != sb:
            return sa < sb
        var ea = ra.span.end_byte if (
            ra.span.file.is_valid()
            and ra.span.end_byte != FileSpan.INVALID.end_byte
        ) else UInt32(0)
        var eb = rb.span.end_byte if (
            rb.span.file.is_valid()
            and rb.span.end_byte != FileSpan.INVALID.end_byte
        ) else UInt32(0)
        if ea != eb:
            return ea < eb
        var seva = _severity_sort_rank(ra.severity)
        var sevb = _severity_sort_rank(rb.severity)
        if seva != sevb:
            return seva < sevb
        if ra.code != rb.code:
            return ra.code < rb.code
        if ra.message != rb.message:
            return ra.message < rb.message
        return ra.id.raw < rb.id.raw

    def ordered_deduplicated_indices(
        self, file_paths: List[String]
    ) -> List[UInt32]:
        """Deterministic O(N log N) ordering of deduplicated committed records by
        (file_path, safe_start_byte, safe_end_byte, severity_rank, code, message, id.raw).
        """
        var cur = self.deduplicated_committed_indices()
        var n = len(cur)
        if n <= 1:
            return cur^
        var buf = List[UInt32](capacity=n)
        for _ in range(n):
            buf.append(UInt32(0))
        var width = 1
        while width < n:
            var left = 0
            while left < n:
                var mid = left + width
                if mid > n:
                    mid = n
                var right = left + width * 2
                if right > n:
                    right = n
                var i = left
                var j = mid
                var k = left
                while i < mid and j < right:
                    if self._record_less_than(cur[j], cur[i], file_paths):
                        buf[k] = cur[j]
                        j += 1
                    else:
                        buf[k] = cur[i]
                        i += 1
                    k += 1
                while i < mid:
                    buf[k] = cur[i]
                    i += 1
                    k += 1
                while j < right:
                    buf[k] = cur[j]
                    j += 1
                    k += 1
                left += width * 2
            for idx in range(n):
                cur[idx] = buf[idx]
            width *= 2
        return cur^

    def sort_deterministic(self, file_paths: List[String]) -> List[UInt32]:
        """Alias for `ordered_deduplicated_indices` over permanent committed `records`.
        """
        return self.ordered_deduplicated_indices(file_paths)

    def apply_strict_origins_policy(mut self):
        """Elevates committed unsafe origin warnings to errors under `--strict-origins`.
        """
        for i in range(len(self.records)):
            if not self.is_committed[i] or self.is_discarded[i]:
                continue
            if self.records[i].severity == DiagnosticSeverity.warning:
                if (
                    self.records[i].code == "W-UNSAFE-ORIGIN-ERASURE"
                    or self.records[i].code == "W-COMPTIME-STATIC-COERCION"
                ):
                    self.records[i].severity = DiagnosticSeverity.error

    @staticmethod
    def _find_innermost_stmt_idx(
        file_indices: List[Int],
        stmt_ranges: List[StmtErrorRange],
        start_byte: UInt32,
        end_byte: UInt32,
    ) -> Int:
        """Returns the index in `stmt_ranges` of the innermost statement containing
        `[start_byte, max(start_byte, end_byte)]`, or `-1` if none contains it.
        """
        var eff_end = end_byte if end_byte >= start_byte else start_byte
        var best_idx = -1
        var best_width = UInt32(0xFFFF_FFFF)
        for j in range(len(file_indices)):
            var idx = file_indices[j]
            var r = stmt_ranges[idx]
            if r.stmt_start <= start_byte and eff_end <= r.stmt_end:
                var width = r.stmt_end - r.stmt_start
                if best_idx < 0 or width < best_width:
                    best_idx = idx
                    best_width = width
                elif width == best_width:
                    # Prefer child statements (allocated before parent) or error-bearing range.
                    if (
                        r.has_error_child
                        and not stmt_ranges[best_idx].has_error_child
                    ):
                        best_idx = idx
        return best_idx

    def suppress_secondary_cascades(mut self):
        """Phase 6 cascade suppression (exact-span fallback without AST stmt ranges):
        discards secondary `tier == 2` cascade errors when a `tier == 0` primary error
        already exists at the exact same `(file, start_byte)`.
        """
        var empty_ranges = List[StmtErrorRange]()
        self.suppress_secondary_cascades(empty_ranges)

    def suppress_secondary_cascades(
        mut self, stmt_ranges: List[StmtErrorRange]
    ):
        """Phase 6 AST-scoped cascade suppression: discards `tier == 2` errors when:
        1. A committed `tier == 0` primary error exists at the exact same `(file, start_byte)`, OR
        2. A committed `tier == 0` primary error exists within the same innermost enclosing
           `StmtId` (from `stmt_ranges`), OR
        3. The innermost enclosing `StmtId` contains an `error_expr` / `error_stmt` child
           (`has_error_child == True`).

        Never suppresses across sibling `StmtId`s and never suppresses `tier <= 1`
        diagnostics or non-error severities.
        """
        var file_to_bucket = Dict[UInt32, Int]()
        var file_buckets = List[List[Int]]()
        var has_any_error_stmt = False
        for r_i in range(len(stmt_ranges)):
            var r = stmt_ranges[r_i]
            if not r.file_id.is_valid():
                continue
            if r.has_error_child:
                has_any_error_stmt = True
            var b_idx = file_to_bucket.find(r.file_id.raw).or_else(-1)
            if b_idx < 0:
                b_idx = len(file_buckets)
                file_to_bucket[r.file_id.raw] = b_idx
                file_buckets.append(List[Int]())
            file_buckets[b_idx].append(r_i)

        var primary_spans = Dict[UInt64, Bool]()
        var primary_stmts = Dict[Int, Bool]()

        for i in range(len(self.records)):
            if not self.is_committed[i] or self.is_discarded[i]:
                continue
            ref rec = self.records[i]
            if (
                rec.severity == DiagnosticSeverity.error
                and rec.span.file.is_valid()
                and _cascade_tier(rec.code) == 0
            ):
                var key = (UInt64(rec.span.file.raw) << 32) | UInt64(
                    rec.span.start_byte
                )
                primary_spans[key] = True
                var b_idx = file_to_bucket.find(rec.span.file.raw).or_else(-1)
                if b_idx >= 0:
                    var sidx = Self._find_innermost_stmt_idx(
                        file_buckets[b_idx],
                        stmt_ranges,
                        rec.span.start_byte,
                        rec.span.end_byte,
                    )
                    if sidx >= 0:
                        primary_stmts[sidx] = True

        if (
            len(primary_spans) == 0
            and len(primary_stmts) == 0
            and not has_any_error_stmt
        ):
            return

        for i in range(len(self.records)):
            if not self.is_committed[i] or self.is_discarded[i]:
                continue
            ref rec = self.records[i]
            if (
                rec.severity == DiagnosticSeverity.error
                and rec.span.file.is_valid()
                and _cascade_tier(rec.code) == 2
            ):
                var key = (UInt64(rec.span.file.raw) << 32) | UInt64(
                    rec.span.start_byte
                )
                if key in primary_spans:
                    self.is_discarded[i] = True
                    continue
                var b_idx = file_to_bucket.find(rec.span.file.raw).or_else(-1)
                if b_idx >= 0:
                    var sidx = Self._find_innermost_stmt_idx(
                        file_buckets[b_idx],
                        stmt_ranges,
                        rec.span.start_byte,
                        rec.span.end_byte,
                    )
                    if sidx >= 0 and (
                        sidx in primary_stmts
                        or stmt_ranges[sidx].has_error_child
                    ):
                        self.is_discarded[i] = True
