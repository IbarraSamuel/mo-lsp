"""Salsa `Revision`, `QueryCell[V]`, retained `FileCheckArtifact`, and diagnostic digest hashing."""

from std.collections import List
from std.memory import ImmPointer
from mo_check.diag.engine import DiagnosticEngine, DiagnosticSeverity
from mo_check.eval.comptime_core import Phase4Summary
from mo_check.index.semantic_index import FileSemanticIndex
from mo_check.index.spatial import SpatialSpanIndex
from mo_check.ir.arenas import FileBodyArena
from mo_check.ir.ids import FileId, FileSpan
from mo_check.ir.sync import FrozenArc
from mo_check.sema.infer_core import FileTypedInfo
from mo_check.vfs.snapshot import FileSnapshot

comptime Revision = UInt64

comptime _DIAG_FNV_OFFSET: UInt64 = 14695981039346656037
comptime _DIAG_FNV_PRIME: UInt64 = 1099511628211


@always_inline
def _diag_mix_u64(h: UInt64, v: UInt64) -> UInt64:
    return (h ^ v) * _DIAG_FNV_PRIME


def _diag_mix_str(h_in: UInt64, s: String) -> UInt64:
    var h = _diag_mix_u64(h_in, UInt64(s.byte_length()))
    var bs = s.as_bytes()
    for i in range(len(bs)):
        h = (h ^ UInt64(bs[i])) * _DIAG_FNV_PRIME
    return _diag_mix_u64(h, UInt64(0xFF))


def _sev_code(sev: DiagnosticSeverity) -> UInt64:
    match sev:
        case .error:
            return 0
        case .warning:
            return 1
        case .note:
            return 2


def compute_diag_digest(
    diag: DiagnosticEngine, file_paths: List[String]
) -> UInt64:
    """Compute a deterministic FNV-1a 64-bit digest over ordered, deduplicated
    committed diagnostics so LSP transport can skip unchanged `publishDiagnostics`.
    """
    var indices = diag.ordered_deduplicated_indices(file_paths)
    var h = _diag_mix_u64(_DIAG_FNV_OFFSET, UInt64(len(indices)))
    for i in range(len(indices)):
        ref rec = diag.records[Int(indices[i])]
        var fp = file_paths[Int(rec.span.file.raw)] if (
            rec.span.file.is_valid()
            and Int(rec.span.file.raw) < len(file_paths)
        ) else String("<unknown>")
        h = _diag_mix_str(h, fp)
        h = _diag_mix_u64(h, UInt64(rec.span.start_byte))
        h = _diag_mix_u64(h, UInt64(rec.span.end_byte))
        h = _diag_mix_u64(h, _sev_code(rec.severity))
        h = _diag_mix_str(h, rec.code)
        h = _diag_mix_str(h, rec.message)
        if case .some(cmsg) = rec.custom_else_msg:
            h = _diag_mix_str(h, cmsg)
        h = _diag_mix_u64(h, UInt64(len(rec.notes)))
        for ni in range(len(rec.notes)):
            var np = file_paths[Int(rec.notes[ni].span.file.raw)] if (
                rec.notes[ni].span.file.is_valid()
                and Int(rec.notes[ni].span.file.raw) < len(file_paths)
            ) else String("<unknown>")
            h = _diag_mix_str(h, np)
            h = _diag_mix_u64(h, UInt64(rec.notes[ni].span.start_byte))
            h = _diag_mix_u64(h, UInt64(rec.notes[ni].span.end_byte))
            h = _diag_mix_str(h, rec.notes[ni].message)
    return h


struct QueryCell[V: Deinitable & Movable](Copyable, Movable):
    """Salsa-style memoized query cell tracking `verified_at` and `changed_at` revisions.
    """

    var value: FrozenArc[Self.V]
    var verified_at: Revision
    var changed_at: Revision
    var input_digest: UInt64

    def __init__(
        out self,
        value: FrozenArc[Self.V],
        verified_at: Revision,
        changed_at: Revision,
        input_digest: UInt64 = 0,
    ):
        self.value = value
        self.verified_at = verified_at
        self.changed_at = changed_at
        self.input_digest = input_digest

    def __init__(out self, *, copy: Self):
        self.value = copy.value
        self.verified_at = copy.verified_at
        self.changed_at = copy.changed_at
        self.input_digest = copy.input_digest

    def is_verified_at(self, rev: Revision) -> Bool:
        return self.verified_at >= rev

    def mark_verified(mut self, rev: Revision):
        if rev > self.verified_at:
            self.verified_at = rev

    def get[o: Origin, //](ref[o] self) -> ref[ImmOrigin(o)] Self.V:
        return self.value.get()

    def ptr[o: Origin, //](ref[o] self) -> ImmPointer[Self.V, ImmOrigin(o)]:
        return self.value.ptr()


struct FileCheckArtifact(Movable):
    """Complete retained per-file checking artifact cached in `WorkspaceDb`.

    Retains the `FileSnapshot`, `FileBodyArena` (`TAG_LOCAL`), `FileTypedInfo`
    (with all 6 LSP semantic side tables), `Phase4Summary`, `SpatialSpanIndex`,
    `FileSemanticIndex`, per-file `DiagnosticEngine`, and deterministic `diag_digest`.
    """

    var file_id: FileId
    var path: String
    var file_revision: Revision
    var sig_revision: Revision
    var snapshot: FrozenArc[FileSnapshot]
    var body_arena: FileBodyArena
    var typed_info: FileTypedInfo
    var phase4_summary: Phase4Summary
    var spatial_index: SpatialSpanIndex
    var semantic_index: FileSemanticIndex
    var diag: DiagnosticEngine
    var diag_digest: UInt64
    var cancelled: Bool

    def __init__(
        out self,
        file_id: FileId,
        path: String,
        file_revision: Revision,
        sig_revision: Revision,
        snapshot: FrozenArc[FileSnapshot],
        var body_arena: FileBodyArena,
        var typed_info: FileTypedInfo,
        var phase4_summary: Phase4Summary,
        var spatial_index: SpatialSpanIndex,
        var semantic_index: FileSemanticIndex,
        var diag: DiagnosticEngine,
        diag_digest: UInt64,
        cancelled: Bool = False,
    ):
        self.file_id = file_id
        self.path = path.copy()
        self.file_revision = file_revision
        self.sig_revision = sig_revision
        self.snapshot = snapshot
        self.body_arena = body_arena^
        self.typed_info = typed_info^
        self.phase4_summary = phase4_summary^
        self.spatial_index = spatial_index^
        self.semantic_index = semantic_index^
        self.diag = diag^
        self.diag_digest = diag_digest
        self.cancelled = cancelled
