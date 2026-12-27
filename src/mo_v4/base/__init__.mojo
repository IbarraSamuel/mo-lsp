"""Public surface of `mo_v4.base`."""

from mo_v4.base.arena import BumpArena, DEFAULT_ARENA_CHUNK_SIZE
from mo_v4.base.diag import (
    DiagFixIt,
    DiagNote,
    Diagnostic,
    DiagnosticEngine,
    Severity,
    TextSpan,
    escape_json_string,
    write_json_escaped,
)
from mo_v4.base.hash import (
    FNV1A_64_OFFSET_BASIS,
    FNV1A_64_PRIME,
    fnv1a_64,
    fnv1a_64_extend,
    fnv1a_64_str,
    fnv1a_64_u32,
    fnv1a_64_u64,
    hash128,
    hash128_str,
    mix64,
)
from mo_v4.base.ids import (
    BodyId,
    DeclId,
    DeclKey,
    DiagId,
    ExprId,
    FileId,
    INVALID_RAW_ID,
    ModuleId,
    NodeId,
    OriginId,
    ScopeId,
    SymId,
    TraitId,
    TypeId,
)
from mo_v4.base.interner import (
    INTERNER_LOCAL_LIMIT,
    INTERNER_LOCAL_MASK,
    INTERNER_SHARDS,
    INTERNER_SHARD_MASK,
    ShardedDeclInterner,
    ShardedSymInterner,
    StringInterner,
)
from mo_v4.base.line_index import FileLineIndex, LspPosition, LspRange
from mo_v4.base.persistent_map import PersistentMap, PersistentVec
from mo_v4.base.result import (
    AnalysisResult,
    AnalysisStatus,
    IndeterminateReason,
)
from mo_v4.base.sync import CancelToken, FrozenArc
