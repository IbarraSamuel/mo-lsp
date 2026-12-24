"""Demand-driven, `query_db`-memoized compile-time evaluation queries.

Routes declarations from BOTH memory-mapped `FrozenBaseImage` (`BaseImageIrView`)
and source-lowered `CoreModule` (`CoreModuleIrView`) through the exact same
`CoreInterpreter` with zero `mojo_source` vs `mojoc_bytecode` branches.

Keying & invalidation:
- `QUERY_KIND_COMPTIME_VALUE`: keyed by `(QUERY_KIND_COMPTIME_VALUE, decl_id, cfg_hash)`
  (with `sub_id == 0` for default `InterpConfig`).
- `QUERY_KIND_COMPTIME_APPLY`: keyed by `(QUERY_KIND_COMPTIME_APPLY, decl_id, params_hash)`
  where `params_hash` encodes the canonical store-independent parameter tuple
  plus target triple, sorted `-D` defines, and FFI policy so results are shared
  across files and never collide across targets.
- Cycle detection flows directly through `QueryDb`'s active stack, producing
  `IndeterminateReason.CYCLE` with `E_QUERY_CYCLE`.

# upstream: Mojo/lib/Interpreter/ParametricInterpreterState.cpp
# upstream: Mojo/lib/Interpreter/BytecodeInterpreter.cpp
# upstream: Mojo/docs/compiler/overviews/Interpreter.md
"""

from std.collections import Dict, List, Optional

from mo_v4.base import (
    AnalysisResult,
    AnalysisStatus,
    CancelToken,
    DeclId,
    DiagId,
    Diagnostic,
    FNV1A_64_OFFSET_BASIS,
    FileId,
    INVALID_RAW_ID,
    IndeterminateReason,
    Severity,
    SymId,
    TextSpan,
    fnv1a_64_str,
    fnv1a_64_u32,
    fnv1a_64_u64,
    mix64,
)
from mo_v4.core_ir import CoreModule
from mo_v4.mojoc_base import FrozenBaseImage
from mo_v4.query_db import (
    Durability,
    FuelConfig,
    QUERY_KIND_INPUT,
    QUERY_KIND_USER_BASE,
    QueryDb,
    QueryEvaluator,
    QueryKey,
    QueryPayload,
    ValueHash,
)
from mo_v4.resolve import (
    ResolverContext,
    SYMBOL_ORIGIN_BASE,
    SYMBOL_ORIGIN_MODULE,
)

from .eval import (
    BaseImageIrView,
    CoreInterpreter,
    CoreIrSource,
    CoreModuleIrView,
    InterpConfig,
    InterpResult,
)
from .value import ComptimeValue, ComptimeValueStore


# Query kinds assigned above `QUERY_KIND_USER_BASE` (100):
# `resolve` uses +1..+5, `sig` uses +10, `sema_traits` uses +20..+21.
comptime QUERY_KIND_COMPTIME_VALUE: UInt16 = QUERY_KIND_USER_BASE + UInt16(30)
comptime QUERY_KIND_COMPTIME_APPLY: UInt16 = QUERY_KIND_USER_BASE + UInt16(31)

# Reserved input keys matching `mo_v4.resolve` / `mo_v4.sema_traits`.
comptime _BASE_IMAGE_INPUT_RAW_ID: UInt64 = UInt64(0xFFFF_FFFF_FFFF_0001)
comptime _INTERP_MODULE_INPUT_BASE: UInt64 = UInt64(0x8000_0000_0000_0000)

# `QueryPayload.tag` identifying serialized `InterpResult` blobs.
comptime _QUERY_TAG_INTERP_RESULT: UInt32 = UInt32(0x4954_5031)


# ===-----------------------------------------------------------------------===#
# Canonical binary encoding helpers for `QueryPayload`
# ===-----------------------------------------------------------------------===#


@always_inline
def _push_u8(mut out: List[UInt8], v: UInt8):
    out.append(v)


@always_inline
def _push_u32_le(mut out: List[UInt8], v: UInt32):
    out.append(UInt8(v & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(8)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(16)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(24)) & UInt32(0xFF)))


@always_inline
def _push_u64_le(mut out: List[UInt8], v: UInt64):
    for i in range(8):
        out.append(UInt8((v >> UInt64(i * 8)) & UInt64(0xFF)))


def _push_str(mut out: List[UInt8], s: String):
    var bs = s.as_bytes()
    _push_u32_le(out, UInt32(len(bs)))
    for i in range(len(bs)):
        out.append(bs[i])


@always_inline
def _pop_u8(data: Span[UInt8, _], mut cursor: Int) -> Optional[UInt8]:
    if cursor >= len(data):
        return None
    var v = data[cursor]
    cursor += 1
    return Optional(v)


@always_inline
def _pop_u32_le(data: Span[UInt8, _], mut cursor: Int) -> Optional[UInt32]:
    if cursor + 4 > len(data):
        return None
    var v = (
        UInt32(data[cursor])
        | (UInt32(data[cursor + 1]) << UInt32(8))
        | (UInt32(data[cursor + 2]) << UInt32(16))
        | (UInt32(data[cursor + 3]) << UInt32(24))
    )
    cursor += 4
    return Optional(v)


@always_inline
def _pop_u64_le(data: Span[UInt8, _], mut cursor: Int) -> Optional[UInt64]:
    if cursor + 8 > len(data):
        return None
    var v: UInt64 = 0
    for i in range(8):
        v |= UInt64(data[cursor + i]) << UInt64(i * 8)
    cursor += 8
    return Optional(v)


def _pop_str(data: Span[UInt8, _], mut cursor: Int) -> Optional[String]:
    var n_opt = _pop_u32_le(data, cursor)
    if not n_opt:
        return None
    var n = Int(n_opt.unsafe_value())
    if n < 0 or cursor + n > len(data):
        return None
    if n == 0:
        return Optional(String(""))
    var buf = List[UInt8](capacity=n)
    for i in range(n):
        buf.append(data[cursor + i])
    cursor += n
    return Optional(String(from_utf8_lossy=buf))


def _serialize_interp_result(res: InterpResult) -> QueryPayload:
    """Serialize an `InterpResult` into an immutable `QueryPayload` for `QueryDb`."""
    var out = List[UInt8]()
    _push_u8(out, res.status.code)
    _push_u8(out, res.reason.code)
    _push_u64_le(out, res.steps)
    _push_u64_le(out, res.bytes_used)
    var val_bytes = res.values.serialize_value(res.value)
    _push_u32_le(out, UInt32(len(val_bytes)))
    for i in range(len(val_bytes)):
        out.append(val_bytes[i])
    _push_u32_le(out, UInt32(len(res.diagnostics)))
    for i in range(len(res.diagnostics)):
        ref d = res.diagnostics[i]
        _push_u32_le(out, d.id.raw)
        _push_u8(out, d.severity.code)
        _push_u8(out, UInt8(1 if d.depends_on_indeterminate else 0))
        _push_str(out, d.code)
        _push_str(out, d.message)
        _push_str(out, d.span.file_path)
        _push_u32_le(out, d.span.start_byte)
        _push_u32_le(out, d.span.end_byte)
        _push_u32_le(out, d.span.line)
        _push_u32_le(out, d.span.col)
        if case .some(ce) = d.custom_else_message:
            _push_u8(out, UInt8(1))
            _push_str(out, ce)
        else:
            _push_u8(out, UInt8(0))
    var reported = res.bytes_used + UInt64(len(out))
    return QueryPayload(out^, tag=_QUERY_TAG_INTERP_RESULT, reported_bytes=reported)


def _deserialize_interp_result(payload: QueryPayload) -> Optional[InterpResult]:
    """Decode an `InterpResult` previously stored in `QueryDb`."""
    if payload.tag != _QUERY_TAG_INTERP_RESULT:
        return None
    var data = Span(payload.bytes)
    var cursor = 0
    var status_opt = _pop_u8(data, cursor)
    var reason_opt = _pop_u8(data, cursor)
    var steps_opt = _pop_u64_le(data, cursor)
    var bytes_opt = _pop_u64_le(data, cursor)
    var val_len_opt = _pop_u32_le(data, cursor)
    if (
        not status_opt
        or not reason_opt
        or not steps_opt
        or not bytes_opt
        or not val_len_opt
    ):
        return None
    var val_len = Int(val_len_opt.unsafe_value())
    if val_len < 0 or cursor + val_len > len(data):
        return None
    var store = ComptimeValueStore()
    var val_opt = store.deserialize_value(data[cursor : cursor + val_len])
    if not val_opt:
        return None
    cursor += val_len

    var dcount_opt = _pop_u32_le(data, cursor)
    if not dcount_opt:
        return None
    var dcount = Int(dcount_opt.unsafe_value())
    var diags = List[Diagnostic](capacity=dcount)
    for _ in range(dcount):
        var did_opt = _pop_u32_le(data, cursor)
        var sev_opt = _pop_u8(data, cursor)
        var dep_opt = _pop_u8(data, cursor)
        var code_opt = _pop_str(data, cursor)
        var msg_opt = _pop_str(data, cursor)
        var fp_opt = _pop_str(data, cursor)
        var sb_opt = _pop_u32_le(data, cursor)
        var eb_opt = _pop_u32_le(data, cursor)
        var ln_opt = _pop_u32_le(data, cursor)
        var col_opt = _pop_u32_le(data, cursor)
        var has_ce_opt = _pop_u8(data, cursor)
        if (
            not did_opt
            or not sev_opt
            or not dep_opt
            or not code_opt
            or not msg_opt
            or not fp_opt
            or not sb_opt
            or not eb_opt
            or not ln_opt
            or not col_opt
            or not has_ce_opt
        ):
            return None
        var custom_else: Optional[String] = None
        if has_ce_opt.unsafe_value() != UInt8(0):
            var ce_opt = _pop_str(data, cursor)
            if not ce_opt:
                return None
            custom_else = ce_opt
        var span = TextSpan(
            fp_opt.unsafe_value(),
            sb_opt.unsafe_value(),
            eb_opt.unsafe_value(),
            ln_opt.unsafe_value(),
            col_opt.unsafe_value(),
        )
        diags.append(
            Diagnostic(
                id=DiagId(did_opt.unsafe_value()),
                severity=Severity(sev_opt.unsafe_value()),
                code=code_opt.unsafe_value(),
                message=msg_opt.unsafe_value(),
                span=span,
                depends_on_indeterminate=dep_opt.unsafe_value() != UInt8(0),
                custom_else_message=custom_else,
            )
        )
    if cursor != len(data):
        return None
    return Optional(
        InterpResult(
            value=val_opt.unsafe_value(),
            values=store^,
            status=AnalysisStatus(status_opt.unsafe_value()),
            reason=IndeterminateReason(reason_opt.unsafe_value()),
            diagnostics=diags^,
            steps=steps_opt.unsafe_value(),
            bytes_used=bytes_opt.unsafe_value(),
        )
    )


# ===-----------------------------------------------------------------------===#
# Canonical query keys & configuration hashing
# ===-----------------------------------------------------------------------===#


def _sort_strings(mut items: List[String]):
    var n = len(items)
    for i in range(1, n):
        var key = items[i]
        var j = i - 1
        while j >= 0 and items[j] > key:
            items[j + 1] = items[j]
            j -= 1
        items[j + 1] = key


def _hash_interp_config(cfg: InterpConfig) -> UInt64:
    """Fold target triple, FFI policy, and sorted `-D` defines into a stable hash."""
    var h = fnv1a_64_u32(FNV1A_64_OFFSET_BASIS, UInt32(cfg.ffi_policy.code))
    h = fnv1a_64_u64(h, fnv1a_64_str(cfg.target_triple))
    var keys = List[String](capacity=len(cfg.defines))
    for k_ref in cfg.defines.keys():
        keys.append(k_ref)
    _sort_strings(keys)
    h = fnv1a_64_u32(h, UInt32(len(keys)))
    for i in range(len(keys)):
        var k = keys[i]
        h = fnv1a_64_u64(h, fnv1a_64_str(k))
        if case .some(v) = cfg.defines.find(k):
            h = fnv1a_64_u64(h, fnv1a_64_str(v))
    return mix64(h)


def canonical_apply_params_hash(
    params: Span[ComptimeValue, _],
    store: ComptimeValueStore,
    cfg: InterpConfig = InterpConfig(),
) -> UInt64:
    """Compute a canonical cross-file hash for `(params, cfg)` memoization."""
    var pair = store.hash_values_128(params)
    var h = fnv1a_64_u64(pair[0], pair[1])
    h = fnv1a_64_u64(h, _hash_interp_config(cfg))
    return mix64(h)


def comptime_value_key(decl_id: DeclId) -> QueryKey:
    """Canonical `QueryKey` for `eval_comptime_decl` on `decl_id`."""
    return QueryKey.make(QUERY_KIND_COMPTIME_VALUE, UInt64(decl_id.raw), UInt64(0))


def comptime_value_key_for_config(
    decl_id: DeclId, cfg: InterpConfig
) -> QueryKey:
    """Canonical `QueryKey` incorporating target triple, defines, and FFI policy."""
    return QueryKey.make(
        QUERY_KIND_COMPTIME_VALUE,
        UInt64(decl_id.raw),
        _hash_interp_config(cfg),
    )


def comptime_apply_key(decl_id: DeclId, params_hash: UInt64) -> QueryKey:
    """Canonical `QueryKey` for `eval_apply` on `(decl_id, params_hash)`."""
    return QueryKey.make(
        QUERY_KIND_COMPTIME_APPLY, UInt64(decl_id.raw), params_hash
    )


def _base_image_input_key() -> QueryKey:
    return QueryKey.make(QUERY_KIND_INPUT, _BASE_IMAGE_INPUT_RAW_ID, UInt64(0))


def _module_input_key(slot: Int) -> QueryKey:
    return QueryKey.make(
        QUERY_KIND_INPUT, _INTERP_MODULE_INPUT_BASE + UInt64(slot), UInt64(0)
    )


def _hash_core_module(mod: CoreModule) -> ValueHash:
    """Compute a deterministic content digest covering all IR tables of `mod`."""
    var h0 = fnv1a_64_u32(FNV1A_64_OFFSET_BASIS, UInt32(len(mod.decls)))
    var h1 = fnv1a_64_u32(UInt64(0x9E37_79B9_7F4A_7C15), UInt32(len(mod.ops)))
    for i in range(len(mod.strings)):
        h0 = fnv1a_64_u64(h0, fnv1a_64_str(mod.strings.resolve(SymId(UInt32(i)))))
    for i in range(len(mod.decls)):
        ref d = mod.decls[i]
        h0 = fnv1a_64_u32(h0, d.decl_id.raw)
        h0 = fnv1a_64_u32(h0, UInt32(d.kind.code))
        h0 = fnv1a_64_u32(h0, d.flags)
        h0 = fnv1a_64_u32(h0, d.value_expr.raw)
        h0 = fnv1a_64_u32(h0, d.body_region.raw)
        h1 = fnv1a_64_u32(h1, d.param_start)
        h1 = fnv1a_64_u32(h1, d.param_count)
        h1 = fnv1a_64_u32(h1, d.constraint_start)
        h1 = fnv1a_64_u32(h1, d.constraint_count)
    for i in range(len(mod.params)):
        ref p = mod.params[i]
        h0 = fnv1a_64_u32(h0, p.name.raw)
        h0 = fnv1a_64_u32(h0, p.default_expr.raw)
        h0 = fnv1a_64_u32(h0, p.constraint_start)
        h0 = fnv1a_64_u32(h0, p.constraint_count)
    for i in range(len(mod.constraints)):
        ref c = mod.constraints[i]
        h1 = fnv1a_64_u32(h1, UInt32(c.kind))
        h1 = fnv1a_64_u32(h1, c.prop_expr.raw)
        h1 = fnv1a_64_u32(h1, c.lhs_type.raw)
        h1 = fnv1a_64_u32(h1, c.rhs_type.raw)
    for i in range(len(mod.param_exprs.nodes)):
        ref pn = mod.param_exprs.nodes[i]
        h0 = fnv1a_64_u32(h0, UInt32(pn.op.code))
        h0 = fnv1a_64_u32(h0, UInt32(pn.flags))
        h0 = fnv1a_64_u32(h0, pn.sym_id)
        h0 = fnv1a_64_u32(h0, pn.arg_start)
        h0 = fnv1a_64_u32(h0, pn.arg_count)
        h1 = fnv1a_64_u64(h1, pn.payload)
    for i in range(len(mod.param_exprs.args)):
        h1 = fnv1a_64_u32(h1, mod.param_exprs.args[i].raw)
    for i in range(len(mod.regions)):
        ref r = mod.regions[i]
        h0 = fnv1a_64_u32(h0, r.block_start)
        h0 = fnv1a_64_u32(h0, r.block_count)
    for i in range(len(mod.blocks)):
        ref b = mod.blocks[i]
        h1 = fnv1a_64_u32(h1, b.arg_start)
        h1 = fnv1a_64_u32(h1, b.arg_count)
        h1 = fnv1a_64_u32(h1, b.op_start)
        h1 = fnv1a_64_u32(h1, b.op_count)
    for i in range(len(mod.ops)):
        ref op = mod.ops[i]
        h0 = fnv1a_64_u32(h0, UInt32(op.kind.code))
        h0 = fnv1a_64_u32(h0, op.callee_decl.raw)
        h0 = fnv1a_64_u32(h0, op.name_sym.raw)
        h0 = fnv1a_64_u32(h0, op.param_expr.raw)
        h1 = fnv1a_64_u32(h1, op.operand_start)
        h1 = fnv1a_64_u32(h1, op.operand_count)
        h1 = fnv1a_64_u32(h1, op.result_start)
        h1 = fnv1a_64_u32(h1, op.result_count)
        h1 = fnv1a_64_u32(h1, op.region_start)
        h1 = fnv1a_64_u32(h1, op.region_count)
    for i in range(len(mod.operands)):
        h0 = fnv1a_64_u32(h0, mod.operands[i].raw)
    for i in range(len(mod.result_values)):
        h1 = fnv1a_64_u32(h1, mod.result_values[i].raw)
    for i in range(len(mod.block_ops)):
        h0 = fnv1a_64_u32(h0, mod.block_ops[i].raw)
    for i in range(len(mod.region_blocks)):
        h1 = fnv1a_64_u32(h1, mod.region_blocks[i].raw)
    for i in range(len(mod.op_regions)):
        h0 = fnv1a_64_u32(h0, mod.op_regions[i].raw)
    return ValueHash.from_pair(mix64(h0), mix64(h1))


# ===-----------------------------------------------------------------------===#
# Self-contained context for CoreModule + FrozenBaseImage comptime queries
# ===-----------------------------------------------------------------------===#


struct ComptimeContext(Deinitable, not Movable):
    """Owns `QueryDb`, optional `FrozenBaseImage`, and lowered `CoreModule`s.

    Allows evaluating and memoizing both `.mojoc` `FrozenBaseImage` decls and
    source-lowered `CoreModule` decls across files with precise invalidation.
    """

    var db: QueryDb
    var base_image: Optional[FrozenBaseImage]
    var _modules: List[CoreModule]
    var _mod_input_keys: List[QueryKey]
    var _mod_file_ids: List[FileId]
    var _decl_to_mod: Dict[DeclId, Int]
    var _decl_to_local: Dict[DeclId, DeclId]
    var _decl_to_base_idx: Dict[DeclId, UInt32]

    def __init__(
        out self,
        base_image: Optional[FrozenBaseImage] = None,
        fuel_config: FuelConfig = FuelConfig.default(),
        cancel_token: CancelToken = CancelToken.none(),
    ):
        self.db = QueryDb(fuel_config=fuel_config, cancel_token=cancel_token)
        self.base_image = base_image
        self._modules = List[CoreModule]()
        self._mod_input_keys = List[QueryKey]()
        self._mod_file_ids = List[FileId]()
        self._decl_to_mod = Dict[DeclId, Int]()
        self._decl_to_local = Dict[DeclId, DeclId]()
        self._decl_to_base_idx = Dict[DeclId, UInt32]()
        if base_image:
            self._sync_base_image_input(base_image.value())

    def _sync_base_image_input(mut self, image: FrozenBaseImage):
        var bh = ValueHash.from_pair(
            image.header().payload_checksum, image.header().source_checksum
        )
        _ = self.db.set_input(
            _base_image_input_key(),
            bh,
            Durability.HIGH,
            QueryPayload.empty(),
        )

    def set_base_image(mut self, image: FrozenBaseImage):
        self.base_image = Optional(image)
        self._sync_base_image_input(image)

    def register_base_decl(mut self, decl_id: DeclId, base_decl_idx: UInt32):
        """Associate an external `DeclId` with a `FrozenBaseImage` record index."""
        self._decl_to_base_idx[decl_id] = base_decl_idx

    def register_decl(
        mut self, canonical_id: DeclId, slot: Int, local_id: DeclId
    ):
        """Bind a unique canonical `DeclId` to `(module_slot, local_decl_id)`."""
        self._decl_to_mod[canonical_id] = slot
        self._decl_to_local[canonical_id] = local_id

    def _local_decl_for(self, canonical_id: DeclId) -> DeclId:
        if case .some(lid) = self._decl_to_local.find(canonical_id):
            return lid
        return canonical_id

    def register_module(
        mut self,
        var module: CoreModule,
        file_id: FileId = FileId.INVALID,
        durability: Durability = Durability.LOW,
    ) -> Int:
        """Register a lowered `CoreModule` and track its declarations in `QueryDb`."""
        var slot = len(self._modules)
        var ikey = _module_input_key(slot)
        var h = _hash_core_module(module)
        _ = self.db.set_input(ikey, h, durability, QueryPayload.empty())
        for i in range(len(module.decls)):
            var did = module.decls[i].decl_id
            if did.is_valid() and not (did in self._decl_to_mod):
                self._decl_to_mod[did] = slot
                self._decl_to_local[did] = did
        self._modules.append(module^)
        self._mod_input_keys.append(ikey)
        self._mod_file_ids.append(file_id)
        return slot

    def update_module(
        mut self,
        slot: Int,
        var module: CoreModule,
        durability: Durability = Durability.LOW,
    ) -> Bool:
        """Replace module `slot` and bump its `QueryDb` input slot on content change."""
        if slot < 0 or slot >= len(self._modules):
            return False
        var h = _hash_core_module(module)
        for i in range(len(module.decls)):
            var did = module.decls[i].decl_id
            if did.is_valid():
                if case .some(owner) = self._decl_to_mod.find(did):
                    if owner != slot:
                        continue
                self._decl_to_mod[did] = slot
                self._decl_to_local[did] = did
        self._modules[slot] = module^
        return self.db.set_input(
            self._mod_input_keys[slot], h, durability, QueryPayload.empty()
        )

    def has_decl(self, decl_id: DeclId) -> Bool:
        if decl_id in self._decl_to_mod:
            return True
        if decl_id in self._decl_to_base_idx:
            return Bool(self.base_image)
        if case .some(img) = self.base_image:
            return Bool(img.decl_record(decl_id.raw))
        return False


# ===-----------------------------------------------------------------------===#
# Generic `QueryEvaluator` unified across `CoreIrSource`
# ===-----------------------------------------------------------------------===#


struct _InterpQueryEvaluator[S: CoreIrSource & Deinitable](QueryEvaluator):
    """Bridges `CoreInterpreter` into `QueryDb.fetch` for any `CoreIrSource`."""

    var source: Self.S
    var target_decl: DeclId
    var input_key: QueryKey
    var args: List[ComptimeValue]
    var arg_store: ComptimeValueStore
    var cfg: InterpConfig
    var last_result: Optional[InterpResult]

    def __init__(
        out self,
        source: Self.S,
        target_decl: DeclId,
        input_key: QueryKey,
        var args: List[ComptimeValue],
        var arg_store: ComptimeValueStore,
        cfg: InterpConfig,
    ):
        self.source = source.copy()
        self.target_decl = target_decl
        self.input_key = input_key
        self.args = args^
        self.arg_store = arg_store^
        self.cfg = cfg.copy()
        self.last_result = None

    def eval_query(
        mut self, mut db: QueryDb, key: QueryKey
    ) -> AnalysisResult[QueryPayload]:
        _ = key
        # Record dependency on the backing FrozenBaseImage or CoreModule input slot
        # so `QueryDb` inherits its durability and invalidates precisely on edits.
        var inp_res = db.read_input(self.input_key)
        if not inp_res.is_known():
            return AnalysisResult[QueryPayload].indeterminate(inp_res.reason)

        var interp = CoreInterpreter(self.cfg)
        var res = interp.eval_decl_with_args(
            self.source, self.target_decl, self.args, self.arg_store
        )
        self.last_result = Optional(res.copy())
        if res.is_failed():
            var did = DiagId.INVALID
            if len(res.diagnostics) > 0:
                did = res.diagnostics[0].id
            return AnalysisResult[QueryPayload].failed(did)
        if res.is_indeterminate():
            return AnalysisResult[QueryPayload].indeterminate(res.reason)
        return AnalysisResult[QueryPayload].known(_serialize_interp_result(res))


def _indeterminate_interp_result(reason: IndeterminateReason) -> InterpResult:
    return InterpResult(
        value=ComptimeValue.indeterminate(reason),
        values=ComptimeValueStore(),
        status=AnalysisStatus.INDETERMINATE,
        reason=reason,
    )


def _run_interp_query[S: CoreIrSource & Deinitable](
    mut db: QueryDb,
    qkey: QueryKey,
    source: S,
    target_decl: DeclId,
    input_key: QueryKey,
    var args: List[ComptimeValue],
    var arg_store: ComptimeValueStore,
    cfg: InterpConfig,
) -> InterpResult:
    var ev = _InterpQueryEvaluator[S](
        source=source,
        target_decl=target_decl,
        input_key=input_key,
        args=args^,
        arg_store=arg_store^,
        cfg=cfg,
    )
    var qres = db.fetch(qkey, ev)
    if qres.is_known():
        var handle = qres.value.take()
        if case .some(decoded) = _deserialize_interp_result(handle.arc.get()):
            return decoded.copy()
        return _indeterminate_interp_result(IndeterminateReason.UPSTREAM_ERROR)
    if case .some(saved) = ev.last_result:
        return saved.copy()
    if qres.is_indeterminate():
        return _indeterminate_interp_result(qres.reason)
    return InterpResult(
        value=ComptimeValue.indeterminate(IndeterminateReason.UPSTREAM_ERROR),
        values=ComptimeValueStore(),
        status=AnalysisStatus.FAILED,
        reason=IndeterminateReason.NONE,
    )


def _ensure_resolver_base_input(mut ctx: ResolverContext):
    if len(ctx.db.active_stack) > 0:
        return
    if case .some(img) = ctx.state.base_image:
        var bkey = _base_image_input_key()
        if not ctx.db.peek_input_untracked(bkey):
            var bh = ValueHash.from_pair(
                img.header().payload_checksum, img.header().source_checksum
            )
            _ = ctx.db.set_input(
                bkey, bh, Durability.HIGH, QueryPayload.empty()
            )


def _clone_args_copy(
    params: Span[ComptimeValue, _], src_store: ComptimeValueStore
) -> Tuple[List[ComptimeValue], ComptimeValueStore]:
    var dst_store = ComptimeValueStore()
    var dst_args = List[ComptimeValue](capacity=len(params))
    for i in range(len(params)):
        dst_args.append(dst_store.clone_value_from(src_store, params[i]))
    return (dst_args^, dst_store^)


# ===-----------------------------------------------------------------------===#
# Public `eval_comptime_decl` and `eval_apply` APIs
# ===-----------------------------------------------------------------------===#


def eval_comptime_decl(
    mut ctx: ComptimeContext,
    decl_id: DeclId,
    cfg: InterpConfig = InterpConfig(),
) -> InterpResult:
    """Evaluate a zero-arg compile-time declaration with `QueryDb` memoization."""
    var qkey = comptime_value_key(decl_id)
    if case .some(slot) = ctx._decl_to_mod.find(decl_id):
        var ikey = ctx._mod_input_keys[slot]
        var local_id = ctx._local_decl_for(decl_id)
        return _run_interp_query(
            ctx.db,
            qkey,
            CoreModuleIrView(ctx._modules[slot]),
            local_id,
            ikey,
            List[ComptimeValue](),
            ComptimeValueStore(),
            cfg,
        )
    if case .some(img) = ctx.base_image:
        var target = decl_id
        if case .some(mapped) = ctx._decl_to_base_idx.find(decl_id):
            target = DeclId(mapped)
        return _run_interp_query(
            ctx.db,
            qkey,
            BaseImageIrView(img),
            target,
            _base_image_input_key(),
            List[ComptimeValue](),
            ComptimeValueStore(),
            cfg,
        )
    return _indeterminate_interp_result(IndeterminateReason.UNRESOLVED_IMPORT)


def eval_comptime_decl(
    mut ctx: ResolverContext,
    decl_id: DeclId,
    cfg: InterpConfig = InterpConfig(),
) -> InterpResult:
    """Evaluate a zero-arg declaration resolved via `ResolverContext`."""
    _ensure_resolver_base_input(ctx)
    var qkey = comptime_value_key(decl_id)
    var bind_opt = ctx.state._decl_bindings.find(decl_id)
    if not bind_opt:
        return _indeterminate_interp_result(IndeterminateReason.UNRESOLVED_IMPORT)
    var bind = bind_opt.value().copy()
    if (
        bind.source_kind == SYMBOL_ORIGIN_BASE
        or bind.source_kind == SYMBOL_ORIGIN_MODULE
    ) and bind.base_decl_idx != INVALID_RAW_ID:
        if case .some(img) = ctx.state.base_image:
            return _run_interp_query(
                ctx.db,
                qkey,
                BaseImageIrView(img),
                DeclId(bind.base_decl_idx),
                _base_image_input_key(),
                List[ComptimeValue](),
                ComptimeValueStore(),
                cfg,
            )
        return _indeterminate_interp_result(
            IndeterminateReason.UNRESOLVED_IMPORT
        )
    return _indeterminate_interp_result(IndeterminateReason.UNSUPPORTED_OP)


def eval_apply(
    mut ctx: ComptimeContext,
    decl_id: DeclId,
    canonical_param_values: Span[ComptimeValue, _],
    arg_store: ComptimeValueStore,
    cfg: InterpConfig = InterpConfig(),
) -> InterpResult:
    """Evaluate `decl_id[canonical_param_values]` memoized by `(DeclId, params_hash)`."""
    var phash = canonical_apply_params_hash(
        canonical_param_values, arg_store, cfg
    )
    var qkey = comptime_apply_key(decl_id, phash)
    var cloned = _clone_args_copy(canonical_param_values, arg_store)
    var args = cloned[0].copy()
    var store = cloned[1].copy()
    if case .some(slot) = ctx._decl_to_mod.find(decl_id):
        var ikey = ctx._mod_input_keys[slot]
        var local_id = ctx._local_decl_for(decl_id)
        return _run_interp_query(
            ctx.db,
            qkey,
            CoreModuleIrView(ctx._modules[slot]),
            local_id,
            ikey,
            args^,
            store^,
            cfg,
        )
    if case .some(img) = ctx.base_image:
        var target = decl_id
        if case .some(mapped) = ctx._decl_to_base_idx.find(decl_id):
            target = DeclId(mapped)
        return _run_interp_query(
            ctx.db,
            qkey,
            BaseImageIrView(img),
            target,
            _base_image_input_key(),
            args^,
            store^,
            cfg,
        )
    return _indeterminate_interp_result(IndeterminateReason.UNRESOLVED_IMPORT)


def eval_apply(
    mut ctx: ComptimeContext,
    decl_id: DeclId,
    canonical_param_values: Span[ComptimeValue, _],
    cfg: InterpConfig = InterpConfig(),
) -> InterpResult:
    """Convenience overload for scalar/inline `canonical_param_values`."""
    return eval_apply(
        ctx, decl_id, canonical_param_values, ComptimeValueStore(), cfg
    )


def eval_apply(
    mut ctx: ResolverContext,
    decl_id: DeclId,
    canonical_param_values: Span[ComptimeValue, _],
    arg_store: ComptimeValueStore,
    cfg: InterpConfig = InterpConfig(),
) -> InterpResult:
    """Evaluate `decl_id[canonical_param_values]` on a `ResolverContext` declaration."""
    _ensure_resolver_base_input(ctx)
    var phash = canonical_apply_params_hash(
        canonical_param_values, arg_store, cfg
    )
    var qkey = comptime_apply_key(decl_id, phash)
    var bind_opt = ctx.state._decl_bindings.find(decl_id)
    if not bind_opt:
        return _indeterminate_interp_result(IndeterminateReason.UNRESOLVED_IMPORT)
    var bind = bind_opt.value().copy()
    if (
        bind.source_kind == SYMBOL_ORIGIN_BASE
        or bind.source_kind == SYMBOL_ORIGIN_MODULE
    ) and bind.base_decl_idx != INVALID_RAW_ID:
        if case .some(img) = ctx.state.base_image:
            var cloned = _clone_args_copy(canonical_param_values, arg_store)
            var args = cloned[0].copy()
            var store = cloned[1].copy()
            return _run_interp_query(
                ctx.db,
                qkey,
                BaseImageIrView(img),
                DeclId(bind.base_decl_idx),
                _base_image_input_key(),
                args^,
                store^,
                cfg,
            )
        return _indeterminate_interp_result(
            IndeterminateReason.UNRESOLVED_IMPORT
        )
    return _indeterminate_interp_result(IndeterminateReason.UNSUPPORTED_OP)


def eval_apply(
    mut ctx: ResolverContext,
    decl_id: DeclId,
    canonical_param_values: Span[ComptimeValue, _],
    cfg: InterpConfig = InterpConfig(),
) -> InterpResult:
    """Convenience overload for scalar/inline `canonical_param_values`."""
    return eval_apply(
        ctx, decl_id, canonical_param_values, ComptimeValueStore(), cfg
    )
