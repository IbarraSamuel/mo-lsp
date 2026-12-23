"""Phase 5 Layer 4a: Field-sensitive `StructLayout` flattening, `FieldBitEntry`,
`ValueSpanBits`, `FnLifetimeLayout`, and dual `InitBitvectorState` (`must_init`
+ `may_live`, slot 0 = reachability sentinel)
(`08-value-semantics-and-lifetimes.md` §3.1 & §3.3, `09` §3.1).
"""

from std.collections import (
    Dict,
    List,
    Optional,
    Set,
)
from mo_check.ir.decls import DeclKind
from mo_check.ir.ids import (
    DeclId,
    ExprId,
    FileSpan,
    SliceSpan,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.types import (
    ArgConvention,
    TypeKind,
)
from mo_check.loader.decl_bridge import (
    DeclMaterializer,
    unwrap_import_decl_cached,
)
from mo_check.sema.infer_core import (
    Phase3Summary,
    p3_expr_key,
)
from mo_check.sema.phase5_seal import (
    Phase5SealedData,
    subst_optional_elem_type,
    subst_struct_field_type,
)
from mo_check.syntax.ast import (
    AstBinaryOp,
    AstUnaryOp,
    FileAstArena,
)
from .cfg import (
    CfgOpKind,
    SemanticCFG,
)
from .lifecycle import is_std_decl_kind


comptime MAX_FN_LIFETIME_BITS: Int = 4096
comptime MAX_STRUCT_FLATTEN_DEPTH: Int = 16


enum DestroyMode(Equatable, Hashable, TrivialRegisterPassable):
    """Distinguishes whole-object-only destruction (`deinit self` / partial-`__init__`
    unwind) from full-range destruction (`forget_deinit`, `MaybeUninit.unsafe_forget`,
    non-`deinit self` `lit.ownership.mark_destroyed`, and `pattern_move_out`).
    """

    case whole_obj_only
    case full_range


@fieldwise_init
struct FieldBitEntry(Copyable, Deinitable, Equatable):
    """Flattened field slice inside a `ValueSpanBits` or parent `FieldBitEntry`.
    """

    var field_sym: UInt32
    var field_decl: DeclId
    var field_type: TypeId
    var start_bit: UInt32  # inclusive
    var end_bit: UInt32  # exclusive (`end_bit - 1` is this field's whole-object bit)
    var subfields_span: SliceSpan


@fieldwise_init
struct ValueSpanBits(Copyable, Deinitable, Equatable):
    """Per-local / per-arg contiguous bitvector span (`08` §3.3)."""

    var value_id: UInt32
    var decl_id: DeclId
    var name_sym: UInt32
    var type_id: TypeId
    var convention: ArgConvention
    var start_bit: UInt32  # inclusive leaf start (>= 1; bit 0 = reachability sentinel)
    var end_bit: UInt32  # exclusive (`end_bit - 1` is whole-object bit)
    var is_indirect: Bool
    var is_full_obj_live_on_entry: Bool  # True for `out self` in `__init__`
    var is_param: Bool
    var is_named_out: Bool
    var is_ref_binding: Bool
    var is_capture: Bool
    var is_owned_obligation: Bool
    var fields_span: SliceSpan
    var span: FileSpan


@fieldwise_init
struct PlaceBitRef(Copyable, Deinitable, Equatable):
    """Resolved lvalue place (`x` or `x.f.g`) mapped to exact bit range."""

    var slot_idx: Int
    var start_bit: UInt32
    var end_bit: UInt32
    var is_field: Bool
    var field_sym: UInt32
    var place_name: String
    var place_type: TypeId


struct InitBitvectorState(Copyable, Deinitable, Equatable):
    """Forward uninit (`must_init`) & liveness (`may_live`) bitvector (bit 0 = reachable).
    """

    var bits: List[Bool]

    def __init__(out self, total_bits: Int, reachable: Bool = True):
        var n = max(1, total_bits)
        self.bits = List[Bool](length=n, fill=False)
        self.bits[0] = reachable

    def __init__(out self, *, copy: Self):
        self.bits = copy.bits.copy()

    def __eq__(self, other: Self) -> Bool:
        if len(self.bits) != len(other.bits):
            return False
        for i in range(len(self.bits)):
            if self.bits[i] != other.bits[i]:
                return False
        return True

    def is_reachable(self) -> Bool:
        return len(self.bits) > 0 and self.bits[0]

    def is_all_present_range(self, start_bit: UInt32, end_bit: UInt32) -> Bool:
        var s = Int(start_bit)
        var e = Int(end_bit)
        if s < 1 or e > len(self.bits) or s >= e:
            return True
        for i in range(s, e):
            if not self.bits[i]:
                return False
        return True

    def is_any_present_range(self, start_bit: UInt32, end_bit: UInt32) -> Bool:
        var s = Int(start_bit)
        var e = Int(end_bit)
        if s < 1 or e > len(self.bits) or s >= e:
            return False
        for i in range(s, e):
            if self.bits[i]:
                return True
        return False

    def is_all_missing_range(self, start_bit: UInt32, end_bit: UInt32) -> Bool:
        return not self.is_any_present_range(start_bit, end_bit)

    def is_all_present(self, span: ValueSpanBits) -> Bool:
        return self.is_all_present_range(span.start_bit, span.end_bit)

    def is_any_present(self, span: ValueSpanBits) -> Bool:
        return self.is_any_present_range(span.start_bit, span.end_bit)

    def is_all_missing(self, span: ValueSpanBits) -> Bool:
        return self.is_all_missing_range(span.start_bit, span.end_bit)

    def is_whole_obj_present(self, span: ValueSpanBits) -> Bool:
        var wb = Int(span.end_bit) - 1
        return wb >= 1 and wb < len(self.bits) and self.bits[wb]

    def mark_range_bits(
        mut self, start_bit: UInt32, end_bit: UInt32, value: Bool
    ):
        var s = Int(start_bit)
        var e = Int(end_bit)
        if s < 1:
            s = 1
        if e > len(self.bits):
            e = len(self.bits)
        for i in range(s, e):
            self.bits[i] = value

    def mark_range(mut self, span: ValueSpanBits, value: Bool):
        self.mark_range_bits(span.start_bit, span.end_bit, value)

    def mark_whole_obj_only(mut self, span: ValueSpanBits, value: Bool):
        """Sets ONLY `end_bit - 1` (`deinit self` / partial-`__init__` unwind).
        """
        var wb = Int(span.end_bit) - 1
        if wb >= 1 and wb < len(self.bits):
            self.bits[wb] = value

    def mark_destroyed(mut self, span: ValueSpanBits, mode: DestroyMode):
        """Marks a slot destroyed according to `DestroyMode`:
        - `whole_obj_only`: clears ONLY `end_bit - 1` (`deinit self` / partial-`__init__` unwind).
        - `full_range`: clears `[start_bit, end_bit)` (`forget_deinit`, `MaybeUninit.unsafe_forget`,
          `pattern_move_out`, non-`deinit self` `lit.ownership.mark_destroyed`).
        """
        if mode == DestroyMode.whole_obj_only:
            self.mark_whole_obj_only(span, False)
        else:
            self.mark_range(span, False)

    def mark_place_destroyed(
        mut self, start_bit: UInt32, end_bit: UInt32, mode: DestroyMode
    ):
        """Marks an arbitrary place bit range `[start_bit, end_bit)` destroyed.
        """
        if mode == DestroyMode.whole_obj_only:
            var wb = Int(end_bit) - 1
            if wb >= 1 and wb < len(self.bits):
                self.bits[wb] = False
        else:
            self.mark_range_bits(start_bit, end_bit, False)

    def are_all_leaf_fields_present(self, span: ValueSpanBits) -> Bool:
        if span.end_bit <= span.start_bit + 1:
            return self.is_all_present(span)
        return self.is_all_present_range(span.start_bit, span.end_bit - 1)

    def promote_whole_obj_if_all_leaves_present(mut self, span: ValueSpanBits):
        """Auto-sets `end_bit - 1` when all leaf fields `[start_bit, end_bit - 1)` are set.
        """
        if (
            span.end_bit > span.start_bit + 1
            and self.are_all_leaf_fields_present(span)
        ):
            self.mark_whole_obj_only(span, True)

    def merge_join(mut self, other: InitBitvectorState):
        """Forward definite-init join: intersection across reachable predecessors.
        """
        if not other.is_reachable():
            return
        if not self.is_reachable():
            self.bits = other.bits.copy()
            return
        var n = min(len(self.bits), len(other.bits))
        for i in range(n):
            self.bits[i] = self.bits[i] and other.bits[i]

    def merge_may_be_live(mut self, other: InitBitvectorState):
        """Companion may-live join: union across reachable predecessors."""
        if not other.is_reachable():
            return
        if not self.is_reachable():
            self.bits = other.bits.copy()
            return
        var n = min(len(self.bits), len(other.bits))
        self.bits[0] = True
        for i in range(1, n):
            self.bits[i] = self.bits[i] or other.bits[i]


struct FnLifetimeLayout(Copyable, Movable):
    """Flattened per-function lifetime bitvector layout & place lookup tables.
    """

    var total_bits: Int
    var slots: List[ValueSpanBits]
    var field_pool: List[FieldBitEntry]
    var decl_to_slot: Dict[DeclId, Int]
    var sym_to_slots: Dict[UInt32, List[Int]]

    def __init__(out self):
        self.total_bits = 1  # bit 0 = reachability sentinel
        self.slots = List[ValueSpanBits]()
        self.field_pool = List[FieldBitEntry]()
        self.decl_to_slot = Dict[DeclId, Int]()
        self.sym_to_slots = Dict[UInt32, List[Int]]()

    def __init__(out self, *, copy: Self):
        self.total_bits = copy.total_bits
        self.slots = copy.slots.copy()
        self.field_pool = copy.field_pool.copy()
        self.decl_to_slot = copy.decl_to_slot.copy()
        self.sym_to_slots = copy.sym_to_slots.copy()

    def find_slot_for_decl_or_sym(
        self,
        d: DeclId,
        sym: UInt32,
        expr_span: FileSpan = FileSpan.INVALID,
    ) -> Optional[Int]:
        if d.is_valid():
            if case .some(idx) = self.decl_to_slot.find(d):
                return idx
        if sym != 0:
            if case .some(idxs) = self.sym_to_slots.find(sym):
                if len(idxs) == 1:
                    return idxs[0]
                if len(idxs) > 1:
                    if expr_span.file.is_valid():
                        # 1. Exact/enclosing declaration span match (e.g. `var res = ...` in sibling blocks)
                        for i in range(len(idxs)):
                            ref sl = self.slots[idxs[i]]
                            if (
                                sl.span.file == expr_span.file
                                and sl.span.start_byte <= expr_span.start_byte
                                and expr_span.end_byte <= sl.span.end_byte
                            ):
                                return idxs[i]
                        # 2. Nearest preceding declaration in the same file
                        var best_idx = -1
                        var best_start = UInt32(0)
                        for i in range(len(idxs)):
                            ref sl = self.slots[idxs[i]]
                            if (
                                sl.span.file == expr_span.file
                                and sl.span.start_byte <= expr_span.start_byte
                                and (
                                    best_idx < 0
                                    or sl.span.start_byte >= best_start
                                )
                            ):
                                best_idx = idxs[i]
                                best_start = sl.span.start_byte
                        if best_idx >= 0:
                            return best_idx
                    return idxs[len(idxs) - 1]
        return None

    def direct_fields(self, fspan: SliceSpan) -> List[FieldBitEntry]:
        var out = List[FieldBitEntry]()
        if fspan.is_empty():
            return out^
        var s = Int(fspan.start)
        var e = min(s + Int(fspan.count), len(self.field_pool))
        for i in range(s, e):
            out.append(self.field_pool[i].copy())
        return out^

    def resolve_place_bits(
        self,
        cfg: SemanticCFG,
        ast: FileAstArena,
        place_e: ExprId,
        dm: DeclMaterializer,
        phase3: Phase3Summary,
        hint_decl: DeclId = DeclId.INVALID,
    ) -> Optional[PlaceBitRef]:
        """Resolves `x`, `x.f`, `x.f.g` to exact bit range in `self`."""
        if not place_e.is_valid():
            if hint_decl.is_valid():
                if case .some(hsi) = self.decl_to_slot.find(hint_decl):
                    ref hslot = self.slots[hsi]
                    var hpname = String(
                        dm.arenas.interner.resolve_ref(hslot.name_sym)
                    ) if hslot.name_sym != 0 else String("<var>")
                    return PlaceBitRef(
                        hsi,
                        hslot.start_bit,
                        hslot.end_bit,
                        False,
                        0,
                        hpname,
                        hslot.type_id,
                    )
            return None
        var chain_syms = List[UInt32]()
        var cur = ast.unwrap_parens(place_e)
        var steps = 0
        while cur.is_valid() and steps < 16:
            steps += 1
            var en = ast.get_expr(cur)
            match en.kind:
                case .attr_ref(base, msym, _):
                    chain_syms.append(msym)
                    cur = ast.unwrap_parens(base)
                case .decl_ref(sym, _):
                    var rd = hint_decl if (
                        hint_decl.is_valid() and len(chain_syms) == 0
                    ) else DeclId.INVALID
                    if not rd.is_valid() and cfg.file_id.is_valid():
                        rd = phase3.typed_info.expr_ref_decls.find(
                            p3_expr_key(cfg.file_id, cur)
                        ).or_else(DeclId.INVALID)
                    if rd.is_valid() and dm.arenas.decls.is_valid_id(rd):
                        if rd not in self.decl_to_slot:
                            var rkind = dm.arenas.decls.get_entry(rd).kind
                            if rkind != DeclKind.var_decl:
                                return None
                    var slot_opt = self.find_slot_for_decl_or_sym(
                        rd, sym, en.span
                    )
                    if not slot_opt:
                        return None
                    var si = slot_opt.value()
                    ref slot = self.slots[si]
                    var pname = String(dm.arenas.interner.resolve_ref(sym))
                    if len(chain_syms) == 0:
                        return PlaceBitRef(
                            si,
                            slot.start_bit,
                            slot.end_bit,
                            False,
                            0,
                            pname,
                            slot.type_id,
                        )
                    # Walk field path top-down (reversed from `chain_syms`)
                    var cur_span = slot.fields_span
                    var cur_start = slot.start_bit
                    var cur_end = slot.end_bit
                    var cur_type = slot.type_id
                    var matched_any_field = False
                    var last_fsym = UInt32(0)
                    for ci in range(len(chain_syms) - 1, -1, -1):
                        var fsym = chain_syms[ci]
                        var fnm = String(dm.arenas.interner.resolve_ref(fsym))
                        pname += "." + fnm
                        var found_f = False
                        var s_i = Int(cur_span.start)
                        var e_i = min(
                            s_i + Int(cur_span.count), len(self.field_pool)
                        )
                        for fi in range(s_i, e_i):
                            if self.field_pool[fi].field_sym == fsym:
                                cur_start = self.field_pool[fi].start_bit
                                cur_end = self.field_pool[fi].end_bit
                                cur_type = self.field_pool[fi].field_type
                                cur_span = self.field_pool[fi].subfields_span
                                matched_any_field = True
                                last_fsym = fsym
                                found_f = True
                                break
                        if not found_f:
                            # Opaque/unexpanded struct field (e.g. `self._len` on generic `List[T]`):
                            # recover the actual field's `TypeId` from Phase 3 or the struct's `field_decl`
                            # so overwriting a `Deinitable` field of a linear struct does NOT blame the whole struct!
                            var resolved_ftid = cur_type
                            var resolved_is_f = matched_any_field
                            var resolved_fsym = last_fsym
                            if cfg.file_id.is_valid():
                                if case .some(fcv) = (
                                    phase3.typed_info.expr_cvalues.find(
                                        p3_expr_key(cfg.file_id, place_e)
                                    )
                                ):
                                    if (
                                        fcv.type_id.is_valid()
                                        and not dm.arenas.types.is_error_type(
                                            fcv.type_id
                                        )
                                    ):
                                        resolved_ftid = fcv.type_id
                                        resolved_is_f = True
                                        resolved_fsym = chain_syms[0]
                            if not resolved_is_f and cur_type.is_valid():
                                var ct_f = dm.arenas.types.resolve_canonical(
                                    cur_type
                                )
                                if ct_f.is_valid() and Int(ct_f.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    if case .struct_type(fsd_r, _) = (
                                        dm.arenas.types.get(ct_f).kind
                                    ):
                                        var fsd = fsd_r
                                        var fsd_steps = 0
                                        while (
                                            fsd_steps < 8
                                            and dm.arenas.decls.is_valid_id(fsd)
                                            and dm.arenas.decls.get_entry(
                                                fsd
                                            ).kind
                                            == DeclKind.import_decl
                                        ):
                                            fsd_steps += 1
                                            if case .some(nt_f) = (
                                                dm.import_resolved_target.find(
                                                    fsd
                                                )
                                            ):
                                                fsd = nt_f
                                            else:
                                                break
                                        if dm.arenas.decls.is_valid_id(
                                            fsd
                                        ) and dm.arenas.decls.has_signature(
                                            fsd
                                        ):
                                            var fmsc = (
                                                dm.arenas.decls.get_signature(
                                                    fsd
                                                ).members_scope
                                            )
                                            if fmsc.is_valid():
                                                var fhits = dm.arenas.scopes.lookup_local(
                                                    fmsc, fsym
                                                )
                                                for fhi in range(len(fhits)):
                                                    var fhd = fhits[fhi]
                                                    if (
                                                        dm.arenas.decls.is_valid_id(
                                                            fhd
                                                        )
                                                        and dm.arenas.decls.get_entry(
                                                            fhd
                                                        ).kind
                                                        == DeclKind.field_decl
                                                        and dm.arenas.decls.has_signature(
                                                            fhd
                                                        )
                                                    ):
                                                        var fht = dm.arenas.decls.get_signature(
                                                            fhd
                                                        ).type_id
                                                        if fht.is_valid():
                                                            resolved_ftid = fht
                                                            resolved_is_f = True
                                                            resolved_fsym = fsym
                                                            break
                            return PlaceBitRef(
                                si,
                                cur_start,
                                cur_end,
                                resolved_is_f,
                                resolved_fsym,
                                pname,
                                resolved_ftid,
                            )
                    return PlaceBitRef(
                        si,
                        cur_start,
                        cur_end,
                        matched_any_field,
                        last_fsym,
                        pname,
                        cur_type,
                    )
                case _:
                    return None
        return None


def _canon_tid_ly(dm: DeclMaterializer, tid: TypeId) -> TypeId:
    var nt = Int(dm.arenas.types.count())
    if not tid.is_valid() or Int(tid.raw) >= nt:
        return TypeId.INVALID
    var ct = dm.arenas.types.resolve_canonical(tid)
    return ct if ct.is_valid() and Int(ct.raw) < nt else TypeId.INVALID


def _is_std_opaque_1bit_struct(dm: DeclMaterializer, sd: DeclId) -> Bool:
    """Stdlib structs treated as 1-bit opaque slots (`08` §3.2, §4.2)."""
    if not dm.is_std_package_decl(sd):
        return False
    var sk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
        sd, dm.arenas.decls, dm.arenas.interner
    )
    return (
        sk == StdSymbolKind.maybe_uninit
        or sk == StdSymbolKind.tuple
        or sk == StdSymbolKind.variant
        or sk == StdSymbolKind.pointer
        or sk == StdSymbolKind.unsafe_pointer
        or sk == StdSymbolKind.span
        or sk == StdSymbolKind.int_type
        or sk == StdSymbolKind.uint_type
        or sk == StdSymbolKind.bool_type
        or StdSymbols.is_string_kind(sk)
        or sk == StdSymbolKind.list
        or sk == StdSymbolKind.dict
        or sk == StdSymbolKind.set
        or StdSymbols.is_simd_or_scalar_kind(sk)
        or sk == StdSymbolKind.dtype
        or sk == StdSymbolKind.origin
        or sk == StdSymbolKind.error
        or sk == StdSymbolKind.optional_reg
    )


def _flatten_type_into_layout(
    mut layout: FnLifetimeLayout,
    tid: TypeId,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut active_structs: Set[DeclId],
    depth: Int,
    enclosing_struct: DeclId = DeclId.INVALID,
) -> Tuple[UInt32, UInt32, SliceSpan]:
    """Recursively flattens `tid` into `[start_bit, end_bit)` + direct `fields_span`,
    applying generic `pspan` substitution (`subst_struct_field_type`) so `Box[Linear]`
    and `Optional[T]._value` carry their concrete instantiated field types.
    """
    var start_bit = UInt32(layout.total_bits)
    if (
        depth >= MAX_STRUCT_FLATTEN_DEPTH
        or layout.total_bits + 2 >= MAX_FN_LIFETIME_BITS
    ):
        layout.total_bits += 1
        return (start_bit, UInt32(layout.total_bits), SliceSpan.EMPTY)

    var ct = _canon_tid_ly(dm, tid)
    if not ct.is_valid() or dm.arenas.types.is_error_type(ct):
        layout.total_bits += 1
        return (start_bit, UInt32(layout.total_bits), SliceSpan.EMPTY)

    match dm.arenas.types.get(ct).kind:
        case .struct_type(sd_raw, pspan):
            var sd = unwrap_import_decl_cached(
                dm.arenas.decls, dm.import_resolved_target, sd_raw
            )
            if not dm.arenas.decls.is_valid_id(sd) or sd in active_structs:
                layout.total_bits += 1
                return (start_bit, UInt32(layout.total_bits), SliceSpan.EMPTY)
            var ent = dm.arenas.decls.get_entry(sd).copy()
            if ent.kind != DeclKind.struct_decl or ent.is_erroneous:
                # `__enum` / `__union` / alias -> 1-bit opaque slot
                layout.total_bits += 1
                return (start_bit, UInt32(layout.total_bits), SliceSpan.EMPTY)

            # Stdlib `Optional[T]` -> 2 bits (`_value` with substituted `T` + outer whole-object bit `end_bit - 1`)
            # directly exercising `09` §3.1 (`pattern_move_out` `DestroyMode.full_range` vs `whole_obj_only`)!
            if is_std_decl_kind(dm, sd, StdSymbolKind.optional):
                var val_bit = UInt32(layout.total_bits)
                layout.total_bits += 2
                var f_start_idx = UInt32(len(layout.field_pool))
                var val_sym = dm.arenas.interner.lookup("_value").or_else(
                    UInt32(0)
                )
                var opt_elem_tid = subst_optional_elem_type(
                    sd, pspan, dm, sealed
                )
                layout.field_pool.append(
                    FieldBitEntry(
                        val_sym,
                        DeclId.INVALID,
                        opt_elem_tid,
                        val_bit,
                        val_bit + 1,
                        SliceSpan.EMPTY,
                    )
                )
                return (
                    start_bit,
                    UInt32(layout.total_bits),
                    SliceSpan(f_start_idx, 1),
                )

            if _is_std_opaque_1bit_struct(dm, sd) and not (
                depth == 0
                and enclosing_struct.is_valid()
                and sd == enclosing_struct
            ):
                layout.total_bits += 1
                return (start_bit, UInt32(layout.total_bits), SliceSpan.EMPTY)

            if not dm.arenas.decls.has_body(sd):
                layout.total_bits += 1
                return (start_bit, UInt32(layout.total_bits), SliceSpan.EMPTY)

            var chv = dm.arenas.decls.decl_ids_view(
                dm.arenas.decls.get_body(sd).child_decls
            )
            var fds = List[DeclId]()
            for ci in range(len(chv)):
                if (
                    dm.arenas.decls.is_valid_id(chv[ci])
                    and dm.arenas.decls.get_entry(chv[ci]).kind
                    == DeclKind.field_decl
                ):
                    fds.append(chv[ci])
            if len(fds) == 0:
                layout.total_bits += 1
                return (start_bit, UInt32(layout.total_bits), SliceSpan.EMPTY)

            active_structs.add(sd)
            var entries = List[FieldBitEntry](capacity=len(fds))
            for fi in range(len(fds)):
                var fd = fds[fi]
                var fe = dm.arenas.decls.get_entry(fd).copy()
                var raw_ftid = dm.arenas.decls.get_signature(fd).type_id if (
                    dm.arenas.decls.has_signature(fd)
                ) else TypeId.INVALID
                var ftid = subst_struct_field_type(
                    raw_ftid, sd, pspan, dm, sealed, ct
                )
                var sub = _flatten_type_into_layout(
                    layout, ftid, dm, sealed, active_structs, depth + 1
                )
                entries.append(
                    FieldBitEntry(fe.name_sym, fd, ftid, sub[0], sub[1], sub[2])
                )
            active_structs.discard(sd)

            # Append trailing whole-object bit (`end_bit - 1`)
            layout.total_bits += 1
            var f_pool_start = UInt32(len(layout.field_pool))
            for ei in range(len(entries)):
                layout.field_pool.append(entries[ei].copy())
            return (
                start_bit,
                UInt32(layout.total_bits),
                SliceSpan(f_pool_start, UInt32(len(entries))),
            )

        case _:
            layout.total_bits += 1
            return (start_bit, UInt32(layout.total_bits), SliceSpan.EMPTY)


def build_fn_lifetime_layout(
    cfg: SemanticCFG,
    dm: DeclMaterializer,
    sealed: Phase5SealedData = Phase5SealedData(),
) -> FnLifetimeLayout:
    """Builds the flattened `FnLifetimeLayout` for every `CfgValueMeta` in `cfg`.
    """
    var layout = FnLifetimeLayout()
    var active = Set[DeclId]()
    var enc_struct = DeclId.INVALID
    if dm.arenas.decls.is_valid_id(cfg.fn_decl):
        var pdecl_fn = unwrap_import_decl_cached(
            dm.arenas.decls,
            dm.import_resolved_target,
            dm.arenas.decls.get_entry(cfg.fn_decl).parent_decl,
        )
        if (
            dm.arenas.decls.is_valid_id(pdecl_fn)
            and dm.arenas.decls.get_entry(pdecl_fn).kind == DeclKind.struct_decl
        ):
            enc_struct = pdecl_fn
    for vi in range(len(cfg.values)):
        var vm = cfg.values[vi].copy()
        var flat = _flatten_type_into_layout(
            layout, vm.type_id, dm, sealed, active, 0, enc_struct
        )
        var is_out_self = (
            vm.is_param
            and vm.convention == ArgConvention.out
            and vm.name_sym == StringInterner.SYM_SELF
        )
        var is_owned = False
        if not vm.is_capture and not vm.is_ref_binding:
            if vm.is_param:
                is_owned = (
                    vm.convention == ArgConvention.owned_var
                    or vm.convention == ArgConvention.deinit_arg
                )
            else:
                is_owned = True
        var slot_idx = len(layout.slots)
        layout.slots.append(
            ValueSpanBits(
                value_id=vm.id.raw,
                decl_id=vm.decl_id,
                name_sym=vm.name_sym,
                type_id=vm.type_id,
                convention=vm.convention,
                start_bit=flat[0],
                end_bit=flat[1],
                is_indirect=vm.is_ref_binding,
                is_full_obj_live_on_entry=is_out_self,
                is_param=vm.is_param,
                is_named_out=vm.is_named_out,
                is_ref_binding=vm.is_ref_binding,
                is_capture=vm.is_capture,
                is_owned_obligation=is_owned,
                fields_span=flat[2],
                span=vm.span,
            )
        )
        if vm.decl_id.is_valid():
            layout.decl_to_slot[vm.decl_id] = slot_idx
        if vm.name_sym != 0:
            var existing = layout.sym_to_slots.find(vm.name_sym).or_else(
                List[Int]()
            )
            existing.append(slot_idx)
            layout.sym_to_slots[vm.name_sym] = existing^

    # Also collect pattern-bound `var x` / `ref x` / `x` slots from `CfgMatchArmMeta`
    # and `CfgOpKind.rebind` that Phase 3 did not add to `fn_local_bindings`, tracking
    # binding mode strictly per `ExprId` so sibling arms (`var x` vs `ref x`) never collide.
    if cfg.file_id.is_valid() and Int(cfg.ast_idx) < len(dm.files.asts):
        var pat_expr_mode = Dict[ExprId, UInt8]()
        for mi in range(len(cfg.match_arm_metas)):
            var pwork: List[Tuple[ExprId, UInt8]] = [
                (cfg.match_arm_metas[mi].pattern_expr, UInt8(0))
            ]
            var psteps = 0
            while len(pwork) > 0 and psteps < 64:
                psteps += 1
                var item = pwork.pop()
                var pe = dm.files.asts[Int(cfg.ast_idx)].unwrap_parens(item[0])
                var mode = item[1]  # 0=imm/borrow, 1=var_pat, 2=ref_pat
                if not pe.is_valid():
                    continue
                match dm.files.asts[Int(cfg.ast_idx)].get_expr(pe).kind:
                    case .unary_op(uop, inner):
                        if uop == AstUnaryOp.var_pat:
                            pwork.append((inner, UInt8(1)))
                        elif uop == AstUnaryOp.ref_pat:
                            pwork.append((inner, UInt8(2)))
                        else:
                            pwork.append((inner, mode))
                    case .decl_ref(psym, _):
                        if psym != 0 and psym != StringInterner.SYM_WILDCARD:
                            pat_expr_mode[pe] = mode
                    case .call(_, asp):
                        var av = dm.files.asts[Int(cfg.ast_idx)].view_call_args(
                            asp
                        )
                        for ai in range(len(av)):
                            pwork.append((av[ai].value, mode))
                    case .tuple_lit(esp) | .list_lit(esp):
                        var ev = dm.files.asts[Int(cfg.ast_idx)].view_expr_ids(
                            esp
                        )
                        for ei in range(len(ev)):
                            pwork.append((ev[ei], mode))
                    case .binary_op(bop, l, r):
                        if (
                            bop == AstBinaryOp.bit_or
                            or bop == AstBinaryOp.as_pat
                        ):
                            pwork.append((r, mode))
                            pwork.append((l, mode))
                    case _:
                        pass

        var seen_rebind_exprs = Set[ExprId]()
        for oi in range(len(cfg.ops)):
            ref op = cfg.ops[oi]
            if op.kind != CfgOpKind.rebind or not op.target_expr.is_valid():
                continue
            var tu = dm.files.asts[Int(cfg.ast_idx)].unwrap_parens(
                op.target_expr
            )
            if not tu.is_valid() or tu in seen_rebind_exprs:
                continue
            var tu_kind = dm.files.asts[Int(cfg.ast_idx)].get_expr(tu).kind
            if case .decl_ref(tsym, _) = tu_kind:
                var tsym_val = tsym
                if tsym_val == 0 or tsym_val == StringInterner.SYM_WILDCARD:
                    continue
                if (
                    op.target_decl.is_valid()
                    and op.target_decl in layout.decl_to_slot
                ):
                    continue
                var pmode = pat_expr_mode.find(tu).or_else(UInt8(0))
                var is_var_pat = pmode == 1
                var is_ref_pat = not is_var_pat
                if (
                    not op.target_decl.is_valid()
                    and tu not in pat_expr_mode
                    and tsym_val in layout.sym_to_slots
                ):
                    continue
                seen_rebind_exprs.add(tu)
                var flat_p = _flatten_type_into_layout(
                    layout, op.type_id, dm, sealed, active, 0
                )
                var s_idx = len(layout.slots)
                layout.slots.append(
                    ValueSpanBits(
                        value_id=UInt32(s_idx),
                        decl_id=op.target_decl,
                        name_sym=tsym_val,
                        type_id=op.type_id,
                        convention=(
                            ArgConvention.owned_var if is_var_pat else (
                                ArgConvention.ref_arg
                            )
                        ),
                        start_bit=flat_p[0],
                        end_bit=flat_p[1],
                        is_indirect=is_ref_pat,
                        is_full_obj_live_on_entry=False,
                        is_param=False,
                        is_named_out=False,
                        is_ref_binding=is_ref_pat,
                        is_capture=False,
                        is_owned_obligation=is_var_pat,
                        fields_span=SliceSpan.EMPTY if flat_p[
                            2
                        ].is_empty() else flat_p[2],
                        span=op.span,
                    )
                )
                if op.target_decl.is_valid():
                    layout.decl_to_slot[op.target_decl] = s_idx
                var existing_p = layout.sym_to_slots.find(tsym).or_else(
                    List[Int]()
                )
                existing_p.append(s_idx)
                layout.sym_to_slots[tsym] = existing_p^

    return layout^
