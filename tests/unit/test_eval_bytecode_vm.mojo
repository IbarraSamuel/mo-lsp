"""Unit tests for M3a Two-Domain gate, 4-segment InterpreterState, -D DefinesTable, TargetDescriptor, materialize[v](), live AST comptime eval, and typed C-FFI policy/ABI."""

from std.collections import ImmSpan, List, Optional
from std.os import listdir, makedirs, remove, rmdir
from std.os.path import exists, isdir, join
from std.subprocess import run
from std.sys.info import CompilationTarget
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from mo_check.diag.engine import DiagnosticEngine
from mo_check.eval.assumptions import (
    EvalBudget,
    EvalContext,
    EvalOutcomeKind,
    PendingDiag,
    WhereAssumptionSet,
    eval_defined_bool,
    eval_defined_dtype,
    eval_defined_int,
    eval_defined_string,
)
from mo_check.eval.comptime_cf import (
    ComptimeCFContext,
    eval_comptime_ast_expr,
    run_phase4_comptime_pass,
)
from mo_check.eval.comptime_ffi import (
    ComptimeFFIPolicy,
    FFIArgKind,
    FFIArgValue,
    FFIInvokeStatus,
    FFILibCache,
    classify_ffi_arg_type,
    classify_ffi_pvalue,
    invoke_ffi_from_libs,
)
from mo_check.eval.comptime_mem import (
    InterpreterState,
    MemoryKind,
    check_comptime_call_eligibility,
    materialize_pvalue,
)
from mo_check.eval.target_env import DefinesTable, TargetDescriptor
from mo_check.ir.ids import (
    DeclId,
    DiagId,
    FileId,
    FileSpan,
    ScopeId,
    SliceSpan,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import OriginArena, OriginMutability
from mo_check.ir.param_expr import PValue, ParamExprNode, ParamExprStore
from mo_check.ir.types import FnMetadata, TypeArena, TypeKind
from mo_check.loader.decl_bridge import DeclMaterializer, ScopeBuilder


def _default_meta(
    is_raising: Bool = False,
    error_type: TypeId = TypeId.INVALID,
    is_async: Bool = False,
) -> FnMetadata:
    return FnMetadata(
        is_raising,
        error_type,
        False,
        False,
        False,
        False,
        False,
        is_async,
        0,
        SliceSpan.EMPTY,
        False,
        -1,
        False,
        SliceSpan.EMPTY,
    )


def _setup_ast_dm(
    mut diag: DiagnosticEngine,
    path: String,
    src: String,
    mut out_fid: FileId,
    mut out_ast_idx: UInt32,
    mut out_fdecl: DeclId,
    mut out_scope: ScopeId,
) -> DeclMaterializer:
    var dm = DeclMaterializer()
    var mod_id = dm.pg.ensure_top_level(dm.arenas)
    out_fid = dm.files.register_file(
        path, src.copy(), mod_id, dm.arenas.interner
    )
    var mod_name = String("mod")
    out_fdecl = ScopeBuilder.index_file_module(
        dm,
        diag,
        out_fid,
        mod_id,
        dm.arenas.interner.intern(mod_name),
        dm.pg.top_level_decl,
        dm.pg.top_level_scope,
    )
    out_ast_idx = dm.files.entries[Int(out_fid.raw)].ast_idx
    out_scope = dm.arenas.decls.get_signature(out_fdecl).members_scope
    return dm^


def _has_diag_code(diag: DiagnosticEngine, code: String) -> Bool:
    for i in range(len(diag.records)):
        if (
            diag.is_committed[i]
            and not diag.is_discarded[i]
            and diag.records[i].code == code
        ):
            return True
    return False


def test_two_domain_eligibility_gate() raises:
    var types = TypeArena()
    var origins = OriginArena()
    var diag = DiagnosticEngine()
    var ctx = EvalContext()
    var sp = FileSpan(FileId(0), 1, 5)

    # 1. Raising function rejected
    var err_t = types.intern(TypeKind.mlir_deferred_type(10))
    var r_raising = check_comptime_call_eligibility(
        _default_meta(is_raising=True, error_type=err_t),
        "bad_raise",
        False,
        "",
        False,
        types,
        origins,
        ctx,
        diag,
        sp,
    )
    assert_true(Bool(r_raising[0]))
    assert_equal(
        diag.get_record(r_raising[0].value()).code, "comptime-raising-call"
    )

    # 2. raises Never allowed (MOCO-4470)
    var r_never = check_comptime_call_eligibility(
        _default_meta(is_raising=True, error_type=types.never_type()),
        "never_raise",
        False,
        "",
        False,
        types,
        origins,
        ctx,
        diag,
        sp,
    )
    assert_false(Bool(r_never[0]))

    # 3. __async def rejected
    var r_async = check_comptime_call_eligibility(
        _default_meta(is_async=True),
        "bad_async",
        False,
        "",
        False,
        types,
        origins,
        ctx,
        diag,
        sp,
    )
    assert_true(Bool(r_async[0]))
    assert_equal(
        diag.get_record(r_async[0].value()).code, "comptime-async-call"
    )

    # 4. Runtime variable rejected unless is_unevaluated_context (type_of/origin_of)
    var r_rt = check_comptime_call_eligibility(
        _default_meta(),
        "f",
        True,
        "rt_var",
        False,
        types,
        origins,
        ctx,
        diag,
        sp,
    )
    assert_true(Bool(r_rt[0]))
    assert_equal(
        diag.get_record(r_rt[0].value()).code, "non-comptime-value-in-comptime"
    )
    var r_uneval = check_comptime_call_eligibility(
        _default_meta(),
        "f",
        True,
        "rt_var",
        True,
        types,
        origins,
        ctx,
        diag,
        sp,
    )
    assert_false(Bool(r_uneval[0]))


def test_interpreter_4_segment_vmem_bounds_uaf_const_write_and_32bit() raises:
    var diag_list = List[PendingDiag]()
    var budget = EvalBudget.default_checker()
    var sp = FileSpan(FileId(0), 2, 10)

    # 64-bit vs 32-bit segment offsets
    var st64 = InterpreterState(64)
    var st32 = InterpreterState(32)
    var h64 = st64.alloc_blob(
        budget, MemoryKind.heap, 16, sp, diag_list
    ).value()
    var s64 = st64.alloc_blob(
        budget, MemoryKind.stack, 16, sp, diag_list
    ).value()
    var c64 = st64.alloc_blob(
        budget, MemoryKind.const_global, 16, sp, diag_list
    ).value()
    assert_equal(st64.blobs[Int(h64)].base_vaddr, UInt64(1_000_000_000))
    assert_equal(st64.blobs[Int(s64)].base_vaddr, UInt64(2_000_000_000))
    assert_equal(st64.blobs[Int(c64)].base_vaddr, UInt64(3_000_000_000))

    var h32 = st32.alloc_blob(
        budget, MemoryKind.heap, 16, sp, diag_list
    ).value()
    assert_equal(st32.blobs[Int(h32)].base_vaddr, UInt64(250_000_000))

    # OOB access
    assert_false(Bool(st64.load_mem(h64, 12, 8, sp, diag_list)))
    assert_equal(diag_list[len(diag_list) - 1].code, "comptime-oob-access")

    # ConstGlobal write rejected
    var b8: List[UInt8] = [1, 2, 3, 4, 5, 6, 7, 8]
    assert_false(st64.store_mem(c64, 0, ImmSpan(b8), None, sp, diag_list))
    assert_equal(diag_list[len(diag_list) - 1].code, "comptime-const-write")

    # Use-after-free rejected
    assert_true(st64.free_blob(h64, sp, diag_list))
    assert_false(Bool(st64.load_mem(h64, 0, 8, sp, diag_list)))
    assert_equal(diag_list[len(diag_list) - 1].code, "comptime-use-after-free")

    # Memory limit cutoff
    var tiny_budget = EvalBudget.default_checker()
    tiny_budget.max_vmem_bytes = 32
    assert_false(
        Bool(st64.alloc_blob(tiny_budget, MemoryKind.heap, 64, sp, diag_list))
    )
    assert_equal(diag_list[len(diag_list) - 1].code, "comptime-memory-limit")


def test_unbounded_loop_fuel_cutoff_moco_5023_and_disallowed_ops() raises:
    # 1. Live AST unbounded while True loop hits [comptime-step-limit] cleanly
    var fid1 = FileId.INVALID
    var ast1: UInt32 = 0
    var fd1 = DeclId.INVALID
    var sc1 = ScopeId.INVALID
    var diag1 = DiagnosticEngine()
    var dm1 = _setup_ast_dm(
        diag1,
        "inf_loop.mojo",
        (
            "def spin() -> Int:\n"
            "    while True:\n"
            "        pass\n"
            "    return 0\n"
            "comptime X = spin()\n"
        ),
        fid1,
        ast1,
        fd1,
        sc1,
    )
    var budget1 = EvalBudget.default_checker()
    budget1.max_steps = 500
    var ctx1 = EvalContext(budget1^, WhereAssumptionSet.empty())
    var cf1 = ComptimeCFContext(DefinesTable(), TargetDescriptor.macos_arm64())
    var x_hits = dm1.arenas.scopes.lookup_local(
        sc1, dm1.arenas.interner.intern("X")
    )
    assert_true(len(x_hits) >= 1)
    if case .some(aref) = dm1.decl_ast_ref.find(x_hits[0]):
        var x_stmt_kind = dm1.files.asts[Int(ast1)].get_stmt(aref[1]).kind
        if case .comptime_decl(cdi) = x_stmt_kind:
            var init_e = (
                dm1.files.asts[Int(ast1)].get_comptime_decl(cdi).init_expr
            )
            var res_inf = eval_comptime_ast_expr(
                fid1, ast1, init_e, sc1, dm1, diag1, ctx1, cf1, True
            )
            assert_true(res_inf.kind == EvalOutcomeKind.error_poisoned)
    assert_true(_has_diag_code(diag1, "comptime-step-limit"))

    # 2. MOCO-5023: call returning empty struct MUST still execute comptime assert!
    var fid2 = FileId.INVALID
    var ast2: UInt32 = 0
    var fd2 = DeclId.INVALID
    var sc2 = ScopeId.INVALID
    var diag2 = DiagnosticEngine()
    var dm2 = _setup_ast_dm(
        diag2,
        "moco_5023.mojo",
        (
            "struct Empty:\n"
            "    pass\n"
            "def check_empty() -> Empty:\n"
            '    comptime assert False, "empty struct assert fired"\n'
            "    return Empty()\n"
            "def caller() -> Int:\n"
            "    _ = check_empty()\n"
            "    return 1\n"
            "comptime R = caller()\n"
        ),
        fid2,
        ast2,
        fd2,
        sc2,
    )
    run_phase4_comptime_pass(dm2, diag2, [fd2], List[String](), 65536)
    assert_true(_has_diag_code(diag2, "comptime-assert-failed"))

    # 3. Disallowed external_call (`fopen`) and asyncrt (`TaskGroup.wait`)
    var fid3 = FileId.INVALID
    var ast3: UInt32 = 0
    var fd3 = DeclId.INVALID
    var sc3 = ScopeId.INVALID
    var diag3 = DiagnosticEngine()
    var dm3 = _setup_ast_dm(
        diag3,
        "disallowed_ext.mojo",
        (
            "def bad_io() -> Int:\n"
            '    return external_call["fopen", Int]()\n'
            "def bad_asyncrt() -> Int:\n"
            '    return external_call["TaskGroup.wait", Int]()\n'
            "comptime A = bad_io()\n"
            "comptime B = bad_asyncrt()\n"
        ),
        fid3,
        ast3,
        fd3,
        sc3,
    )
    run_phase4_comptime_pass(dm3, diag3, [fd3], List[String](), 65536)
    assert_true(_has_diag_code(diag3, "comptime-external-call"))
    assert_true(_has_diag_code(diag3, "comptime-asyncrt-unsupported"))


def test_defines_target_and_materialize_parsed_res() raises:
    var types = TypeArena()
    var origins = OriginArena()
    var interner = StringInterner()
    var diag = DiagnosticEngine()
    var ctx = EvalContext()
    var sp = FileSpan(FileId(0), 4, 15)
    var int_tid = types.intern(TypeKind.mlir_index_type())

    # 1. Pure DefinesTable lookups + EvalContext wrappers (no EvalContext dep in target_env)
    var defines = DefinesTable()
    defines.parse_cli_define("USE_GPU=true")
    defines.parse_cli_define("BATCH=16")
    defines.parse_cli_define("BAD_INT=notanint")
    defines.parse_cli_define("BAD_BOOL=maybe")
    defines.parse_cli_define("DTYPE_OK=float32")
    defines.parse_cli_define("DTYPE_BAD=notadtype")
    defines.parse_cli_define("FLAG")
    assert_true(defines.is_defined("FLAG"))
    assert_false(defines.is_defined("UNSET"))

    var pure_str = defines.lookup_defined_string("BATCH", None, interner)
    assert_true(pure_str.is_ok)
    if case .string_val(sym) = pure_str.value:
        assert_equal(interner.resolve_ref(sym), "16")
    else:
        assert_true(False)

    var pure_bad_int = defines.lookup_defined_int("BAD_INT", None, int_tid)
    assert_false(pure_bad_int.is_ok)
    assert_equal(pure_bad_int.err_code, "comptime-invalid-define")

    var pure_bad_bool = defines.lookup_defined_bool("BAD_BOOL", None)
    assert_false(pure_bad_bool.is_ok)
    assert_equal(pure_bad_bool.err_code, "comptime-invalid-define")

    var pure_undef = defines.lookup_defined_int("UNSET", None, int_tid)
    assert_false(pure_undef.is_ok)
    assert_equal(pure_undef.err_code, "comptime-undefined-env")

    var pure_def_fallback = defines.lookup_defined_int(
        "UNSET", Int64(99), int_tid
    )
    assert_true(pure_def_fallback.is_ok)
    if case .int_val(iv, _) = pure_def_fallback.value:
        assert_equal(iv, Int64(99))
    else:
        assert_true(False)

    var b_res = eval_defined_bool(defines, "USE_GPU", None, ctx, diag, sp)
    assert_true(b_res.kind == EvalOutcomeKind.folded)
    var i_res = eval_defined_int(defines, "BATCH", None, ctx, diag, sp, int_tid)
    if case .int_val(iv, _) = i_res.value:
        assert_equal(iv, Int64(16))
    else:
        assert_true(False)
    var dt_ok = eval_defined_dtype(defines, "DTYPE_OK", None, ctx, diag, sp)
    assert_true(dt_ok.kind == EvalOutcomeKind.folded)
    if case .dtype_val(dc) = dt_ok.value:
        assert_equal(dc, UInt16(81))
    else:
        assert_true(False)
    var dt_bad = eval_defined_dtype(defines, "DTYPE_BAD", None, ctx, diag, sp)
    assert_true(dt_bad.kind == EvalOutcomeKind.error_poisoned)
    var s_ok = eval_defined_string(
        defines, "UNSET", String("fallback"), ctx, diag, sp, interner
    )
    assert_true(s_ok.kind == EvalOutcomeKind.folded)

    # 2. TargetDescriptor predicates & from_triple parsing
    var mac_target = TargetDescriptor.macos_arm64()
    var linux_gpu = TargetDescriptor.linux_x86_64(has_accel=True)
    assert_true(mac_target.is_macos())
    assert_true(mac_target.is_apple_silicon())
    assert_false(mac_target.has_accelerator())
    assert_true(linux_gpu.has_accelerator())
    assert_true(linux_gpu.has_nvidia_gpu_accelerator())

    if case .some(t_mac) = TargetDescriptor.from_triple(
        "arm64-apple-darwin24.0.0"
    ):
        assert_true(t_mac.is_macos() and t_mac.is_arm())
    else:
        assert_true(False)
    if case .some(t_cuda) = TargetDescriptor.from_triple("nvptx64-nvidia-cuda"):
        assert_true(t_cuda.is_nvidia_gpu() and t_cuda.has_accelerator())
    else:
        assert_true(False)
    if case .some(t_amd) = TargetDescriptor.from_triple("amdgcn-amd-amdhsa"):
        assert_true(t_amd.is_amd_gpu() and t_amd.has_accelerator())
    else:
        assert_true(False)
    assert_true(TargetDescriptor.from_triple("not-a-valid-triple") is None)

    # 3. materialize[PARSED_RES]() vs implicit materialization
    var st = InterpreterState()
    var pend = List[PendingDiag]()
    var parsed_res_tid = types.intern(
        TypeKind.struct_type(DeclId(70), SliceSpan.EMPTY)
    )
    var heap_blob = st.alloc_blob(
        ctx.budget, MemoryKind.heap, 32, sp, pend
    ).value()
    var parsed_pv = PValue.mem_ref_val(heap_blob, parsed_res_tid)

    # Implicit materialization of non-ImplicitlyCopyable fails with note
    var mat_imp = materialize_pvalue(
        parsed_pv,
        parsed_res_tid,
        False,
        False,
        "TomlResult",
        "PARSED_RES",
        st,
        0xFFFF_FFFF,
        0,
        ctx,
        types,
        origins,
        diag,
        sp,
    )
    assert_true(mat_imp.kind == EvalOutcomeKind.error_poisoned)
    assert_equal(
        diag.get_record(DiagId(UInt32(diag.total_count() - 1))).code,
        "comptime-non-implicitly-copyable",
    )

    # Explicit materialize[PARSED_RES]() succeeds
    var mat_exp = materialize_pvalue(
        parsed_pv,
        parsed_res_tid,
        True,
        False,
        "TomlResult",
        "PARSED_RES",
        st,
        0xFFFF_FFFF,
        0,
        ctx,
        types,
        origins,
        diag,
        sp,
    )
    assert_true(mat_exp.kind == EvalOutcomeKind.folded)

    # ComptimeOrigin rejected
    var c_orig = origins.intern_comptime_origin(OriginMutability.imm())
    var ref_c_tid = types.intern(TypeKind.ref_type(int_tid, c_orig, 0))
    var mat_co = materialize_pvalue(
        PValue.origin_val(c_orig),
        ref_c_tid,
        True,
        True,
        "Ref",
        "v",
        st,
        0xFFFF_FFFF,
        0,
        ctx,
        types,
        origins,
        diag,
        sp,
    )
    assert_true(mat_co.kind == EvalOutcomeKind.error_poisoned)
    assert_equal(
        diag.get_record(DiagId(UInt32(diag.total_count() - 1))).code,
        "comptime-unmaterializable-origin",
    )

    # self_storage_offset == 0 allowed for stack return slot, != 0 rejected
    var stack_ret_blob = st.alloc_blob(
        ctx.budget, MemoryKind.stack, 16, sp, pend
    ).value()
    var mat_stack_ok = materialize_pvalue(
        PValue.mem_ref_val(stack_ret_blob, parsed_res_tid),
        parsed_res_tid,
        True,
        True,
        "S",
        "s",
        st,
        stack_ret_blob,
        0,
        ctx,
        types,
        origins,
        diag,
        sp,
    )
    assert_true(mat_stack_ok.kind == EvalOutcomeKind.folded)

    var mat_stack_bad = materialize_pvalue(
        PValue.mem_ref_val(stack_ret_blob, parsed_res_tid),
        parsed_res_tid,
        True,
        True,
        "S",
        "s",
        st,
        stack_ret_blob,
        8,
        ctx,
        types,
        origins,
        diag,
        sp,
    )
    assert_true(mat_stack_bad.kind == EvalOutcomeKind.error_poisoned)
    assert_equal(
        diag.get_record(DiagId(UInt32(diag.total_count() - 1))).code,
        "comptime-dangling-memref",
    )


def test_call_fn_register_isolation_and_composite_materialization() raises:
    # 1. Multi-frame AST comptime call local isolation: caller x = 42, callee writes x = 99 -> caller x + callee() == 141
    var fid = FileId.INVALID
    var ast_idx: UInt32 = 0
    var fdecl = DeclId.INVALID
    var mscope = ScopeId.INVALID
    var dm_diag = DiagnosticEngine()
    var dm = _setup_ast_dm(
        dm_diag,
        "call_iso.mojo",
        (
            "def callee() -> Int:\n"
            "    var x = 99\n"
            "    return x\n"
            "def caller() -> Int:\n"
            "    var x = 42\n"
            "    var y = callee()\n"
            "    return x + y\n"
            "comptime RES = caller()\n"
        ),
        fid,
        ast_idx,
        fdecl,
        mscope,
    )
    var eval_ctx = EvalContext()
    var cf_ctx = ComptimeCFContext(
        DefinesTable(), TargetDescriptor.macos_arm64()
    )
    var res_hits = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.intern("RES")
    )
    assert_true(len(res_hits) >= 1)
    if case .some(aref) = dm.decl_ast_ref.find(res_hits[0]):
        var res_stmt_kind = dm.files.asts[Int(ast_idx)].get_stmt(aref[1]).kind
        if case .comptime_decl(cdi) = res_stmt_kind:
            var init_e = (
                dm.files.asts[Int(ast_idx)].get_comptime_decl(cdi).init_expr
            )
            var ev = eval_comptime_ast_expr(
                fid,
                ast_idx,
                init_e,
                mscope,
                dm,
                dm_diag,
                eval_ctx,
                cf_ctx,
                True,
            )
            assert_true(ev.kind == EvalOutcomeKind.folded)
            if case .int_val(iv, _) = ev.value:
                assert_equal(iv, Int64(141))
            else:
                assert_true(False)

    # 2. Composite struct_val wrapping dangling stack mem_ref_val rejected
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var diag = DiagnosticEngine()
    var ctx = EvalContext()
    var sp = FileSpan(FileId(0), 8, 25)
    var int_tid = types.intern(TypeKind.mlir_index_type())

    var st = InterpreterState()
    var pend = List[PendingDiag]()
    var stack_b = st.alloc_blob(
        ctx.budget, MemoryKind.stack, 16, sp, pend
    ).value()
    var wrap_tid = types.intern(
        TypeKind.struct_type(DeclId(80), SliceSpan.EMPTY)
    )
    var inner_mem_eid = exprs.intern(
        ParamExprNode.value(PValue.mem_ref_val(stack_b, int_tid))
    )
    var struct_pv = PValue.struct_val(
        wrap_tid, exprs.push_args([inner_mem_eid])
    )
    var mat_mem = materialize_pvalue(
        struct_pv,
        wrap_tid,
        True,
        True,
        "Wrap",
        "w",
        st,
        0xFFFF_FFFF,
        0,
        ctx,
        types,
        origins,
        exprs,
        diag,
        sp,
    )
    assert_true(mat_mem.kind == EvalOutcomeKind.error_poisoned)
    assert_equal(
        diag.get_record(DiagId(UInt32(diag.total_count() - 1))).code,
        "comptime-dangling-memref",
    )

    # 3. Span[UInt8, ComptimeOrigin] inside struct_type param_span rejected
    var c_orig = origins.intern_comptime_origin(OriginMutability.imm())
    var span_co_tid = types.intern(
        TypeKind.struct_type(
            DeclId(81),
            types.intern_param_slice(
                [
                    exprs.make_type(int_tid),
                    exprs.intern(
                        ParamExprNode.value(PValue.origin_val(c_orig))
                    ),
                ]
            ),
        )
    )
    var mat_span = materialize_pvalue(
        PValue.none_val(),
        span_co_tid,
        True,
        True,
        "Span",
        "s",
        st,
        0xFFFF_FFFF,
        0,
        ctx,
        types,
        origins,
        exprs,
        diag,
        sp,
    )
    assert_true(mat_span.kind == EvalOutcomeKind.error_poisoned)
    assert_equal(
        diag.get_record(DiagId(UInt32(diag.total_count() - 1))).code,
        "comptime-unmaterializable-origin",
    )


def _rm_rf_vm(path: String) raises:
    if not exists(path):
        return
    if isdir(path):
        var items = listdir(path)
        for i in range(len(items)):
            _rm_rf_vm(join(path, items[i]))
        rmdir(path)
    else:
        remove(path)


def test_ffi_gating_malloc_free_and_dylib_execution() raises:
    # 1. allow_comptime_ffi=True with empty interpreter_libs -> comptime-external-call
    var fid1 = FileId.INVALID
    var ast1: UInt32 = 0
    var fd1 = DeclId.INVALID
    var sc1 = ScopeId.INVALID
    var diag1 = DiagnosticEngine()
    var dm1 = _setup_ast_dm(
        diag1,
        "ffi_empty.mojo",
        (
            "def call_c() -> Int:\n"
            '    return external_call["add_mul_i64", Int](5, 9)\n'
            "comptime V = call_c()\n"
        ),
        fid1,
        ast1,
        fd1,
        sc1,
    )
    run_phase4_comptime_pass(
        dm1,
        diag1,
        [fd1],
        List[String](),
        65536,
        allow_comptime_ffi=True,
        interpreter_libs=List[String](),
    )
    assert_true(_has_diag_code(diag1, "comptime-external-call"))

    # 2. allow_comptime_ffi=False with non-empty interpreter_libs -> comptime-external-call
    var fid2 = FileId.INVALID
    var ast2: UInt32 = 0
    var fd2 = DeclId.INVALID
    var sc2 = ScopeId.INVALID
    var diag2 = DiagnosticEngine()
    var dm2 = _setup_ast_dm(
        diag2,
        "ffi_disallowed.mojo",
        (
            "def call_c() -> Int:\n"
            '    return external_call["add_mul_i64", Int](5, 9)\n'
            "comptime V = call_c()\n"
        ),
        fid2,
        ast2,
        fd2,
        sc2,
    )
    var non_empty_libs: List[String] = ["nonexistent.dylib"]
    run_phase4_comptime_pass(
        dm2,
        diag2,
        [fd2],
        List[String](),
        65536,
        allow_comptime_ffi=False,
        interpreter_libs=non_empty_libs,
    )
    assert_true(_has_diag_code(diag2, "comptime-external-call"))

    # 3. malloc and free allowed builtin externs in live AST comptime function
    var fid3 = FileId.INVALID
    var ast3: UInt32 = 0
    var fd3 = DeclId.INVALID
    var sc3 = ScopeId.INVALID
    var diag3 = DiagnosticEngine()
    var dm3 = _setup_ast_dm(
        diag3,
        "ffi_malloc_free.mojo",
        (
            "def use_heap() -> Int:\n"
            '    var p = external_call["malloc", Int](16)\n'
            '    _ = external_call["free", NoneType](p)\n'
            "    return 77\n"
            "comptime R = use_heap()\n"
            "def main():\n"
            "    comptime assert R == 77\n"
        ),
        fid3,
        ast3,
        fd3,
        sc3,
    )
    run_phase4_comptime_pass(dm3, diag3, [fd3], List[String](), 65536)
    assert_equal(diag3.committed_error_count(), 0)

    # 4. Real temp C dylib lookup, typed ABI execution, disabled_lsp rejection & ABI errors
    var root = "build/test_tmp_vm_ffi"
    _rm_rf_vm(root)
    makedirs(root, exist_ok=True)
    try:
        var c_path = join(root, "ffi_test.c")
        var ext_lib = (
            "libffi_test.dylib" if CompilationTarget.is_macos() else "libffi_test.so"
        )
        var lib_path = join(root, ext_lib)
        with open(c_path, "w") as fh:
            fh.write(
                "#include <stdint.h>\n"
                "int64_t add_mul_i64(int64_t a, int64_t b) {\n"
                "    return (a + b) * 3;\n"
                "}\n"
                "int32_t add_i32(int32_t a, int32_t b) {\n"
                "    return a + b;\n"
                "}\n"
                "double scale_f64(double x, int64_t k) {\n"
                "    return x * (double)k;\n"
                "}\n"
            )
        _ = run("cc -shared -fPIC " + c_path + " -o " + lib_path)
        var libs: List[String] = [lib_path]

        # 4a. Valid typed AST comptime external_call (i64, i32, f64)
        var fid_ok = FileId.INVALID
        var ast_ok: UInt32 = 0
        var fd_ok = DeclId.INVALID
        var sc_ok = ScopeId.INVALID
        var diag_ok = DiagnosticEngine()
        var dm_ok = _setup_ast_dm(
            diag_ok,
            "ffi_ok.mojo",
            (
                "def call_ok() -> Int:\n"
                '    return external_call["add_mul_i64", Int](5, 9)\n'
                "comptime V = call_ok()\n"
                "def main():\n"
                "    comptime assert V == 42\n"
            ),
            fid_ok,
            ast_ok,
            fd_ok,
            sc_ok,
        )
        run_phase4_comptime_pass(
            dm_ok,
            diag_ok,
            [fd_ok],
            List[String](),
            65536,
            allow_comptime_ffi=True,
            interpreter_libs=libs,
            ffi_policy=ComptimeFFIPolicy.cli_opt_in_typed,
        )
        assert_equal(diag_ok.committed_error_count(), 0)

        # 4b. ComptimeFFIPolicy.disabled_lsp rejects FFI even when allow_comptime_ffi=True & libs non-empty!
        var fid_lsp = FileId.INVALID
        var ast_lsp: UInt32 = 0
        var fd_lsp = DeclId.INVALID
        var sc_lsp = ScopeId.INVALID
        var diag_lsp = DiagnosticEngine()
        var dm_lsp = _setup_ast_dm(
            diag_lsp,
            "ffi_lsp_disabled.mojo",
            (
                "def call_c() -> Int:\n"
                '    return external_call["add_mul_i64", Int](5, 9)\n'
                "comptime V = call_c()\n"
            ),
            fid_lsp,
            ast_lsp,
            fd_lsp,
            sc_lsp,
        )
        run_phase4_comptime_pass(
            dm_lsp,
            diag_lsp,
            [fd_lsp],
            List[String](),
            65536,
            allow_comptime_ffi=True,
            interpreter_libs=libs,
            ffi_policy=ComptimeFFIPolicy.disabled_lsp,
        )
        assert_true(_has_diag_code(diag_lsp, "comptime-external-call"))

        # 4c. Direct invoke_ffi_from_libs with disabled_lsp never loads library
        var cache_lsp = FFILibCache()
        var r_lsp = invoke_ffi_from_libs(
            "add_mul_i64",
            [FFIArgValue.from_i64(5), FFIArgValue.from_i64(9)],
            FFIArgKind.i64,
            libs,
            cache_lsp,
            ComptimeFFIPolicy.disabled_lsp,
        )
        assert_false(r_lsp.is_ok())
        assert_equal(r_lsp.status, FFIInvokeStatus.policy_disabled)
        assert_equal(r_lsp.err_code, "comptime-external-call")
        assert_equal(len(cache_lsp.handles), 0)

        # 4d. Missing symbol & >6 args -> comptime-external-call
        var fid_miss = FileId.INVALID
        var ast_miss: UInt32 = 0
        var fd_miss = DeclId.INVALID
        var sc_miss = ScopeId.INVALID
        var diag_miss = DiagnosticEngine()
        var dm_miss = _setup_ast_dm(
            diag_miss,
            "ffi_miss.mojo",
            (
                "def call_miss() -> Int:\n"
                '    return external_call["missing_c_symbol", Int]()\n'
                "comptime V = call_miss()\n"
            ),
            fid_miss,
            ast_miss,
            fd_miss,
            sc_miss,
        )
        run_phase4_comptime_pass(
            dm_miss,
            diag_miss,
            [fd_miss],
            List[String](),
            65536,
            allow_comptime_ffi=True,
            interpreter_libs=libs,
        )
        assert_true(_has_diag_code(diag_miss, "comptime-external-call"))

        var fid_over = FileId.INVALID
        var ast_over: UInt32 = 0
        var fd_over = DeclId.INVALID
        var sc_over = ScopeId.INVALID
        var diag_over = DiagnosticEngine()
        var dm_over = _setup_ast_dm(
            diag_over,
            "ffi_over.mojo",
            (
                "def call_over() -> Int:\n    return"
                ' external_call["add_mul_i64", Int](1, 2, 3, 4, 5, 6,'
                " 7)\ncomptime V = call_over()\n"
            ),
            fid_over,
            ast_over,
            fd_over,
            sc_over,
        )
        run_phase4_comptime_pass(
            dm_over,
            diag_over,
            [fd_over],
            List[String](),
            65536,
            allow_comptime_ffi=True,
            interpreter_libs=libs,
        )
        assert_true(_has_diag_code(diag_over, "comptime-external-call"))

        # 4e. Typed FFIArgKind ABI validation: unsupported String arg & Float32/String return rejected
        var fid_bad_abi = FileId.INVALID
        var ast_bad_abi: UInt32 = 0
        var fd_bad_abi = DeclId.INVALID
        var sc_bad_abi = ScopeId.INVALID
        var diag_bad_abi = DiagnosticEngine()
        var dm_bad_abi = _setup_ast_dm(
            diag_bad_abi,
            "ffi_bad_abi.mojo",
            (
                "def call_bad_arg() -> Int:\n    return"
                ' external_call["add_mul_i64", Int]("not_scalar", 1)\ndef'
                " call_bad_ret() -> Float32:\n    return"
                ' external_call["add_mul_i64", Float32](1, 2)\ncomptime A ='
                " call_bad_arg()\ncomptime B = call_bad_ret()\n"
            ),
            fid_bad_abi,
            ast_bad_abi,
            fd_bad_abi,
            sc_bad_abi,
        )
        run_phase4_comptime_pass(
            dm_bad_abi,
            diag_bad_abi,
            [fd_bad_abi],
            List[String](),
            65536,
            allow_comptime_ffi=True,
            interpreter_libs=libs,
        )
        assert_true(
            _has_diag_code(diag_bad_abi, "comptime-ffi-unsupported-abi")
        )

        # 4f. Direct typed ABI dispatch for i32, mixed (f64, i64) -> f64, and void arg rejection
        var cache_t = FFILibCache()
        var r_i32 = invoke_ffi_from_libs(
            "add_i32",
            [FFIArgValue.from_i32(19), FFIArgValue.from_i32(23)],
            FFIArgKind.i32,
            libs,
            cache_t,
        )
        assert_true(r_i32.is_ok())
        assert_equal(r_i32.ret_val.as_i32(), Int32(42))

        var r_f64 = invoke_ffi_from_libs(
            "scale_f64",
            [FFIArgValue.from_f64(2.5), FFIArgValue.from_i64(4)],
            FFIArgKind.f64,
            libs,
            cache_t,
        )
        assert_true(r_f64.is_ok())
        assert_equal(r_f64.ret_val.as_f64(), Float64(10.0))

        var r_void_arg = invoke_ffi_from_libs(
            "add_i32",
            [FFIArgValue.void_val()],
            FFIArgKind.i32,
            libs,
            cache_t,
        )
        assert_false(r_void_arg.is_ok())
        assert_equal(r_void_arg.status, FFIInvokeStatus.unsupported_abi)
        assert_equal(r_void_arg.err_code, "comptime-ffi-unsupported-abi")

        var r_bad_mix = invoke_ffi_from_libs(
            "add_mul_i64",
            [
                FFIArgValue.from_i64(1),
                FFIArgValue.from_f64(2.0),
                FFIArgValue.from_i32(3),
            ],
            FFIArgKind.i64,
            libs,
            cache_t,
        )
        assert_false(r_bad_mix.is_ok())
        assert_equal(r_bad_mix.status, FFIInvokeStatus.unsupported_abi)
        assert_equal(r_bad_mix.err_code, "comptime-ffi-unsupported-abi")

        # 4g. classify_ffi_arg_type / classify_ffi_pvalue unit validation
        var ta = TypeArena()
        var es = ParamExprStore()
        var intern = StringInterner()
        var f32_t = ta.intern(TypeKind.mlir_opaque_type(StringInterner.SYM_F32))
        var f64_t = ta.intern(TypeKind.mlir_opaque_type(StringInterner.SYM_F64))
        var i32_t = ta.intern(TypeKind.mlir_int_type(32, True))
        var u64_t = ta.intern(TypeKind.mlir_int_type(64, False))
        var none_t = ta.none_type()
        assert_true(
            classify_ffi_arg_type(
                ta, dm_ok.arenas.decls, es, intern, f32_t, False
            )
            is None
        )
        assert_equal(
            classify_ffi_arg_type(
                ta, dm_ok.arenas.decls, es, intern, f64_t, False
            ).value(),
            FFIArgKind.f64,
        )
        assert_equal(
            classify_ffi_arg_type(
                ta, dm_ok.arenas.decls, es, intern, i32_t, False
            ).value(),
            FFIArgKind.i32,
        )
        assert_equal(
            classify_ffi_arg_type(
                ta, dm_ok.arenas.decls, es, intern, u64_t, False
            ).value(),
            FFIArgKind.u64,
        )
        assert_true(
            classify_ffi_arg_type(
                ta, dm_ok.arenas.decls, es, intern, none_t, False
            )
            is None
        )
        assert_equal(
            classify_ffi_arg_type(
                ta, dm_ok.arenas.decls, es, intern, none_t, True
            ).value(),
            FFIArgKind.void_ret,
        )
        assert_true(
            classify_ffi_pvalue(
                PValue.string_val(intern.intern("hi")),
                ta,
                dm_ok.arenas.decls,
                es,
                intern,
            )
            is None
        )
    finally:
        _rm_rf_vm(root)


def test_ffi_persistent_handle_state_and_non_contiguous_arg_regs() raises:
    var root = "build/test_tmp_vm_ffi_state"
    _rm_rf_vm(root)
    makedirs(root, exist_ok=True)
    try:
        var c_path = join(root, "ffi_state.c")
        var ext_lib = (
            "libffi_state.dylib" if CompilationTarget.is_macos() else "libffi_state.so"
        )
        var lib_path = join(root, ext_lib)
        with open(c_path, "w") as fh:
            fh.write(
                "#include <stdint.h>\n"
                "static int64_t counter = 100;\n"
                "int64_t c_get_counter(void) { return counter; }\n"
                "void c_bump(int64_t delta) { counter += delta; }\n"
                "int64_t c_weighted3(int64_t a, int64_t b, int64_t c) {\n"
                "    return a * 100 + b * 10 + c;\n"
                "}\n"
            )
        _ = run("cc -shared -fPIC " + c_path + " -o " + lib_path)

        var libs: List[String] = [lib_path]
        var cache = FFILibCache()
        var g0 = invoke_ffi_from_libs(
            "c_get_counter", List[FFIArgValue](), FFIArgKind.i64, libs, cache
        )
        assert_true(g0.is_ok())
        assert_equal(g0.ret_val.as_i64(), Int64(100))

        var bump_args: List[FFIArgValue] = [FFIArgValue.from_i64(7)]
        var b0 = invoke_ffi_from_libs(
            "c_bump", bump_args, FFIArgKind.void_ret, libs, cache
        )
        assert_true(b0.is_ok())

        var g1 = invoke_ffi_from_libs(
            "c_get_counter", List[FFIArgValue](), FFIArgKind.i64, libs, cache
        )
        assert_true(g1.is_ok())
        assert_equal(g1.ret_val.as_i64(), Int64(107))

        # Verify multi-arg AST comptime external_call preserves exact argument ordering
        var fid = FileId.INVALID
        var ast_idx: UInt32 = 0
        var fdecl = DeclId.INVALID
        var mscope = ScopeId.INVALID
        var diag = DiagnosticEngine()
        var dm = _setup_ast_dm(
            diag,
            "ffi_weighted3.mojo",
            (
                "def call_w3() -> Int:\n"
                "    var a = 2\n"
                "    var b = 4\n"
                "    var c = 8\n"
                '    return external_call["c_weighted3", Int](a, b, c)\n'
                "comptime W = call_w3()\n"
                "def main():\n"
                "    comptime assert W == 248\n"
            ),
            fid,
            ast_idx,
            fdecl,
            mscope,
        )
        run_phase4_comptime_pass(
            dm,
            diag,
            [fdecl],
            List[String](),
            65536,
            allow_comptime_ffi=True,
            interpreter_libs=libs,
        )
        assert_equal(diag.committed_error_count(), 0)
    finally:
        _rm_rf_vm(root)


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_eval_bytecode_vm", filter)
    runner.run(
        "test_two_domain_eligibility_gate", test_two_domain_eligibility_gate
    )
    runner.run(
        "test_interpreter_4_segment_vmem_bounds_uaf_const_write_and_32bit",
        test_interpreter_4_segment_vmem_bounds_uaf_const_write_and_32bit,
    )
    runner.run(
        "test_unbounded_loop_fuel_cutoff_moco_5023_and_disallowed_ops",
        test_unbounded_loop_fuel_cutoff_moco_5023_and_disallowed_ops,
    )
    runner.run(
        "test_defines_target_and_materialize_parsed_res",
        test_defines_target_and_materialize_parsed_res,
    )
    runner.run(
        "test_call_fn_register_isolation_and_composite_materialization",
        test_call_fn_register_isolation_and_composite_materialization,
    )
    runner.run(
        "test_ffi_gating_malloc_free_and_dylib_execution",
        test_ffi_gating_malloc_free_and_dylib_execution,
    )
    runner.run(
        "test_ffi_persistent_handle_state_and_non_contiguous_arg_regs",
        test_ffi_persistent_handle_state_and_non_contiguous_arg_regs,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
