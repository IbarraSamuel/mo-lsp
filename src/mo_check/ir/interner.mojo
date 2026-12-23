"""String interner and canonical compiler symbol IDs."""

from std.collections import Dict, List, Optional
from .ids import (
    TAG_BASE,
    TAG_MASK,
    id_local_index,
    id_tier_tag,
    make_tagged_raw,
)


struct StringInterner(Movable, Sized):
    """Maps unique strings to dense UInt32 symbol IDs with reserved canonical symbols.
    """

    comptime SYM_EMPTY: UInt32 = 0
    comptime SYM_CONSTANTS_FIELD: UInt32 = 1
    comptime SYM_SUBTREE_MAGIC: UInt32 = 2
    comptime SYM_SELF: UInt32 = 3
    comptime SYM_SELF_TYPE: UInt32 = 4
    comptime SYM_INIT: UInt32 = 5
    comptime SYM_DEINIT: UInt32 = 6
    comptime SYM_WILDCARD: UInt32 = 7
    comptime SYM_VALUE: UInt32 = 8
    comptime SYM_BF16: UInt32 = 9
    comptime SYM_F16: UInt32 = 10
    comptime SYM_F32: UInt32 = 11
    comptime SYM_F64: UInt32 = 12
    comptime SYM_F80: UInt32 = 13
    comptime SYM_F128: UInt32 = 14

    # Syntax / module / special (15..30)
    comptime SYM_STD: UInt32 = 15
    comptime SYM_BUILTIN: UInt32 = 16
    comptime SYM_PRELUDE: UInt32 = 17
    comptime SYM_UNDERSCORE_SELF: UInt32 = 18
    comptime SYM_MUT: UInt32 = 19
    comptime SYM_ORIGIN: UInt32 = 20
    comptime SYM_ORIGIN_OF: UInt32 = 21
    comptime SYM_DUNDER_ORIGIN_OF: UInt32 = 22
    comptime SYM_MLIR_ATTR: UInt32 = 23
    comptime SYM_MLIR_TYPE: UInt32 = 24
    comptime SYM_MLIR_OP: UInt32 = 25
    comptime SYM_ERROR_FIELD: UInt32 = 26
    comptime SYM_RESULT_FIELD: UInt32 = 27
    comptime SYM_CONFORMANCE: UInt32 = 28
    comptime SYM_NONE_LOWER: UInt32 = 29
    comptime SYM_SOME_LOWER: UInt32 = 30

    # Dunders & lifecycle / operators (31..61)
    comptime SYM_DEL: UInt32 = 31
    comptime SYM_COPYINIT: UInt32 = 32
    comptime SYM_MOVEINIT: UInt32 = 33
    comptime SYM_GETITEM: UInt32 = 34
    comptime SYM_GETITEM_PARAM: UInt32 = 35
    comptime SYM_SETITEM: UInt32 = 36
    comptime SYM_GETATTR: UInt32 = 37
    comptime SYM_GETATTR_PARAM: UInt32 = 38
    comptime SYM_SETATTR: UInt32 = 39
    comptime SYM_CALL: UInt32 = 40
    comptime SYM_LEN: UInt32 = 41
    comptime SYM_BOOL: UInt32 = 42
    comptime SYM_MLIR_BOOL: UInt32 = 43
    comptime SYM_MLIR_INDEX: UInt32 = 44
    comptime SYM_ITER: UInt32 = 45
    comptime SYM_NEXT: UInt32 = 46
    comptime SYM_ENTER: UInt32 = 47
    comptime SYM_EXIT: UInt32 = 48
    comptime SYM_CONTAINS: UInt32 = 49
    comptime SYM_EQ: UInt32 = 50
    comptime SYM_NE: UInt32 = 51
    comptime SYM_LT: UInt32 = 52
    comptime SYM_LE: UInt32 = 53
    comptime SYM_GT: UInt32 = 54
    comptime SYM_GE: UInt32 = 55
    comptime SYM_HASH: UInt32 = 56
    comptime SYM_ADD: UInt32 = 57
    comptime SYM_SUB: UInt32 = 58
    comptime SYM_MUL: UInt32 = 59
    comptime SYM_MERGE_WITH: UInt32 = 60
    comptime SYM_LIST_LITERAL: UInt32 = 61

    # Protocol / origin / enum / decorator members (62..78)
    comptime SYM_LENGTH: UInt32 = 62
    comptime SYM_SIZE: UInt32 = 63
    comptime SYM_VALUES: UInt32 = 64
    comptime SYM_KEYS: UInt32 = 65
    comptime SYM_DTYPE: UInt32 = 66
    comptime SYM_ELEMENT_TYPES: UInt32 = 67
    comptime SYM_IS_MUTABLE: UInt32 = 68
    comptime SYM_ELT_IS_MUTABLE: UInt32 = 69
    comptime SYM_CONTAINS_LOWER: UInt32 = 70
    comptime SYM_UNSAFE_MUT_CAST: UInt32 = 71
    comptime SYM_UNSAFE_ORIGIN_CAST: UInt32 = 72
    comptime SYM_GET_OWNED_INTERIOR: UInt32 = 73
    comptime SYM_GET_ELEMENT: UInt32 = 74
    comptime SYM_UNSAFE_GET_ENUM_PAYLOAD: UInt32 = 75
    comptime SYM_MLIR_ORIGIN: UInt32 = 76
    comptime SYM_MLIR_VALUE: UInt32 = 77
    comptime SYM_OF_UPPER: UInt32 = 78

    # Target / platform / define helpers (79..92)
    comptime SYM_IS_MACOS: UInt32 = 79
    comptime SYM_IS_LINUX: UInt32 = 80
    comptime SYM_IS_WINDOWS: UInt32 = 81
    comptime SYM_IS_ARM: UInt32 = 82
    comptime SYM_IS_X86: UInt32 = 83
    comptime SYM_IS_GPU: UInt32 = 84
    comptime SYM_IS_NVIDIA_GPU: UInt32 = 85
    comptime SYM_IS_AMD_GPU: UInt32 = 86
    comptime SYM_IS_APPLE_GPU: UInt32 = 87
    comptime SYM_HAS_ACCEL: UInt32 = 88
    comptime SYM_IS_DEFINED: UInt32 = 89
    comptime SYM_GET_DEFINED_INT: UInt32 = 90
    comptime SYM_GET_DEFINED_BOOL: UInt32 = 91
    comptime SYM_GET_DEFINED_STRING: UInt32 = 92

    # Variadic / reflection / comptime intrinsics (93..100)
    comptime SYM_REFLECT: UInt32 = 93
    comptime SYM_CONFORMS_TO: UInt32 = 94
    comptime SYM_DOWNCAST: UInt32 = 95
    comptime SYM_MATERIALIZE: UInt32 = 96
    comptime SYM_EXTERNAL_CALL: UInt32 = 97
    comptime SYM_ABORT: UInt32 = 98
    comptime SYM_UNREACHABLE: UInt32 = 99
    comptime SYM_EXPLICIT_DESTROY: UInt32 = 100

    # Additional hot protocol / target / origin helpers (101..123)
    comptime SYM_TYPE_OF: UInt32 = 101
    comptime SYM_DUNDER_TYPE_OF: UInt32 = 102
    comptime SYM_EQUALS_LOWER: UInt32 = 103
    comptime SYM_SUBTREE_UNDER: UInt32 = 104
    comptime SYM_UPCAST: UInt32 = 105
    comptime SYM_REVERSE: UInt32 = 106
    comptime SYM_TS: UInt32 = 107
    comptime SYM_OF_LOWER: UInt32 = 108
    comptime SYM_GET_DEFINED_DTYPE: UInt32 = 109
    comptime SYM_IS_64BIT: UInt32 = 110
    comptime SYM_IS_32BIT: UInt32 = 111
    comptime SYM_IS_CPU: UInt32 = 112
    comptime SYM_IS_RISCV: UInt32 = 113
    comptime SYM_IS_APPLE_SILICON: UInt32 = 114
    comptime SYM_IS_ACCELERATOR: UInt32 = 115
    comptime SYM_IS_METAL: UInt32 = 116
    comptime SYM_HAS_NVIDIA_GPU_ACCEL: UInt32 = 117
    comptime SYM_HAS_AMD_GPU_ACCEL: UInt32 = 118
    comptime SYM_HAS_APPLE_GPU_ACCEL: UInt32 = 119
    comptime SYM_IS_TRIPLE: UInt32 = 120
    comptime SYM_INTERIOR_ORIGIN_UNDER: UInt32 = 121
    comptime SYM_LEN_LOWER: UInt32 = 122
    comptime SYM_ALL_CONFORMS_TO: UInt32 = 123
    comptime SYM_WELL_KNOWN_COUNT: UInt32 = 124

    var _strings: List[String]
    var _map: Dict[String, UInt32]
    var tier_tag: UInt32

    def __init__(out self, tier_tag: UInt32 = TAG_BASE):
        self.tier_tag = tier_tag & TAG_MASK
        self._map = Dict[String, UInt32]()
        if self.tier_tag != TAG_BASE:
            self._strings = List[String]()
            return
        self._strings = List[String](capacity=Int(Self.SYM_WELL_KNOWN_COUNT))
        # 0..14
        _ = self.intern("")
        _ = self.intern("__constants__")
        _ = self.intern("__subtree__")
        _ = self.intern("self")
        _ = self.intern("Self")
        _ = self.intern("__init__")
        _ = self.intern("__deinit__")
        _ = self.intern("_")
        _ = self.intern("value")
        _ = self.intern("bf16")
        _ = self.intern("f16")
        _ = self.intern("f32")
        _ = self.intern("f64")
        _ = self.intern("f80")
        _ = self.intern("f128")
        # 15..30
        _ = self.intern("std")
        _ = self.intern("builtin")
        _ = self.intern("prelude")
        _ = self.intern("_Self")
        _ = self.intern("mut")
        _ = self.intern("origin")
        _ = self.intern("origin_of")
        _ = self.intern("__origin_of")
        _ = self.intern("__mlir_attr")
        _ = self.intern("__mlir_type")
        _ = self.intern("__mlir_op")
        _ = self.intern("__error__")
        _ = self.intern("__result__")
        _ = self.intern("conformance")
        _ = self.intern("none")
        _ = self.intern("some")
        # 31..61
        _ = self.intern("__del__")
        _ = self.intern("__copyinit__")
        _ = self.intern("__moveinit__")
        _ = self.intern("__getitem__")
        _ = self.intern("__getitem_param__")
        _ = self.intern("__setitem__")
        _ = self.intern("__getattr__")
        _ = self.intern("__getattr_param__")
        _ = self.intern("__setattr__")
        _ = self.intern("__call__")
        _ = self.intern("__len__")
        _ = self.intern("__bool__")
        _ = self.intern("__mlir_bool__")
        _ = self.intern("__mlir_index__")
        _ = self.intern("__iter__")
        _ = self.intern("__next__")
        _ = self.intern("__enter__")
        _ = self.intern("__exit__")
        _ = self.intern("__contains__")
        _ = self.intern("__eq__")
        _ = self.intern("__ne__")
        _ = self.intern("__lt__")
        _ = self.intern("__le__")
        _ = self.intern("__gt__")
        _ = self.intern("__ge__")
        _ = self.intern("__hash__")
        _ = self.intern("__add__")
        _ = self.intern("__sub__")
        _ = self.intern("__mul__")
        _ = self.intern("__merge_with__")
        _ = self.intern("__list_literal__")
        # 62..78
        _ = self.intern("length")
        _ = self.intern("size")
        _ = self.intern("values")
        _ = self.intern("keys")
        _ = self.intern("dtype")
        _ = self.intern("element_types")
        _ = self.intern("is_mutable")
        _ = self.intern("elt_is_mutable")
        _ = self.intern("contains")
        _ = self.intern("unsafe_mut_cast")
        _ = self.intern("unsafe_origin_cast")
        _ = self.intern("_get_owned_interior")
        _ = self.intern("_get_element")
        _ = self.intern("_unsafe_get_enum_payload")
        _ = self.intern("_mlir_origin")
        _ = self.intern("_mlir_value")
        _ = self.intern("Of")
        # 79..92
        _ = self.intern("is_macos")
        _ = self.intern("is_linux")
        _ = self.intern("is_windows")
        _ = self.intern("is_arm")
        _ = self.intern("is_x86")
        _ = self.intern("is_gpu")
        _ = self.intern("is_nvidia_gpu")
        _ = self.intern("is_amd_gpu")
        _ = self.intern("is_apple_gpu")
        _ = self.intern("has_accelerator")
        _ = self.intern("is_defined")
        _ = self.intern("get_defined_int")
        _ = self.intern("get_defined_bool")
        _ = self.intern("get_defined_string")
        # 93..100
        _ = self.intern("reflect")
        _ = self.intern("conforms_to")
        _ = self.intern("downcast")
        _ = self.intern("materialize")
        _ = self.intern("external_call")
        _ = self.intern("abort")
        _ = self.intern("unreachable")
        _ = self.intern("explicit_destroy")
        # 101..123
        _ = self.intern("type_of")
        _ = self.intern("__type_of")
        _ = self.intern("equals")
        _ = self.intern("_subtree")
        _ = self.intern("upcast")
        _ = self.intern("reverse")
        _ = self.intern("Ts")
        _ = self.intern("of")
        _ = self.intern("get_defined_dtype")
        _ = self.intern("is_64bit")
        _ = self.intern("is_32bit")
        _ = self.intern("is_cpu")
        _ = self.intern("is_riscv")
        _ = self.intern("is_apple_silicon")
        _ = self.intern("is_accelerator")
        _ = self.intern("is_metal")
        _ = self.intern("has_nvidia_gpu_accelerator")
        _ = self.intern("has_amd_gpu_accelerator")
        _ = self.intern("has_apple_gpu_accelerator")
        _ = self.intern("is_triple")
        _ = self.intern("_InteriorOrigin")
        _ = self.intern("len")
        _ = self.intern("all_conforms_to")

    @staticmethod
    def is_float_mlir_sym(sym: UInt32) -> Bool:
        return sym >= Self.SYM_BF16 and sym <= Self.SYM_F128

    def intern(mut self, s: StringSpan[_]) -> UInt32:
        var owned = String(s)
        if case .some(existing) = self._map.find(owned):
            return existing
        var sym = make_tagged_raw(self.tier_tag, UInt32(len(self._strings)))
        self._strings.append(owned.copy())
        self._map[owned^] = sym
        return sym

    def lookup(self, s: StringSpan[_]) -> Optional[UInt32]:
        return self._map.find(String(s))

    def is_valid_sym(self, sym: UInt32) -> Bool:
        return id_tier_tag(sym) == self.tier_tag and Int(
            id_local_index(sym)
        ) < len(self._strings)

    def resolve(self, sym: UInt32) -> String:
        if id_tier_tag(sym) != self.tier_tag:
            return ""
        var local_idx = Int(id_local_index(sym))
        if local_idx >= len(self._strings):
            return ""
        return self._strings[local_idx]

    def resolve_ref(
        ref self, sym: UInt32
    ) -> ref[List[String]._InteriorOrigin[origin_of(self._strings)]] String:
        return self._strings[Int(id_local_index(sym))]

    def count(self) -> UInt32:
        return UInt32(len(self._strings))

    def __len__(self) -> Int:
        return len(self._strings)


comptime WellKnownSyms = StringInterner
