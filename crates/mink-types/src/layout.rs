use mink_diagnostics::{Diagnostic, DiagnosticBag};
use mink_span::{Interner, Span};

use crate::{EnumDef, EnumId, OwnerType, StructDef, StructId, TyId, TyKind, TypeArena};

/// Concrete memory layout and GC pointer bitmap for a Mink type.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TypeLayout {
    pub size: u32,
    pub align: u32,
    /// Byte offsets for each field (struct) or element (tuple).
    pub field_offsets: Vec<u32>,
    /// Bit `i` is set when the 8-byte word at `i * 8` holds a GC pointer.
    pub ptr_bitmap: u64,
}

/// Memory layout for a tagged union (`enum`, `Option[T]`, `Result[T, E]`).
/// Tag (`u32`) is stored at byte offset `0`; variant payloads begin at `payload_offset`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct EnumLayout {
    pub size: u32,
    pub align: u32,
    pub payload_offset: u32,
    /// Absolute byte offsets (from enum base) for each variant's payload fields.
    pub variant_field_offsets: Vec<Vec<u32>>,
    pub ptr_bitmap: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VisitState {
    Unvisited,
    Visiting,
    Done,
}

/// Verifies that no struct or enum contains itself directly by value (infinite size).
pub fn check_type_cycles(
    types: &TypeArena,
    structs: &[StructDef],
    enums: &[EnumDef],
    interner: &Interner,
    diagnostics: &mut DiagnosticBag,
) {
    let mut struct_state = vec![VisitState::Unvisited; structs.len()];
    let mut enum_state = vec![VisitState::Unvisited; enums.len()];

    for idx in 0..structs.len() {
        if struct_state[idx] == VisitState::Unvisited {
            visit_owner(
                OwnerType::Struct(StructId(idx as u32)),
                types,
                structs,
                enums,
                interner,
                &mut struct_state,
                &mut enum_state,
                diagnostics,
            );
        }
    }
    for idx in 0..enums.len() {
        if enum_state[idx] == VisitState::Unvisited {
            visit_owner(
                OwnerType::Enum(EnumId(idx as u32)),
                types,
                structs,
                enums,
                interner,
                &mut struct_state,
                &mut enum_state,
                diagnostics,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn visit_owner(
    owner: OwnerType,
    types: &TypeArena,
    structs: &[StructDef],
    enums: &[EnumDef],
    interner: &Interner,
    struct_state: &mut [VisitState],
    enum_state: &mut [VisitState],
    diagnostics: &mut DiagnosticBag,
) {
    match owner {
        OwnerType::Struct(sid) => {
            struct_state[sid.index()] = VisitState::Visiting;
            let def = &structs[sid.index()];
            for field in &def.fields {
                visit_value_ty(
                    field.ty,
                    owner,
                    field.name_span,
                    types,
                    structs,
                    enums,
                    interner,
                    struct_state,
                    enum_state,
                    diagnostics,
                );
            }
            struct_state[sid.index()] = VisitState::Done;
        }
        OwnerType::Enum(eid) => {
            enum_state[eid.index()] = VisitState::Visiting;
            let def = &enums[eid.index()];
            for variant in &def.variants {
                for &fty in &variant.fields {
                    visit_value_ty(
                        fty,
                        owner,
                        variant.name_span,
                        types,
                        structs,
                        enums,
                        interner,
                        struct_state,
                        enum_state,
                        diagnostics,
                    );
                }
            }
            enum_state[eid.index()] = VisitState::Done;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn visit_value_ty(
    ty: TyId,
    owner: OwnerType,
    member_span: Span,
    types: &TypeArena,
    structs: &[StructDef],
    enums: &[EnumDef],
    interner: &Interner,
    struct_state: &mut [VisitState],
    enum_state: &mut [VisitState],
    diagnostics: &mut DiagnosticBag,
) {
    match types.kind(ty) {
        TyKind::Struct(target, _) => match struct_state[target.index()] {
            VisitState::Visiting => {
                report_cycle(
                    owner,
                    interner.resolve(structs[target.index()].name),
                    member_span,
                    structs,
                    enums,
                    interner,
                    diagnostics,
                );
            }
            VisitState::Unvisited => {
                visit_owner(
                    OwnerType::Struct(*target),
                    types,
                    structs,
                    enums,
                    interner,
                    struct_state,
                    enum_state,
                    diagnostics,
                );
            }
            VisitState::Done => {}
        },
        TyKind::Enum(target, _) => match enum_state[target.index()] {
            VisitState::Visiting => {
                report_cycle(
                    owner,
                    interner.resolve(enums[target.index()].name),
                    member_span,
                    structs,
                    enums,
                    interner,
                    diagnostics,
                );
            }
            VisitState::Unvisited => {
                visit_owner(
                    OwnerType::Enum(*target),
                    types,
                    structs,
                    enums,
                    interner,
                    struct_state,
                    enum_state,
                    diagnostics,
                );
            }
            VisitState::Done => {}
        },
        TyKind::Option(inner) => {
            visit_value_ty(
                *inner,
                owner,
                member_span,
                types,
                structs,
                enums,
                interner,
                struct_state,
                enum_state,
                diagnostics,
            );
        }
        TyKind::Result(ok, err) => {
            visit_value_ty(
                *ok,
                owner,
                member_span,
                types,
                structs,
                enums,
                interner,
                struct_state,
                enum_state,
                diagnostics,
            );
            visit_value_ty(
                *err,
                owner,
                member_span,
                types,
                structs,
                enums,
                interner,
                struct_state,
                enum_state,
                diagnostics,
            );
        }
        TyKind::Tuple(elems) => {
            for &elem in elems {
                visit_value_ty(
                    elem,
                    owner,
                    member_span,
                    types,
                    structs,
                    enums,
                    interner,
                    struct_state,
                    enum_state,
                    diagnostics,
                );
            }
        }
        _ => {}
    }
}

fn report_cycle(
    owner: OwnerType,
    target_name: &str,
    member_span: Span,
    structs: &[StructDef],
    enums: &[EnumDef],
    interner: &Interner,
    diagnostics: &mut DiagnosticBag,
) {
    match owner {
        OwnerType::Struct(sid) => {
            let name = interner.resolve(structs[sid.index()].name);
            diagnostics.push(
                Diagnostic::error(format!("recursive struct `{name}` has infinite size"))
                    .with_code("E0220")
                    .with_label(member_span, "recursive field without indirection")
                    .with_help(format!("use a pointer `*{target_name}` to break the cycle")),
            );
        }
        OwnerType::Enum(eid) => {
            let name = interner.resolve(enums[eid.index()].name);
            diagnostics.push(
                Diagnostic::error(format!("recursive enum `{name}` has infinite size"))
                    .with_code("E0240")
                    .with_label(member_span, "recursive variant without indirection")
                    .with_help(format!("use a pointer `*{target_name}` to break the cycle")),
            );
        }
    }
}

#[inline]
const fn align_up(offset: u32, align: u32) -> u32 {
    if align <= 1 {
        offset
    } else {
        (offset + align - 1) & !(align - 1)
    }
}

/// Computes the deterministic C/Go-aligned [`TypeLayout`] for any concrete `ty`.
pub fn layout_of(
    ty: TyId,
    types: &mut TypeArena,
    structs: &[StructDef],
    enums: &[EnumDef],
) -> TypeLayout {
    match types.kind(ty).clone() {
        TyKind::Unit | TyKind::Error | TyKind::TypeVar(_) | TyKind::Param(_, _) | TyKind::Assoc { .. } => {
            TypeLayout {
                size: 0,
                align: 1,
                field_offsets: Vec::new(),
                ptr_bitmap: 0,
            }
        }
        TyKind::Bool | TyKind::I8 | TyKind::U8 => TypeLayout {
            size: 1,
            align: 1,
            field_offsets: Vec::new(),
            ptr_bitmap: 0,
        },
        TyKind::I16 | TyKind::U16 => TypeLayout {
            size: 2,
            align: 2,
            field_offsets: Vec::new(),
            ptr_bitmap: 0,
        },
        TyKind::I32 | TyKind::U32 | TyKind::F32 => TypeLayout {
            size: 4,
            align: 4,
            field_offsets: Vec::new(),
            ptr_bitmap: 0,
        },
        TyKind::Int
        | TyKind::Uint
        | TyKind::I64
        | TyKind::U64
        | TyKind::F64
        | TyKind::IntVar(_)
        | TyKind::FloatVar(_)
        | TyKind::Ast => TypeLayout {
            size: 8,
            align: 8,
            field_offsets: Vec::new(),
            ptr_bitmap: 0,
        },
        TyKind::Ptr(_) | TyKind::Map(_, _) | TyKind::Chan(_) => TypeLayout {
            size: 8,
            align: 8,
            field_offsets: Vec::new(),
            ptr_bitmap: 1,
        },
        // First-class function / closure fat pointer: (fn_ptr: *const () @ 0, env_ptr: *mut u8 @ 8).
        TyKind::Func { .. } => TypeLayout {
            size: 16,
            align: 8,
            field_offsets: vec![0, 8],
            ptr_bitmap: 0b10,
        },
        // Immutable string fat value: (ptr: *u8 @ 0, len: int @ 8).
        TyKind::String => TypeLayout {
            size: 16,
            align: 8,
            field_offsets: vec![0, 8],
            ptr_bitmap: 1,
        },
        // Dynamic slice header: (ptr: *T @ 0, len: int @ 8, cap: int @ 16).
        TyKind::Slice(_) => TypeLayout {
            size: 24,
            align: 8,
            field_offsets: vec![0, 8, 16],
            ptr_bitmap: 1,
        },
        // Fat pointer: (data_ptr: *u8 @ 0, vtable_ptr: *Vtable @ 8). Word 0 is a GC pointer.
        TyKind::Interface(_) => TypeLayout {
            size: 16,
            align: 8,
            field_offsets: vec![0, 8],
            ptr_bitmap: 1,
        },
        TyKind::Struct(_, _) => {
            let fields = types.struct_field_types(ty, structs).unwrap_or_default();
            layout_aggregate(&fields, types, structs, enums)
        }
        TyKind::Tuple(elems) => layout_aggregate(&elems, types, structs, enums),
        TyKind::Enum(_, _) | TyKind::Option(_) | TyKind::Result(_, _) => {
            let el = enum_layout_of(ty, types, structs, enums);
            TypeLayout {
                size: el.size,
                align: el.align,
                field_offsets: Vec::new(),
                ptr_bitmap: el.ptr_bitmap,
            }
        }
    }
}

/// Computes the tagged-union [`EnumLayout`] for `Enum`, `Option[T]`, or `Result[T, E]`.
pub fn enum_layout_of(
    ty: TyId,
    types: &mut TypeArena,
    structs: &[StructDef],
    enums: &[EnumDef],
) -> EnumLayout {
    let variants = types.variant_payloads(ty, enums).unwrap_or_default();
    let variant_layouts: Vec<TypeLayout> = variants
        .iter()
        .map(|fields| layout_aggregate(fields, types, structs, enums))
        .collect();

    let max_payload_align = variant_layouts.iter().map(|l| l.align).max().unwrap_or(1);
    let max_payload_size = variant_layouts.iter().map(|l| l.size).max().unwrap_or(0);

    let total_align = max_payload_align.max(4);
    let payload_offset = if max_payload_size == 0 {
        4
    } else {
        align_up(4, max_payload_align)
    };
    let size = if max_payload_size == 0 {
        4
    } else {
        align_up(payload_offset + max_payload_size, total_align)
    };

    let mut variant_field_offsets = Vec::with_capacity(variant_layouts.len());
    let mut ptr_bitmap = 0u64;
    for vl in &variant_layouts {
        let abs_offsets: Vec<u32> = vl
            .field_offsets
            .iter()
            .map(|&off| payload_offset + off)
            .collect();
        variant_field_offsets.push(abs_offsets);
        if vl.ptr_bitmap != 0 {
            let word_shift = payload_offset / 8;
            if word_shift < 64 {
                ptr_bitmap |= vl.ptr_bitmap.wrapping_shl(word_shift);
            }
        }
    }

    EnumLayout {
        size,
        align: total_align,
        payload_offset,
        variant_field_offsets,
        ptr_bitmap,
    }
}

fn layout_aggregate(
    fields: &[TyId],
    types: &mut TypeArena,
    structs: &[StructDef],
    enums: &[EnumDef],
) -> TypeLayout {
    let mut offset = 0u32;
    let mut max_align = 1u32;
    let mut field_offsets = Vec::with_capacity(fields.len());
    let mut ptr_bitmap = 0u64;

    for &fty in fields {
        let fl = layout_of(fty, types, structs, enums);
        offset = align_up(offset, fl.align);
        field_offsets.push(offset);
        if fl.ptr_bitmap != 0 {
            let word_shift = offset / 8;
            if word_shift < 64 {
                ptr_bitmap |= fl.ptr_bitmap.wrapping_shl(word_shift);
            }
        }
        offset += fl.size;
        max_align = max_align.max(fl.align);
    }

    let size = align_up(offset, max_align);
    TypeLayout {
        size,
        align: max_align,
        field_offsets,
        ptr_bitmap,
    }
}
