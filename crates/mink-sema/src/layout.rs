use mink_diagnostics::{Diagnostic, DiagnosticBag};
use mink_span::Interner;

use crate::ty::{StructDef, StructId, TyId, TyKind, TypeArena};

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VisitState {
    Unvisited,
    Visiting,
    Done,
}

/// Verifies that no struct contains itself directly by value (infinite size).
pub fn check_struct_cycles(
    types: &TypeArena,
    structs: &[StructDef],
    interner: &Interner,
    diagnostics: &mut DiagnosticBag,
) {
    let mut state = vec![VisitState::Unvisited; structs.len()];
    for idx in 0..structs.len() {
        if state[idx] == VisitState::Unvisited {
            let mut stack = Vec::new();
            visit_struct(
                StructId(idx as u32),
                types,
                structs,
                interner,
                &mut state,
                &mut stack,
                diagnostics,
            );
        }
    }
}

fn visit_struct(
    sid: StructId,
    types: &TypeArena,
    structs: &[StructDef],
    interner: &Interner,
    state: &mut [VisitState],
    stack: &mut Vec<StructId>,
    diagnostics: &mut DiagnosticBag,
) {
    state[sid.index()] = VisitState::Visiting;
    stack.push(sid);

    let def = &structs[sid.index()];
    for field in &def.fields {
        visit_value_ty(
            field.ty,
            def,
            field.name_span,
            types,
            structs,
            interner,
            state,
            stack,
            diagnostics,
        );
    }

    stack.pop();
    state[sid.index()] = VisitState::Done;
}

#[allow(clippy::too_many_arguments)]
fn visit_value_ty(
    ty: TyId,
    owner: &StructDef,
    field_span: mink_span::Span,
    types: &TypeArena,
    structs: &[StructDef],
    interner: &Interner,
    state: &mut [VisitState],
    stack: &mut Vec<StructId>,
    diagnostics: &mut DiagnosticBag,
) {
    match types.kind(ty) {
        TyKind::Struct(target) => match state[target.index()] {
            VisitState::Visiting => {
                let name = interner.resolve(owner.name);
                diagnostics.push(
                    Diagnostic::error(format!("recursive struct `{name}` has infinite size"))
                        .with_code("E0220")
                        .with_label(field_span, "recursive field without indirection")
                        .with_help(format!(
                            "use a pointer `*{}` to break the cycle",
                            interner.resolve(structs[target.index()].name)
                        )),
                );
            }
            VisitState::Unvisited => {
                visit_struct(*target, types, structs, interner, state, stack, diagnostics);
            }
            VisitState::Done => {}
        },
        TyKind::Tuple(elems) => {
            for &elem in elems {
                visit_value_ty(
                    elem,
                    owner,
                    field_span,
                    types,
                    structs,
                    interner,
                    state,
                    stack,
                    diagnostics,
                );
            }
        }
        // Pointers break value cycles cleanly.
        _ => {}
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

/// Computes the deterministic C/Go-aligned [`TypeLayout`] for any resolved `ty`.
pub fn layout_of(ty: TyId, types: &TypeArena, structs: &[StructDef]) -> TypeLayout {
    match types.kind(ty) {
        TyKind::Unit | TyKind::Error => TypeLayout {
            size: 0,
            align: 1,
            field_offsets: Vec::new(),
            ptr_bitmap: 0,
        },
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
        TyKind::Int | TyKind::Uint | TyKind::I64 | TyKind::U64 | TyKind::F64 | TyKind::IntVar(_) => {
            TypeLayout {
                size: 8,
                align: 8,
                field_offsets: Vec::new(),
                ptr_bitmap: 0,
            }
        }
        TyKind::Ptr(_) => TypeLayout {
            size: 8,
            align: 8,
            field_offsets: Vec::new(),
            ptr_bitmap: 1,
        },
        TyKind::Struct(sid) => {
            let fields: Vec<TyId> = structs[sid.index()].fields.iter().map(|f| f.ty).collect();
            layout_aggregate(&fields, types, structs)
        }
        TyKind::Tuple(elems) => layout_aggregate(elems, types, structs),
    }
}

fn layout_aggregate(fields: &[TyId], types: &TypeArena, structs: &[StructDef]) -> TypeLayout {
    let mut offset = 0u32;
    let mut max_align = 1u32;
    let mut field_offsets = Vec::with_capacity(fields.len());
    let mut ptr_bitmap = 0u64;

    for &fty in fields {
        let fl = layout_of(fty, types, structs);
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
