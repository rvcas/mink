use std::collections::HashMap;

use mink_ast::DeclId;
use mink_span::{Interner, Span, Symbol};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FuncId(pub u32);

impl FuncId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StructId(pub u32);

impl StructId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LocalId(pub u32);

impl LocalId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Compact interned type handle into [`TypeArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TyId(pub u32);

impl TyId {
    pub const UNIT: Self = Self(0);
    pub const BOOL: Self = Self(1);
    pub const INT: Self = Self(2);
    pub const UINT: Self = Self(3);
    pub const I8: Self = Self(4);
    pub const I16: Self = Self(5);
    pub const I32: Self = Self(6);
    pub const I64: Self = Self(7);
    pub const U8: Self = Self(8);
    pub const U16: Self = Self(9);
    pub const U32: Self = Self(10);
    pub const U64: Self = Self(11);
    pub const F32: Self = Self(12);
    pub const F64: Self = Self(13);
    pub const ERROR: Self = Self(14);

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TyKind {
    Unit,
    Bool,
    Int,
    Uint,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
    Ptr(TyId),
    Struct(StructId),
    Tuple(Vec<TyId>),
    /// Local inference variable for untyped integer literals inside a function body.
    IntVar(u32),
    Error,
}

#[derive(Debug, Clone)]
pub struct FieldDef {
    pub name: Symbol,
    pub name_span: Span,
    pub ty: TyId,
}

#[derive(Debug, Clone)]
pub struct StructDef {
    pub id: StructId,
    pub decl: DeclId,
    pub name: Symbol,
    pub name_span: Span,
    pub fields: Vec<FieldDef>,
}

/// Interning arena for all semantic types in a compilation unit.
#[derive(Debug, Clone)]
pub struct TypeArena {
    kinds: Vec<TyKind>,
    intern: HashMap<TyKind, TyId>,
}

impl Default for TypeArena {
    fn default() -> Self {
        Self::new()
    }
}

impl TypeArena {
    pub fn new() -> Self {
        let mut arena = Self {
            kinds: Vec::new(),
            intern: HashMap::new(),
        };
        let builtins = [
            (TyId::UNIT, TyKind::Unit),
            (TyId::BOOL, TyKind::Bool),
            (TyId::INT, TyKind::Int),
            (TyId::UINT, TyKind::Uint),
            (TyId::I8, TyKind::I8),
            (TyId::I16, TyKind::I16),
            (TyId::I32, TyKind::I32),
            (TyId::I64, TyKind::I64),
            (TyId::U8, TyKind::U8),
            (TyId::U16, TyKind::U16),
            (TyId::U32, TyKind::U32),
            (TyId::U64, TyKind::U64),
            (TyId::F32, TyKind::F32),
            (TyId::F64, TyKind::F64),
            (TyId::ERROR, TyKind::Error),
        ];
        for (expected_id, kind) in builtins {
            let id = arena.intern(kind);
            debug_assert_eq!(id, expected_id);
        }
        arena
    }

    pub fn intern(&mut self, kind: TyKind) -> TyId {
        if let Some(&id) = self.intern.get(&kind) {
            return id;
        }
        let id = TyId(self.kinds.len() as u32);
        self.kinds.push(kind.clone());
        self.intern.insert(kind, id);
        id
    }

    #[inline]
    pub fn kind(&self, id: TyId) -> &TyKind {
        &self.kinds[id.index()]
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.kinds.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.kinds.is_empty()
    }

    pub fn ptr(&mut self, inner: TyId) -> TyId {
        self.intern(TyKind::Ptr(inner))
    }

    pub fn struct_ty(&mut self, sid: StructId) -> TyId {
        self.intern(TyKind::Struct(sid))
    }

    pub fn tuple(&mut self, elems: Vec<TyId>) -> TyId {
        if elems.is_empty() {
            return TyId::UNIT;
        }
        self.intern(TyKind::Tuple(elems))
    }

    pub fn int_var(&mut self, var: u32) -> TyId {
        self.intern(TyKind::IntVar(var))
    }

    pub fn is_integer(&self, id: TyId) -> bool {
        matches!(
            self.kind(id),
            TyKind::Int
                | TyKind::Uint
                | TyKind::I8
                | TyKind::I16
                | TyKind::I32
                | TyKind::I64
                | TyKind::U8
                | TyKind::U16
                | TyKind::U32
                | TyKind::U64
                | TyKind::IntVar(_)
        )
    }

    pub fn is_signed_int(&self, id: TyId) -> bool {
        matches!(
            self.kind(id),
            TyKind::Int
                | TyKind::I8
                | TyKind::I16
                | TyKind::I32
                | TyKind::I64
                | TyKind::IntVar(_)
        )
    }

    pub fn is_unsigned_int(&self, id: TyId) -> bool {
        matches!(
            self.kind(id),
            TyKind::Uint | TyKind::U8 | TyKind::U16 | TyKind::U32 | TyKind::U64
        )
    }

    pub fn is_aggregate(&self, id: TyId) -> bool {
        matches!(self.kind(id), TyKind::Struct(_) | TyKind::Tuple(_))
    }

    pub fn is_ptr(&self, id: TyId) -> bool {
        matches!(self.kind(id), TyKind::Ptr(_))
    }

    pub fn pointee(&self, id: TyId) -> Option<TyId> {
        match *self.kind(id) {
            TyKind::Ptr(inner) => Some(inner),
            _ => None,
        }
    }

    pub fn display(&self, id: TyId, structs: &[StructDef], interner: &Interner) -> String {
        match self.kind(id) {
            TyKind::Unit => "()".to_owned(),
            TyKind::Bool => "bool".to_owned(),
            TyKind::Int => "int".to_owned(),
            TyKind::Uint => "uint".to_owned(),
            TyKind::I8 => "i8".to_owned(),
            TyKind::I16 => "i16".to_owned(),
            TyKind::I32 => "i32".to_owned(),
            TyKind::I64 => "i64".to_owned(),
            TyKind::U8 => "u8".to_owned(),
            TyKind::U16 => "u16".to_owned(),
            TyKind::U32 => "u32".to_owned(),
            TyKind::U64 => "u64".to_owned(),
            TyKind::F32 => "f32".to_owned(),
            TyKind::F64 => "f64".to_owned(),
            TyKind::Ptr(inner) => format!("*{}", self.display(*inner, structs, interner)),
            TyKind::Struct(sid) => interner.resolve(structs[sid.index()].name).to_owned(),
            TyKind::Tuple(elems) => {
                let parts: Vec<String> = elems
                    .iter()
                    .map(|&e| self.display(e, structs, interner))
                    .collect();
                format!("({})", parts.join(", "))
            }
            TyKind::IntVar(_) => "{integer}".to_owned(),
            TyKind::Error => "<error>".to_owned(),
        }
    }
}
