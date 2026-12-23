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
pub struct EnumId(pub u32);

impl EnumId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OwnerType {
    Struct(StructId),
    Enum(EnumId),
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
    Enum(EnumId),
    Option(TyId),
    Result(TyId, TyId),
    Tuple(Vec<TyId>),
    /// Local inference variable for untyped integer literals inside a function body.
    IntVar(u32),
    /// General local inference variable (e.g. `None`, `Ok(v)`, `Err(e)`).
    TypeVar(u32),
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

#[derive(Debug, Clone)]
pub struct VariantDef {
    pub name: Symbol,
    pub name_span: Span,
    pub fields: Vec<TyId>,
}

#[derive(Debug, Clone)]
pub struct EnumDef {
    pub id: EnumId,
    pub decl: DeclId,
    pub name: Symbol,
    pub name_span: Span,
    pub variants: Vec<VariantDef>,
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

    pub fn enum_ty(&mut self, eid: EnumId) -> TyId {
        self.intern(TyKind::Enum(eid))
    }

    pub fn option_ty(&mut self, inner: TyId) -> TyId {
        self.intern(TyKind::Option(inner))
    }

    pub fn result_ty(&mut self, ok: TyId, err: TyId) -> TyId {
        self.intern(TyKind::Result(ok, err))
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

    pub fn type_var(&mut self, var: u32) -> TyId {
        self.intern(TyKind::TypeVar(var))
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
        matches!(
            self.kind(id),
            TyKind::Struct(_)
                | TyKind::Tuple(_)
                | TyKind::Enum(_)
                | TyKind::Option(_)
                | TyKind::Result(_, _)
        )
    }

    pub fn is_tagged_union(&self, id: TyId) -> bool {
        matches!(
            self.kind(id),
            TyKind::Enum(_) | TyKind::Option(_) | TyKind::Result(_, _)
        )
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

    /// Returns payload field types for every variant of a tagged union (`Enum`, `Option`, `Result`).
    pub fn variant_payloads(&self, id: TyId, enums: &[EnumDef]) -> Option<Vec<Vec<TyId>>> {
        match *self.kind(id) {
            TyKind::Enum(eid) => Some(
                enums[eid.index()]
                    .variants
                    .iter()
                    .map(|v| v.fields.clone())
                    .collect(),
            ),
            // Option[T]: tag 0 = None(), tag 1 = Some(T)
            TyKind::Option(inner) => Some(vec![vec![], vec![inner]]),
            // Result[T, E]: tag 0 = Ok(T), tag 1 = Err(E)
            TyKind::Result(ok, err) => Some(vec![vec![ok], vec![err]]),
            _ => None,
        }
    }

    pub fn display(
        &self,
        id: TyId,
        structs: &[StructDef],
        enums: &[EnumDef],
        interner: &Interner,
    ) -> String {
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
            TyKind::Ptr(inner) => format!("*{}", self.display(*inner, structs, enums, interner)),
            TyKind::Struct(sid) => interner.resolve(structs[sid.index()].name).to_owned(),
            TyKind::Enum(eid) => interner.resolve(enums[eid.index()].name).to_owned(),
            TyKind::Option(inner) => {
                format!("Option[{}]", self.display(*inner, structs, enums, interner))
            }
            TyKind::Result(ok, err) => format!(
                "Result[{}, {}]",
                self.display(*ok, structs, enums, interner),
                self.display(*err, structs, enums, interner)
            ),
            TyKind::Tuple(elems) => {
                let parts: Vec<String> = elems
                    .iter()
                    .map(|&e| self.display(e, structs, enums, interner))
                    .collect();
                format!("({})", parts.join(", "))
            }
            TyKind::IntVar(_) => "{integer}".to_owned(),
            TyKind::TypeVar(_) => "_".to_owned(),
            TyKind::Error => "<error>".to_owned(),
        }
    }
}
