//! A carved item's scope as a header's `Defines:` line names it
//! (`docs/section_scaffold.md` §3.1): a method by its type's name, an `impl` by
//! the type it is of, any other item without its keyword.

/// `scope`, a fence's (`impl Map<K, V> > fn get`), as its bare name
/// (`Map::get`).
pub fn bare(scope: &str) -> String {
    let parts: Vec<&str> = scope.split(" > ").collect();
    let last = parts.last().copied().unwrap_or(scope);
    let owner = parts.iter().rev().nth(1).and_then(|part| implementor(part));
    match (owner, last.strip_prefix("fn "), implementor(last)) {
        (Some(owner), Some(method), _) => format!("{}::{method}", type_name(owner)),
        (_, _, Some(of)) => type_name(of).to_string(),
        _ => last.rsplit(' ').next().unwrap_or(last).to_string(),
    }
}

/// The type the scope part `part` is an `impl` of, as the carver wrote it:
/// `Pair<A, B>` of `impl From<u8> for Pair<A, B>`. `None` for any other part.
fn implementor(part: &str) -> Option<&str> {
    part.strip_prefix("impl ")
        .map(|of| of.rsplit(" for ").next().unwrap_or(of))
}

/// The name of the type written `ty`: the last segment of its path, without
/// what it borrows through, its lifetime, `dyn` or its generic arguments —
/// `Arena` of `&'a kv::Arena<K, V>`. A type with no name of its own, a slice or
/// a tuple, is `ty` as written.
fn type_name(ty: &str) -> &str {
    let mut named = ty.trim();
    loop {
        let rest = named.trim_start_matches(['&', '*']).trim_start();
        let rest = ["dyn ", "mut ", "const "]
            .iter()
            .find_map(|word| rest.strip_prefix(word))
            .unwrap_or(rest);
        let rest = match rest.strip_prefix('\'') {
            Some(lifetime) => lifetime.split_once(' ').map_or(rest, |(_, of)| of),
            None => rest,
        };
        if rest.len() == named.len() {
            break;
        }
        named = rest.trim_start();
    }
    let path = named
        .find(|c: char| !(c.is_alphanumeric() || c == '_' || c == ':'))
        .map_or(named, |end| &named[..end]);
    match path.rsplit("::").next() {
        Some(name) if !name.is_empty() => name,
        _ => ty,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A method is named by its type's name**, whatever the type's generic
    /// arguments, lifetimes, borrows or path hold.
    #[test]
    fn a_method_is_named_by_its_types_name() {
        assert_eq!(bare("impl Map<K, V> > fn get"), "Map::get");
        assert_eq!(bare("impl Cache<'a, T> > fn len"), "Cache::len");
        assert_eq!(bare("impl Box<dyn Reader> > fn read"), "Box::read");
        assert_eq!(
            bare("impl fmt::Display for &'a kv::Arena<K, V> > fn fmt"),
            "Arena::fmt"
        );
        assert_eq!(bare("impl dyn Reader + Send > fn read"), "Reader::read");
        assert_eq!(bare("impl *const Node<T> > fn next"), "Node::next");
        assert_eq!(bare("mod a > impl Q > fn get"), "Q::get");
        assert_eq!(bare("impl usize > fn to_index"), "usize::to_index");
    }

    /// **An `impl` is named by the type it is of**, and a type with no name of
    /// its own as it is written.
    #[test]
    fn an_impl_is_named_by_its_type() {
        assert_eq!(bare("impl From<u8> for Pair<A, B>"), "Pair");
        assert_eq!(bare("impl Cache"), "Cache");
        assert_eq!(bare("impl [T; N] > fn len"), "[T; N]::len");
        assert_eq!(bare("impl (D1, D2) > fn dims"), "(D1, D2)::dims");
    }

    /// **Any other item is its name without its keyword**, and a function
    /// inside a function its own.
    #[test]
    fn any_other_item_is_named_without_its_keyword() {
        assert_eq!(bare("struct Shape"), "Shape");
        assert_eq!(bare("macro_rules! held"), "held");
        assert_eq!(bare("class Queue > def push"), "push");
        assert_eq!(bare("impl Q > fn get > fn inner"), "inner");
        assert_eq!(bare("const _"), "_");
    }
}
