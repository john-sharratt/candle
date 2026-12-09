//! The knowledge base's token ids, kept between selections
//! (`docs/provenance_selection_v2.md` §5.8): what phase 1's exact matches
//! read (`super::exact`).
//!
//! A section's tokens sit in its signature window's records, and reading them
//! means reading the window — off the log, for a stored one. The cache keeps
//! each section's tokens by its stream and window fingerprint, so a re-sealed
//! section is read again and an unchanged one never, and keeps the pool's
//! token counts with them: an unchanged pool costs a lookup, a changed one
//! the sections that changed and one count over the rest.

use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeSet, HashMap};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;

use crate::persistence::streams::StreamId;
use crate::provenance::gallery_arena::HeldLockTurn;

/// A pool's token ids: each section's, in pool order, and how many sections
/// hold each token.
#[derive(Debug, Default, PartialEq)]
pub struct PoolTokens {
    pub tokens: Vec<Arc<Vec<u32>>>,
    pub df: HashMap<u32, u32>,
}

impl PoolTokens {
    /// The pool of `tokens`, each token counted once a section.
    pub fn of(tokens: Vec<Arc<Vec<u32>>>) -> Self {
        let df = tokens
            .par_iter()
            .map(|t| t.iter().copied().collect::<BTreeSet<u32>>())
            .fold(HashMap::new, |mut m: HashMap<u32, u32>, set| {
                for t in set {
                    *m.entry(t).or_default() += 1;
                }
                m
            })
            .reduce(HashMap::new, |mut a, b| {
                for (t, n) in b {
                    *a.entry(t).or_default() += n;
                }
                a
            });
        PoolTokens { tokens, df }
    }

    /// The sections holding `token`.
    pub fn df(&self, token: u32) -> u32 {
        self.df.get(&token).copied().unwrap_or(0)
    }
}

/// A section's identity in the cache: its stream and window fingerprint.
pub type SectionKey = (StreamId, u64);

#[derive(Default)]
struct Held {
    digest: u64,
    pool: Arc<PoolTokens>,
    by_key: HashMap<SectionKey, Arc<Vec<u32>>>,
}

/// The last pool's tokens, and each of its sections' by key.
#[derive(Default)]
pub struct TokenCache {
    held: Mutex<Held>,
}

fn digest(keys: &[SectionKey]) -> u64 {
    let mut h = DefaultHasher::new();
    keys.hash(&mut h);
    h.finish()
}

impl TokenCache {
    /// The tokens of the pool whose sections are `keys`, `read(i)` reading
    /// section `i`'s when the cache does not hold them. The same pool again
    /// is answered as it was; another reads only the sections it has not
    /// seen, and the cache then holds that pool alone.
    pub fn pool(
        &self,
        keys: &[SectionKey],
        read: impl Fn(usize) -> Vec<u32> + Sync,
    ) -> Arc<PoolTokens> {
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        let d = digest(keys);
        if d == held.digest && held.pool.tokens.len() == keys.len() {
            return held.pool.clone();
        }
        let seen = &held.by_key;
        let tokens: Vec<Arc<Vec<u32>>> = keys
            .par_iter()
            .enumerate()
            .map(|(i, k)| seen.get(k).cloned().unwrap_or_else(|| Arc::new(read(i))))
            .collect();
        let by_key = keys.iter().copied().zip(tokens.iter().cloned()).collect();
        let pool = Arc::new(PoolTokens::of(tokens));
        *held = Held {
            digest: d,
            pool: pool.clone(),
            by_key,
        };
        pool
    }
}

/// `pool`'s tokens through the process's cache.
pub fn pool_tokens(pool: &[HeldLockTurn]) -> Arc<PoolTokens> {
    static CACHE: OnceLock<TokenCache> = OnceLock::new();
    let keys: Vec<SectionKey> = pool
        .iter()
        .map(|t| (t.sid, t.window.fingerprint()))
        .collect();
    CACHE
        .get_or_init(TokenCache::default)
        .pool(&keys, |i| pool[i].window.tokens())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    /// **A token is counted once a section**: sections 1 1 2 and 2 3 count
    /// 1 once, 2 twice, 3 once.
    #[test]
    fn a_token_is_counted_once_a_section() {
        let p = PoolTokens::of(vec![Arc::new(vec![1, 1, 2]), Arc::new(vec![2, 3])]);
        assert_eq!((p.df(1), p.df(2), p.df(3), p.df(9)), (1, 2, 1, 0));
    }

    /// **Only sections the cache has not seen are read**: the first pool reads
    /// both; the same again reads none; a pool with one section re-sealed (a
    /// new fingerprint) and one new reads those two alone, and answers each
    /// section's tokens in pool order.
    #[test]
    fn only_unseen_sections_are_read() {
        let cache = TokenCache::default();
        let reads = AtomicUsize::new(0);
        let read = |keys: &[SectionKey]| {
            let keys = keys.to_vec();
            let reads = &reads;
            move |i: usize| {
                reads.fetch_add(1, Ordering::Relaxed);
                vec![keys[i].0 .0 as u32 * 10 + keys[i].1 as u32]
            }
        };
        let first = [(StreamId(1), 1), (StreamId(2), 1)];
        cache.pool(&first, read(&first));
        assert_eq!(reads.load(Ordering::Relaxed), 2);
        cache.pool(&first, read(&first));
        assert_eq!(reads.load(Ordering::Relaxed), 2);
        let next = [(StreamId(2), 1), (StreamId(1), 2), (StreamId(3), 1)];
        let p = cache.pool(&next, read(&next));
        assert_eq!(reads.load(Ordering::Relaxed), 4);
        let got: Vec<Vec<u32>> = p.tokens.iter().map(|t| t.to_vec()).collect();
        assert_eq!(got, vec![vec![21], vec![12], vec![31]]);
    }
}
