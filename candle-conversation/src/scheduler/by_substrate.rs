//! Questions run together, those of one substrate at a time: a substrate has a
//! knowledge base of its own, so only its own conversations' questions can
//! share a launch over it.

use crate::projection::Conversation;

/// `run` over `asked`, those of one substrate in one call, in their order; its
/// answers, one a question, in `asked`'s order. `of` is a question's
/// conversation.
pub(super) fn by_substrate<A, R>(
    asked: &[A],
    of: impl Fn(&A) -> &Conversation,
    mut run: impl FnMut(&Conversation, &[&A]) -> Vec<R>,
) -> Vec<R> {
    let mut out: Vec<Option<R>> = asked.iter().map(|_| None).collect();
    let mut left: Vec<usize> = (0..asked.len()).collect();
    while let Some(&first) = left.first() {
        let conversation = of(&asked[first]);
        let (own, others): (Vec<usize>, Vec<usize>) = left
            .into_iter()
            .partition(|&i| of(&asked[i]).same_substrate(conversation));
        left = others;
        let questions: Vec<&A> = own.iter().map(|&i| &asked[i]).collect();
        for (i, r) in own.into_iter().zip(run(conversation, &questions)) {
            out[i] = Some(r);
        }
    }
    out.into_iter()
        .map(|r| r.expect("every question is of one substrate, and answered"))
        .collect()
}
