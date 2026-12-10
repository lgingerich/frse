//! Shared SQL `LIKE` / `ILIKE` pattern parsing and matching helpers used by
//! [`PageFilter`](crate::PageFilter) and [`PagePruner`](crate::PagePruner).

#[path = "filter/like.rs"]
mod like;

pub(in crate::block) use like::{CompiledLikeMatcher, LikePattern, LikePreFilter};
