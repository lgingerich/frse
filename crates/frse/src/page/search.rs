//! `O(log D)` sorted-unique binary search over embedded `Framed` `DICT_PAGE` pages.

use std::cmp::Ordering;
use std::ops::Range;

use super::layout::{ResidualLayout, SectionSpan};
use super::{
    DELTA16_GROUP_SIZE, FramedPage, FrsePage, GroupLens, PageKind, RadixGroupBuf, RadixGroupCtx,
    RawPayloadView, radix_row_cmp_lcp, slice_cmp_lcp,
};
use crate::codecs::row_lz::decode_row_lz;
use crate::codecs::symbol::{symbol_early_exit_compare, symbol_early_exit_compare_lcp};
use crate::errors::FrseError;
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::narrow;
use crate::util::wire::PACKED_GROUP_SIZE;

impl FrsePage<'_> {
    /// Binary search a `SORTED_UNIQUE` `Framed` dictionary page for `target`, returning `Ok(id)` on
    /// exact hit or `Err(insert_pos)` (the first index with `entry[id] > target`).
    pub(super) fn sorted_binary_search(self, target: &[u8]) -> Result<Result<u32, u32>, FrseError> {
        let PageKind::Framed(dict) = self.kind() else {
            unreachable!("dict_page is always a Framed layout");
        };
        let count = dict.num_rows();
        if count == 0 {
            return Ok(Err(0));
        }
        let lens = dict.row_lens()?;
        let cp = dict.const_prefix();
        let (start_id, search_target) = if !cp.is_empty() {
            let has_empty_0 = lens.value_at(0) == 0;
            let first_cp = u32::from(has_empty_0);
            if target.is_empty() {
                return Ok(if has_empty_0 { Ok(0) } else { Err(0) });
            }
            let check = target.len().min(cp.len());
            match target[..check].cmp(&cp[..check]) {
                Ordering::Less => return Ok(Err(first_cp)),
                Ordering::Greater => return Ok(Err(count)),
                Ordering::Equal if target.len() < cp.len() => return Ok(Err(first_cp)),
                Ordering::Equal => {}
            }
            (first_cp, &target[cp.len()..])
        } else {
            (0u32, target)
        };
        if start_id >= count {
            return Ok(Err(count));
        }
        if let Some(plens) = dict.delta16_prefix_lens()? {
            // For SORTED_UNIQUE with const_prefix (or plain empty entry at 0), handle `body == b""`
            // at `start_id` in O(1) so `first_body` is the exact group-0 Delta16 leader.
            let is_empty_body = lens.value_at(start_id as usize) == dict.cp_len();
            if search_target.is_empty() {
                return Ok(if is_empty_body {
                    Ok(start_id)
                } else {
                    Err(start_id)
                });
            }
            let first_body = start_id + u32::from(is_empty_body);
            if first_body >= count {
                return Ok(Err(count));
            }
            return dict.sorted_binary_search_delta16(lens, plens, first_body, search_target);
        }
        dict.sorted_binary_search_direct(lens, start_id, search_target)
    }

    /// First index `i` in `0..=dict_count` with `entry[i] >= target` (strictly sorted unique).
    #[inline]
    pub(super) fn sorted_partition_point_lt(self, target: &[u8]) -> Result<u32, FrseError> {
        Ok(match self.sorted_binary_search(target)? {
            Ok(i) | Err(i) => i,
        })
    }

    /// First index `i` in `0..=dict_count` with `entry[i] > target` (strictly sorted unique).
    #[inline]
    pub(super) fn sorted_partition_point_le(self, target: &[u8]) -> Result<u32, FrseError> {
        Ok(match self.sorted_binary_search(target)? {
            Ok(i) => i + 1,
            Err(i) => i,
        })
    }
}

impl FramedPage<'_> {
    fn sorted_binary_search_direct(
        self,
        lens: IndexedPackedU32<'_>,
        start_id: u32,
        target: &[u8],
    ) -> Result<Result<u32, u32>, FrseError> {
        let count = self.num_rows();
        match self.layout.residuals {
            ResidualLayout::Empty => Ok(if target.is_empty() { Ok(0) } else { Err(count) }),
            ResidualLayout::Raw { payload } if self.cp_len() == 0 => {
                let raw = self.slice(payload);
                Ok(bsearch_direct(0, count, |mid| {
                    let (off, len) = lens.offset_and_len_at(mid as usize);
                    raw[off as usize..(off + len) as usize].cmp(target)
                }))
            }
            ResidualLayout::Raw { payload } => {
                self.sorted_bsearch_direct_raw(lens, start_id, target, payload)
            }
            ResidualLayout::Symbol {
                symbol_table,
                payload,
            } => {
                let sym_view = self.symbol_view(payload)?;
                Ok(self.with_symbol_table(symbol_table, |table| {
                    bsearch_direct(start_id, count, |mid| {
                        let (tstart, tlen) = sym_view.tok_counts.offset_and_len_at(mid as usize);
                        symbol_early_exit_compare(
                            table,
                            sym_view.stream,
                            tstart as usize..(tstart + tlen) as usize,
                            target,
                        )
                    })
                }))
            }
            ResidualLayout::Radix { .. } => self.with_radix_ctx(|ctx| {
                let mut cached_g = usize::MAX;
                let mut rbuf = RadixGroupBuf::new();
                bsearch_direct(start_id, count, |mid| {
                    let row = mid as usize;
                    let g = row >> 6;
                    if g != cached_g {
                        let _ = rbuf.unpack(ctx, g, lens, None);
                        cached_g = g;
                    }
                    cmp_direct_radix_row(ctx, row, &rbuf, row & 63, target)
                })
            }),
            ResidualLayout::RowLz { payload } => {
                let lz_view = self.row_lz_view(payload)?;
                let cp_len = self.cp_len();
                let mut scratch = Vec::new();
                Ok(bsearch_direct(start_id, count, |mid| {
                    let row = mid as usize;
                    let rlen = lens.offset_and_len_at(row).1;
                    let res_len = RawPayloadView::row_res_len(rlen, cp_len, 0);
                    scratch.resize(res_len, 0);
                    decode_row_lz(lz_view.dict, lz_view.row_comp_slice(row), &mut scratch);
                    scratch.as_slice().cmp(target)
                }))
            }
        }
    }

    fn sorted_bsearch_direct_raw(
        self,
        lens: IndexedPackedU32<'_>,
        start_id: u32,
        target: &[u8],
        payload: SectionSpan,
    ) -> Result<Result<u32, u32>, FrseError> {
        let raw_view = self.raw_view(payload)?;
        let mut cached_g = usize::MAX;
        let mut gbuf = GroupLens::new();
        let mut raw_offs = [0usize; PACKED_GROUP_SIZE + 1];
        Ok(bsearch_direct(start_id, self.num_rows(), |mid| {
            let row = mid as usize;
            let g = row >> 6;
            if g != cached_g {
                let _ = raw_view.unpack_group_offsets(g, lens, None, &mut gbuf, &mut raw_offs);
                cached_g = g;
            }
            let lane = row & 63;
            raw_view.data[raw_offs[lane]..raw_offs[lane + 1]].cmp(target)
        }))
    }

    fn sorted_binary_search_delta16(
        self,
        lens: IndexedPackedU32<'_>,
        plens: IndexedPackedU32<'_>,
        first_body: u32,
        target: &[u8],
    ) -> Result<Result<u32, u32>, FrseError> {
        let count = self.num_rows();
        let bounds = first_body..count;
        match self.layout.residuals {
            ResidualLayout::Empty => Ok(Err(count)),
            ResidualLayout::Raw { payload } => {
                let raw_view = self.raw_view(payload)?;
                let mut cached_g = usize::MAX;
                let mut gbuf = GroupLens::new();
                let mut raw_offs = [0usize; PACKED_GROUP_SIZE + 1];
                Ok(bsearch_delta16(bounds, plens, target, |row, rhs| {
                    let g = row >> 6;
                    if g != cached_g {
                        let _ = raw_view.unpack_group_offsets(
                            g,
                            lens,
                            Some(plens),
                            &mut gbuf,
                            &mut raw_offs,
                        );
                        cached_g = g;
                    }
                    let lane = row & 63;
                    slice_cmp_lcp(&raw_view.data[raw_offs[lane]..raw_offs[lane + 1]], rhs)
                }))
            }
            ResidualLayout::Symbol {
                symbol_table,
                payload,
            } => self.sorted_bsearch_delta16_symbol(bounds, plens, target, (symbol_table, payload)),
            ResidualLayout::Radix { .. } => self.with_radix_ctx(|ctx| {
                let mut cached_g = usize::MAX;
                let mut rbuf = RadixGroupBuf::new();
                bsearch_delta16(bounds, plens, target, |row, rhs| {
                    let g = row >> 6;
                    if g != cached_g {
                        let _ = rbuf.unpack(ctx, g, lens, Some(plens));
                        cached_g = g;
                    }
                    let lane = row & 63;
                    radix_row_cmp_lcp(
                        ctx,
                        row,
                        rbuf.res_lens[lane] as usize,
                        rbuf.spans[lane],
                        rhs,
                    )
                })
            }),
            ResidualLayout::RowLz { payload } => {
                let lz_view = self.row_lz_view(payload)?;
                let cp_len = self.cp_len();
                let mut scratch = Vec::new();
                Ok(bsearch_delta16(bounds, plens, target, |row, rhs| {
                    let rlen = lens.offset_and_len_at(row).1;
                    let plen = plens.offset_and_len_at(row).1;
                    let res_len = RawPayloadView::row_res_len(rlen, cp_len, plen);
                    scratch.resize(res_len, 0);
                    decode_row_lz(lz_view.dict, lz_view.row_comp_slice(row), &mut scratch);
                    slice_cmp_lcp(&scratch, rhs)
                }))
            }
        }
    }

    fn sorted_bsearch_delta16_symbol(
        self,
        bounds: Range<u32>,
        plens: IndexedPackedU32<'_>,
        target: &[u8],
        (symbol_table, payload): (SectionSpan, SectionSpan),
    ) -> Result<Result<u32, u32>, FrseError> {
        let sym_view = self.symbol_view(payload)?;
        let mut cached_g = usize::MAX;
        let mut tok_offs = [0usize; PACKED_GROUP_SIZE + 1];
        Ok(self.with_symbol_table(symbol_table, |table| {
            bsearch_delta16(bounds, plens, target, |row, rhs| {
                let g = row >> 6;
                if g != cached_g {
                    let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offs);
                    cached_g = g;
                }
                let lane = row & 63;
                symbol_early_exit_compare_lcp(
                    table,
                    sym_view.stream,
                    tok_offs[lane]..tok_offs[lane + 1],
                    rhs,
                )
            })
        }))
    }
}

#[inline]
fn bsearch_direct(
    start_id: u32,
    count: u32,
    mut cmp_row: impl FnMut(u32) -> Ordering,
) -> Result<u32, u32> {
    let mut lo = start_id;
    let mut hi = count;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        match cmp_row(mid) {
            Ordering::Equal => return Ok(mid),
            Ordering::Less => lo = mid + 1,
            Ordering::Greater => hi = mid,
        }
    }
    Err(lo)
}

/// Binary-search a `SORTED_UNIQUE` `Delta16` page by first binary-searching the `ceil(count / 16)`
/// leaders (`bounds.start` for group 0, `g * 16` for `g >= 1`, each with `plen == 0`) and then
/// LCP-skipping through the winning 16-row group.
#[inline]
fn bsearch_delta16(
    bounds: Range<u32>,
    plens: IndexedPackedU32<'_>,
    target: &[u8],
    mut cmp_row_lcp: impl FnMut(usize, &[u8]) -> (Ordering, usize),
) -> Result<u32, u32> {
    let first_body = bounds.start;
    let count = bounds.end;
    let num_groups = (count as usize).div_ceil(DELTA16_GROUP_SIZE);
    let mut lo = 0usize;
    let mut hi = num_groups;
    let mut leader_matched = 0usize;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let leader = if mid == 0 {
            first_body as usize
        } else {
            mid * DELTA16_GROUP_SIZE
        };
        let (ord, lcp) = cmp_row_lcp(leader, target);
        match ord {
            Ordering::Equal => return Ok(narrow(leader)),
            Ordering::Less => {
                lo = mid + 1;
                leader_matched = lcp;
            }
            Ordering::Greater => hi = mid,
        }
    }
    if lo == 0 {
        return Err(first_body);
    }
    let cand_group = lo - 1;
    let base = if cand_group == 0 {
        first_body as usize
    } else {
        cand_group * DELTA16_GROUP_SIZE
    };
    let group_end = ((cand_group + 1) * DELTA16_GROUP_SIZE).min(count as usize);
    let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
    let _ = plens.unpack_group(base >> 6, &mut plen_buf);
    let lane0 = base & 63;
    let mut matched = leader_matched;
    for offset in 1..(group_end - base) {
        let plen = plen_buf[lane0 + offset] as usize;
        if plen > matched {
            continue;
        }
        let (ord, s_lcp) = cmp_row_lcp(base + offset, &target[plen..]);
        match ord {
            Ordering::Equal => return Ok(narrow(base + offset)),
            Ordering::Greater => return Err(narrow(base + offset)),
            Ordering::Less => matched = plen + s_lcp,
        }
    }
    Err(narrow(group_end))
}

#[inline]
fn cmp_direct_radix_row(
    ctx: RadixGroupCtx<'_>,
    row: usize,
    rbuf: &RadixGroupBuf,
    lane: usize,
    target: &[u8],
) -> Ordering {
    let res_len = rbuf.res_lens[lane] as usize;
    let span = rbuf.spans[lane];
    let Some(rmp_view) = ctx.rmp else {
        return radix_row_cmp_lcp(ctx, row, res_len, span, target).0;
    };
    let pref = rmp_view.prefix(rbuf.ids[lane] as usize);
    let check = pref.len().min(target.len());
    match pref[..check].cmp(&target[..check]) {
        Ordering::Equal if pref.len() > target.len() => Ordering::Greater,
        Ordering::Equal => radix_row_cmp_lcp(ctx, row, res_len, span, &target[pref.len()..]).0,
        other => other,
    }
}
