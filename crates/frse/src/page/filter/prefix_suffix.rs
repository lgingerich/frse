use super::super::{PageKind, sorted_partition_point_lt};
use super::delta16::delta16_supports_lcp_scan;
use super::fallback::LenRange;
use super::{FramedScan, PageScan, TokenProbe, bytes_eq};
use crate::codecs::symbol::{
    symbol_early_exit_ends_with, symbol_early_exit_eq, symbol_early_exit_starts_with,
};
use crate::errors::FrseError;
use crate::page::layout::ResidualLayout;
use crate::util::bytes::next_prefix_upper_bound;

// ================================================================================================
// Prefix / Suffix (`starts_with`, `ends_with`)
// ================================================================================================

impl PageScan<'_> {
    pub(super) fn starts_with(self, prefix: &[u8], out: &mut Vec<u64>) -> Result<(), FrseError> {
        if !self.prepare_output(out) {
            return Ok(());
        }
        if prefix.is_empty() {
            return self.all_active_valid(out);
        }
        if self.page.is_ascii() && !prefix.is_ascii() {
            return Ok(());
        }
        match self.page.kind() {
            PageKind::WholeDict(wd) if !self.ignore_ascii_case => {
                let dict_page = wd.dict_page();
                let mut upper_buf = Vec::new();
                let start = sorted_partition_point_lt(dict_page, prefix)?;
                let end = match next_prefix_upper_bound(prefix, &mut upper_buf) {
                    Some(hi) => sorted_partition_point_lt(dict_page, hi)?,
                    None => wd.dict_count(),
                };
                if start >= end {
                    return Ok(());
                }
                self.project_whole_dict(wd, |ids, active| {
                    ids.filter_id_range(start..end, active, out);
                })
            }
            PageKind::WholeDict(wd) => self.filter_whole_dict_delegated(wd, out, |f, hits| {
                f.ignore_ascii_case().starts_with(prefix, hits)
            }),
            PageKind::Framed(fp) => {
                self.framed(fp)
                    .filter_starts_with(prefix, self.ignore_ascii_case, out)
            }
        }
    }

    pub(super) fn ends_with(self, suffix: &[u8], out: &mut Vec<u64>) -> Result<(), FrseError> {
        if !self.prepare_output(out) {
            return Ok(());
        }
        if suffix.is_empty() {
            return self.all_active_valid(out);
        }
        if self.page.is_ascii() && !suffix.is_ascii() {
            return Ok(());
        }
        match self.page.kind() {
            PageKind::WholeDict(wd) => self.filter_whole_dict_delegated(wd, out, |f, hits| {
                f.with_ignore_ascii_case(self.ignore_ascii_case)
                    .ends_with(suffix, hits)
            }),
            PageKind::Framed(fp) => {
                self.framed(fp)
                    .filter_ends_with(suffix, self.ignore_ascii_case, out)
            }
        }
    }
}

impl FramedScan<'_> {
    fn filter_starts_with_direct_symbol(
        self,
        body_prefix: &[u8],
        min_len: u32,
        ignore_ascii_case: bool,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        self.scan_direct_symbol_verdicts(
            out,
            (
                TokenProbe::First,
                true,
                LenRange {
                    min: min_len,
                    max_incl: u32::MAX,
                },
            ),
            |t, v| {
                let _ = if ignore_ascii_case {
                    t.build_prefix_ignore_ascii_case_verdicts(body_prefix, v)
                } else {
                    t.build_prefix_verdicts(body_prefix, v)
                };
            },
            |_, _, _, _| None,
            |t, s, _, toks| {
                if ignore_ascii_case {
                    symbol_early_exit_starts_with::<true>(t, s, toks, body_prefix)
                } else {
                    symbol_early_exit_starts_with::<false>(t, s, toks, body_prefix)
                }
            },
        )
    }

    fn filter_starts_with_direct_residual(
        self,
        min_len: u32,
        body_prefix: &[u8],
        ignore_ascii_case: bool,
        out: &mut [u64],
    ) -> Result<bool, FrseError> {
        match self.fp.layout.residuals {
            ResidualLayout::Symbol { .. } => {
                self.filter_starts_with_direct_symbol(
                    body_prefix,
                    min_len,
                    ignore_ascii_case,
                    out,
                )?;
            }
            ResidualLayout::Radix { .. } if ignore_ascii_case => {
                self.filter_starts_with_direct_radix::<true>(body_prefix, min_len, out)?;
            }
            ResidualLayout::Radix { .. } => {
                self.filter_starts_with_direct_radix::<false>(body_prefix, min_len, out)?;
            }
            ResidualLayout::RowLz { payload } => {
                self.filter_starts_with_direct_row_lz(
                    payload,
                    min_len,
                    body_prefix,
                    ignore_ascii_case,
                    out,
                )?;
            }
            ResidualLayout::Empty | ResidualLayout::Raw { .. } => return Ok(false),
        }
        Ok(true)
    }

    fn filter_starts_with(
        self,
        prefix: &[u8],
        ignore_ascii_case: bool,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let Some(len_range) = LenRange::at_least(prefix.len()) else {
            return Ok(());
        };
        if self
            .fp
            .row_lens()?
            .constant_value()
            .is_some_and(|c| c < len_range.min)
        {
            return Ok(());
        }
        let cp = self.fp.const_prefix();
        let body_prefix = if cp.is_empty() {
            prefix
        } else if prefix.len() <= cp.len() {
            if bytes_eq(&cp[..prefix.len()], prefix, ignore_ascii_case) {
                return self.filter_nonempty_active(out);
            }
            return Ok(());
        } else if bytes_eq(&prefix[..cp.len()], cp, ignore_ascii_case) {
            &prefix[cp.len()..]
        } else {
            return Ok(());
        };
        if self.fp.layout.radix_multi_prefix().is_some()
            && matches!(self.fp.layout.residuals, ResidualLayout::Radix { .. })
        {
            return self.filter_starts_with_radix_multi_prefix(prefix, ignore_ascii_case, out);
        }
        if let Some(plens) = self.fp.delta16_prefix_lens()? {
            if delta16_supports_lcp_scan(self.fp.layout.residuals) {
                return self.dispatch_prefix_delta16(
                    plens,
                    len_range,
                    body_prefix,
                    ignore_ascii_case,
                    out,
                );
            }
        } else if self.filter_starts_with_direct_residual(
            len_range.min,
            body_prefix,
            ignore_ascii_case,
            out,
        )? {
            return Ok(());
        }
        if ignore_ascii_case {
            self.filter_rows(out, len_range, |row| {
                row[..prefix.len()].eq_ignore_ascii_case(prefix)
            })
        } else if prefix.len() >= 8 {
            let head = u64::from_ne_bytes([
                prefix[0], prefix[1], prefix[2], prefix[3], prefix[4], prefix[5], prefix[6],
                prefix[7],
            ]);
            let plen = prefix.len();
            self.filter_rows(out, len_range, |row| {
                let rhead = u64::from_ne_bytes([
                    row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7],
                ]);
                rhead == head && row[8..plen] == prefix[8..]
            })
        } else {
            self.filter_rows(out, len_range, |row| &row[..prefix.len()] == prefix)
        }
    }

    fn filter_ends_with_direct_symbol(
        self,
        suffix: &[u8],
        ignore_ascii_case: bool,
        min_len: u32,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let cp = self.fp.const_prefix();
        let cp_plus_suf = cp.len().saturating_add(suffix.len());
        self.scan_direct_symbol_verdicts(
            out,
            (
                TokenProbe::Last,
                cp.is_empty(),
                LenRange {
                    min: min_len,
                    max_incl: u32::MAX,
                },
            ),
            |t, v| {
                if ignore_ascii_case {
                    let _ = t.build_suffix_ignore_ascii_case_verdicts(suffix, v);
                } else {
                    let _ = t.build_suffix_verdicts(suffix, v);
                }
            },
            |table, stream, rlen, toks| {
                if !cp.is_empty() && (rlen as usize) < cp_plus_suf {
                    let body_len = rlen as usize - cp.len();
                    let cp_need = suffix.len() - body_len;
                    let matched = bytes_eq(
                        &cp[cp.len() - cp_need..],
                        &suffix[..cp_need],
                        ignore_ascii_case,
                    ) && (body_len == 0
                        || if ignore_ascii_case {
                            symbol_early_exit_eq::<true>(table, stream, toks, &suffix[cp_need..])
                        } else {
                            symbol_early_exit_eq::<false>(table, stream, toks, &suffix[cp_need..])
                        });
                    return Some(matched);
                }
                None
            },
            |t, s, _, toks| {
                if ignore_ascii_case {
                    symbol_early_exit_ends_with::<true>(t, s, toks, suffix)
                } else {
                    symbol_early_exit_ends_with::<false>(t, s, toks, suffix)
                }
            },
        )
    }

    fn filter_ends_with(
        self,
        suffix: &[u8],
        ignore_ascii_case: bool,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let Some(len_range) = LenRange::at_least(suffix.len()) else {
            return Ok(());
        };
        if self
            .fp
            .row_lens()?
            .constant_value()
            .is_some_and(|c| c < len_range.min)
        {
            return Ok(());
        }
        if let Some(plens) = self.fp.delta16_prefix_lens()? {
            if let ResidualLayout::Symbol {
                symbol_table,
                payload,
            } = self.fp.layout.residuals
            {
                return if ignore_ascii_case {
                    self.filter_ends_with_delta16_symbol::<true>(
                        (symbol_table, payload),
                        plens,
                        suffix,
                        len_range.min,
                        out,
                    )
                } else {
                    self.filter_ends_with_delta16_symbol::<false>(
                        (symbol_table, payload),
                        plens,
                        suffix,
                        len_range.min,
                        out,
                    )
                };
            }
        } else {
            match self.fp.layout.residuals {
                ResidualLayout::Symbol { .. } => {
                    return self.filter_ends_with_direct_symbol(
                        suffix,
                        ignore_ascii_case,
                        len_range.min,
                        out,
                    );
                }
                ResidualLayout::Radix { .. } => {
                    return if ignore_ascii_case {
                        self.filter_ends_with_direct_radix::<true>(suffix, len_range.min, out)
                    } else {
                        self.filter_ends_with_direct_radix::<false>(suffix, len_range.min, out)
                    };
                }
                ResidualLayout::Empty
                | ResidualLayout::Raw { .. }
                | ResidualLayout::RowLz { .. } => {}
            }
        }
        self.filter_ends_with_rows(len_range, suffix, ignore_ascii_case, out)
    }

    fn filter_ends_with_rows(
        self,
        len_range: LenRange,
        suffix: &[u8],
        ignore_ascii_case: bool,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        if ignore_ascii_case {
            self.filter_rows(out, len_range, |row| {
                row[row.len() - suffix.len()..].eq_ignore_ascii_case(suffix)
            })
        } else if suffix.len() >= 8 {
            let slen = suffix.len();
            let t = &suffix[slen - 8..];
            let tail = u64::from_ne_bytes([t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]]);
            self.filter_rows(out, len_range, |row| {
                let start = row.len() - slen;
                let rt = &row[row.len() - 8..];
                let rtail =
                    u64::from_ne_bytes([rt[0], rt[1], rt[2], rt[3], rt[4], rt[5], rt[6], rt[7]]);
                rtail == tail && row[start..row.len() - 8] == suffix[..slen - 8]
            })
        } else {
            self.filter_rows(out, len_range, |row| {
                &row[row.len() - suffix.len()..] == suffix
            })
        }
    }
}
