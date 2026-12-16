use super::*;

// ================================================================================================
// Prefix / Suffix (`starts_with`, `ends_with`)
// ================================================================================================

pub(super) fn filter_starts_with(
    page: FrsePage<'_>,
    prefix: &[u8],
    ignore_ascii_case: bool,
    scope: FilterScope<'_>,
    out: &mut Vec<u64>,
) -> Result<(), FrseError> {
    if !prepare_output(page, scope, out) {
        return Ok(());
    }
    if prefix.is_empty() {
        return filter_all_active_valid(page, scope, out);
    }
    if page.is_ascii() && !prefix.is_ascii() {
        return Ok(());
    }
    match page.kind() {
        PageKind::WholeDict(wd) if !ignore_ascii_case => {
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
            project_whole_dict(wd, scope, |ids, active| {
                ids.filter_id_range(start..end, active, out);
            })
        }
        PageKind::WholeDict(wd) => filter_whole_dict_delegated(wd, scope, out, |f, hits| {
            f.ignore_ascii_case().starts_with(prefix, hits)
        }),
        PageKind::Framed(fp) => {
            filter_starts_with_framed(FramedScan::new(fp, scope), prefix, ignore_ascii_case, out)
        }
    }
}

pub(super) fn filter_starts_with_direct_symbol(
    scan: FramedScan<'_>,
    body_prefix: &[u8],
    min_len: u32,
    ignore_ascii_case: bool,
    out: &mut [u64],
) -> Result<(), FrseError> {
    scan_direct_symbol_verdicts(
        scan,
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
                symbol_early_exit_starts_with_ignore_ascii_case(t, s, toks, body_prefix)
            } else {
                symbol_early_exit_starts_with(t, s, toks, body_prefix)
            }
        },
    )
}

pub(super) fn filter_starts_with_direct_residual(
    scan: FramedScan<'_>,
    min_len: u32,
    body_prefix: &[u8],
    ignore_ascii_case: bool,
    out: &mut [u64],
) -> Result<bool, FrseError> {
    match scan.fp.layout.residuals {
        ResidualLayout::Symbol { .. } => {
            filter_starts_with_direct_symbol(scan, body_prefix, min_len, ignore_ascii_case, out)?;
        }
        ResidualLayout::Radix { .. } if ignore_ascii_case => {
            filter_starts_with_direct_radix::<true>(scan, body_prefix, min_len, out)?;
        }
        ResidualLayout::Radix { .. } => {
            filter_starts_with_direct_radix::<false>(scan, body_prefix, min_len, out)?;
        }
        ResidualLayout::RowLz { payload } => {
            filter_starts_with_direct_row_lz(
                scan,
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

pub(super) fn filter_starts_with_framed(
    scan: FramedScan<'_>,
    prefix: &[u8],
    ignore_ascii_case: bool,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let Some(len_range) = LenRange::at_least(prefix.len()) else {
        return Ok(());
    };
    if scan
        .fp
        .row_lens()?
        .constant_value()
        .is_some_and(|c| c < len_range.min)
    {
        return Ok(());
    }
    let cp = scan.fp.const_prefix();
    let body_prefix = if cp.is_empty() {
        prefix
    } else if prefix.len() <= cp.len() {
        if bytes_eq(&cp[..prefix.len()], prefix, ignore_ascii_case) {
            return filter_framed_nonempty_active(scan, out);
        }
        return Ok(());
    } else if bytes_eq(&prefix[..cp.len()], cp, ignore_ascii_case) {
        &prefix[cp.len()..]
    } else {
        return Ok(());
    };
    if scan.fp.layout.radix_multi_prefix().is_some()
        && matches!(scan.fp.layout.residuals, ResidualLayout::Radix { .. })
    {
        return filter_starts_with_radix_multi_prefix(scan, prefix, ignore_ascii_case, out);
    }
    if let Some(plens) = scan.fp.delta16_prefix_lens()? {
        if delta16_supports_lcp_scan(scan.fp.layout.residuals) {
            return dispatch_prefix_delta16(
                scan,
                plens,
                len_range,
                body_prefix,
                ignore_ascii_case,
                out,
            );
        }
    } else if filter_starts_with_direct_residual(
        scan,
        len_range.min,
        body_prefix,
        ignore_ascii_case,
        out,
    )? {
        return Ok(());
    }
    if ignore_ascii_case {
        filter_framed_rows(scan, out, len_range, |row| {
            row[..prefix.len()].eq_ignore_ascii_case(prefix)
        })
    } else if prefix.len() >= 8 {
        let head = u64::from_ne_bytes([
            prefix[0], prefix[1], prefix[2], prefix[3], prefix[4], prefix[5], prefix[6], prefix[7],
        ]);
        let plen = prefix.len();
        filter_framed_rows(scan, out, len_range, |row| {
            let rhead = u64::from_ne_bytes([
                row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7],
            ]);
            rhead == head && row[8..plen] == prefix[8..]
        })
    } else {
        filter_framed_rows(scan, out, len_range, |row| &row[..prefix.len()] == prefix)
    }
}

pub(super) fn filter_ends_with_direct_symbol(
    scan: FramedScan<'_>,
    suffix: &[u8],
    ignore_ascii_case: bool,
    min_len: u32,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let cp = scan.fp.const_prefix();
    let cp_plus_suf = cp.len().saturating_add(suffix.len());
    scan_direct_symbol_verdicts(
        scan,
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
                        symbol_early_exit_eq_ignore_ascii_case(
                            table,
                            stream,
                            toks,
                            &suffix[cp_need..],
                        )
                    } else {
                        symbol_early_exit_eq(table, stream, toks, &suffix[cp_need..])
                    });
                return Some(matched);
            }
            None
        },
        |t, s, _, toks| {
            if ignore_ascii_case {
                symbol_early_exit_ends_with_ignore_ascii_case(t, s, toks, suffix)
            } else {
                symbol_early_exit_ends_with(t, s, toks, suffix)
            }
        },
    )
}

pub(super) fn filter_ends_with_framed(
    scan: FramedScan<'_>,
    suffix: &[u8],
    ignore_ascii_case: bool,
    out: &mut [u64],
) -> Result<(), FrseError> {
    let Some(len_range) = LenRange::at_least(suffix.len()) else {
        return Ok(());
    };
    if scan
        .fp
        .row_lens()?
        .constant_value()
        .is_some_and(|c| c < len_range.min)
    {
        return Ok(());
    }
    if let Some(plens) = scan.fp.delta16_prefix_lens()? {
        if let ResidualLayout::Symbol {
            symbol_table,
            payload,
        } = scan.fp.layout.residuals
        {
            return if ignore_ascii_case {
                filter_ends_with_delta16_symbol::<true>(
                    scan,
                    (symbol_table, payload),
                    plens,
                    suffix,
                    len_range.min,
                    out,
                )
            } else {
                filter_ends_with_delta16_symbol::<false>(
                    scan,
                    (symbol_table, payload),
                    plens,
                    suffix,
                    len_range.min,
                    out,
                )
            };
        }
    } else {
        match scan.fp.layout.residuals {
            ResidualLayout::Symbol { .. } => {
                return filter_ends_with_direct_symbol(
                    scan,
                    suffix,
                    ignore_ascii_case,
                    len_range.min,
                    out,
                );
            }
            ResidualLayout::Radix { .. } => {
                return if ignore_ascii_case {
                    filter_ends_with_direct_radix::<true>(scan, suffix, len_range.min, out)
                } else {
                    filter_ends_with_direct_radix::<false>(scan, suffix, len_range.min, out)
                };
            }
            ResidualLayout::Empty | ResidualLayout::Raw { .. } | ResidualLayout::RowLz { .. } => {}
        }
    }
    filter_ends_with_rows(scan, len_range, suffix, ignore_ascii_case, out)
}

pub(super) fn filter_ends_with_rows(
    scan: FramedScan<'_>,
    len_range: LenRange,
    suffix: &[u8],
    ignore_ascii_case: bool,
    out: &mut [u64],
) -> Result<(), FrseError> {
    if ignore_ascii_case {
        filter_framed_rows(scan, out, len_range, |row| {
            row[row.len() - suffix.len()..].eq_ignore_ascii_case(suffix)
        })
    } else if suffix.len() >= 8 {
        let slen = suffix.len();
        let t = &suffix[slen - 8..];
        let tail = u64::from_ne_bytes([t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]]);
        filter_framed_rows(scan, out, len_range, |row| {
            let start = row.len() - slen;
            let rt = &row[row.len() - 8..];
            let rtail =
                u64::from_ne_bytes([rt[0], rt[1], rt[2], rt[3], rt[4], rt[5], rt[6], rt[7]]);
            rtail == tail && row[start..row.len() - 8] == suffix[..slen - 8]
        })
    } else {
        filter_framed_rows(scan, out, len_range, |row| {
            &row[row.len() - suffix.len()..] == suffix
        })
    }
}

pub(super) fn filter_ends_with(
    page: FrsePage<'_>,
    suffix: &[u8],
    ignore_ascii_case: bool,
    scope: FilterScope<'_>,
    out: &mut Vec<u64>,
) -> Result<(), FrseError> {
    if !prepare_output(page, scope, out) {
        return Ok(());
    }
    if suffix.is_empty() {
        return filter_all_active_valid(page, scope, out);
    }
    if page.is_ascii() && !suffix.is_ascii() {
        return Ok(());
    }
    match page.kind() {
        PageKind::WholeDict(wd) => filter_whole_dict_delegated(wd, scope, out, |f, hits| {
            f.with_ignore_ascii_case(ignore_ascii_case)
                .ends_with(suffix, hits)
        }),
        PageKind::Framed(fp) => {
            filter_ends_with_framed(FramedScan::new(fp, scope), suffix, ignore_ascii_case, out)
        }
    }
}
