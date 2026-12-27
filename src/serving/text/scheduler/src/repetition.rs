//! Repetition-loop detection and suppression on the generated tail.
//!
//! The ported fork logic: exact cycles stop a request, drift loops nudge once
//! by banning their continuation tokens and stop on the next formation, and a
//! repeated prompt block nudges the opening block tokens before decoding.

use crate::host::Failure;
use crate::request::Job;
use crate::worker::Core;
use std::collections::HashMap;

/// True when the generated tail ends in at least `max(4, ceil(96 / p))`
/// consecutive copies of a `p`-token block, for some `p` in `[1, 128]`.
pub(crate) fn repeated_generation_cycle(tokens: &[u32]) -> bool {
    const MIN_PERIOD: usize = 1;
    const MAX_PERIOD: usize = 128;
    const MIN_REPEATS: usize = 4;
    const MIN_TOTAL: usize = 96;
    let n = tokens.len();
    if n < MIN_TOTAL {
        return false;
    }
    let tail = &tokens[n.saturating_sub(1024)..];
    let m = tail.len();
    let last = tail[m - 1];
    let max_period = MAX_PERIOD.min(m / MIN_REPEATS);
    for period in MIN_PERIOD..=max_period {
        if tail[m - 1 - period] != last || tail[m - 1 - 2 * period] != last {
            continue;
        }
        let repeats = MIN_REPEATS.max((MIN_TOTAL + period - 1) / period);
        if m < period * repeats {
            continue;
        }
        let mut matched = true;
        for copy in 2..=repeats {
            if !matched {
                break;
            }
            for offset in 0..period {
                if tail[m - copy * period + offset] != tail[m - period + offset] {
                    matched = false;
                    break;
                }
            }
        }
        if matched {
            return true;
        }
    }
    false
}

struct Scale {
    test_tokens: usize,
    lag_tokens: usize,
    max_baseline: usize,
    min_segment: usize,
    min_repeat_fraction: f64,
}

const SCALES: [Scale; 3] = [
    // Tight loops: catch the first repeat of a short block early.
    Scale {
        test_tokens: 64,
        lag_tokens: 64,
        max_baseline: 2048,
        min_segment: 128,
        min_repeat_fraction: 0.80,
    },
    // Short-period loops: detectable just past one repeat period.
    Scale {
        test_tokens: 256,
        lag_tokens: 256,
        max_baseline: 4096,
        min_segment: 1024,
        min_repeat_fraction: 0.85,
    },
    // Long-period loops: the baseline reaches far back, the test window wide.
    Scale {
        test_tokens: 512,
        lag_tokens: 1024,
        max_baseline: 16384,
        min_segment: 2048,
        min_repeat_fraction: 0.85,
    },
];

/// Drift-loop detection on the generated segment. Returns `0` for no drift,
/// `1` for tight/short drift, `2` for strong long drift. On drift,
/// `loop_tokens` receives up to eight continuation tokens of the repeated
/// shingles.
pub(crate) fn repeated_generation_drift(
    tokens: &[u32],
    reasoning_close_tokens: &[u32],
    drift_segment_start: usize,
    reasoning_budget: Option<u64>,
    loop_tokens: &mut Vec<u32>,
) -> i32 {
    const SHINGLE: usize = 8;
    const CHECK_EVERY: usize = 64;
    let n = tokens.len();
    if n < SCALES[0].min_segment || n % CHECK_EVERY != 0 {
        return 0;
    }
    let mut origin = 0usize;
    let mut reasoning_protected = false;
    if !reasoning_close_tokens.is_empty() {
        let mut closed = false;
        let scan_from = n.saturating_sub(16384 + 1024 + 512);
        for i in (scan_from..n).rev() {
            if reasoning_close_tokens.contains(&tokens[i]) {
                origin = i + 1;
                closed = true;
                break;
            }
        }
        if !closed {
            if drift_segment_start == 0 {
                if let Some(budget) = reasoning_budget {
                    reasoning_protected = (n as u64) <= budget.saturating_add(2048);
                }
            } else {
                origin = drift_segment_start;
            }
        }
    }
    let test_floor = origin.max(drift_segment_start);
    if n - test_floor < SCALES[0].min_segment {
        return 0;
    }
    let shingle = |at: usize| -> u64 {
        let mut hash = 1469598103934665603u64;
        for i in 0..SHINGLE {
            hash ^= (tokens[at + i] as u64)
                .wrapping_add(0x9e3779b97f4a7c15)
                .wrapping_add(hash << 6)
                .wrapping_add(hash >> 2);
        }
        hash
    };
    for (si, scale) in SCALES.iter().enumerate() {
        if reasoning_protected && si != 0 {
            continue;
        }
        if n - test_floor < scale.min_segment
            || n - test_floor < scale.lag_tokens + scale.test_tokens
        {
            continue;
        }
        let test_begin = n - scale.test_tokens;
        let baseline_end = test_begin - (scale.lag_tokens - scale.test_tokens);
        let baseline_begin = origin.max(baseline_end.saturating_sub(scale.max_baseline));
        if baseline_end < baseline_begin + SHINGLE {
            continue;
        }
        let mut continuation: HashMap<u64, u32> = HashMap::new();
        continuation.reserve(baseline_end - baseline_begin);
        for at in baseline_begin..=baseline_end - SHINGLE {
            let hash = shingle(at);
            if at + SHINGLE < n {
                continuation.entry(hash).or_insert(tokens[at + SHINGLE]);
            }
        }
        let mut tested = 0usize;
        let mut repeated = 0usize;
        let mut repeated_next = Vec::new();
        for at in test_begin..=n - SHINGLE {
            tested += 1;
            if let Some(&next) = continuation.get(&shingle(at)) {
                repeated += 1;
                repeated_next.push(next);
            }
        }
        if tested == 0 || (repeated as f64) / (tested as f64) < scale.min_repeat_fraction {
            continue;
        }
        repeated_next.sort_unstable();
        repeated_next.dedup();
        repeated_next.truncate(8);
        *loop_tokens = repeated_next;
        return if si == 0 { 1 } else { 2 };
    }
    0
}

impl Core<'_> {
    /// Nudges a repeated prompt block once before the first decode, banning
    /// its opening tokens for the next sixteen draws.
    pub fn nudge_prompt_loop(&mut self, job: &mut Job) -> Result<(), Failure> {
        if std::mem::replace(&mut job.prompt_loop_checked, true) {
            return Ok(());
        }
        // Only the last two candidate blocks (at most 512 tokens) matter.
        let prompt = self.shared.common.host.prompt_tail(job.lane(), 512)?;
        let n = prompt.len();
        if n < 32 {
            return Ok(());
        }
        for len in 8..=256 {
            if len * 2 > n {
                break;
            }
            let mut matched = true;
            for i in 0..len {
                if prompt[n - 1 - i] != prompt[n - 1 - i - len] {
                    matched = false;
                    break;
                }
            }
            if !matched {
                continue;
            }
            let start = n - len;
            let count = 2.min(len);
            let ban = &prompt[start..start + count];
            self.shared.common.host.suppress_next_tokens(job.lane(), ban, 16)?;
            return Ok(());
        }
        Ok(())
    }

    /// Checks the generated tail every 32 tokens for exact cycles or drift.
    pub fn check_repetition(&mut self, job: &mut Job) -> Result<(), Failure> {
        if job.repetition_stopped || job.tokens.len() % 32 != 0 {
            return Ok(());
        }
        let cycle = repeated_generation_cycle(&job.tokens);
        let mut loop_tokens = Vec::new();
        let drift = if cycle {
            0
        } else {
            if job.tokens.len() >= 128 && job.reasoning_close_tokens.is_none() {
                job.reasoning_close_tokens =
                    Some(self.shared.common.host.reasoning_close_tokens(job.lane())?);
            }
            let reasoning_close_tokens = job.reasoning_close_tokens.as_deref().unwrap_or(&[]);
            let budget = self.shared.common.host.reasoning_budget(job.lane());
            repeated_generation_drift(
                &job.tokens,
                reasoning_close_tokens,
                job.drift_segment_start,
                budget,
                &mut loop_tokens,
            )
        };
        if cycle || drift > 0 {
            job.drift_fires += 1;
            job.drift_segment_start = job.tokens.len();
            if drift == 2 && job.drift_fires < 2 {
                if loop_tokens.is_empty() {
                    let from = job.tokens.len().saturating_sub(2);
                    loop_tokens.extend_from_slice(&job.tokens[from..]);
                }
                self.shared.common.host.suppress_next_tokens(job.lane(), &loop_tokens, 16)?;
            } else {
                job.repetition_stopped = true;
            }
        }
        Ok(())
    }
}
