//! Plan and rate limits, as providers report them: in the headers of every response, or from a
//! usage endpoint the harness asks.
//!
//! A [`Quota`] is one provider's picture at one moment: a few [`Window`]s, each a share of some
//! allowance used so far and when it resets. Subscriptions report long windows (five hours, a
//! week, a month); API keys report short request and token windows. Everything is integral, so
//! a quota can travel inside events that compare for equality.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// One provider's limits at one moment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Quota {
    /// The provider, as named in the configuration; empty until the caller stamps it.
    pub provider: String,
    /// The plan, when the provider says: `Max 20x`, `Plus`, `Pro`.
    pub plan: Option<String>,
    /// The windows, most important first.
    pub windows: Vec<Window>,
    /// Anything else worth a line: credits, extra usage, why a window is missing.
    pub notes: Vec<String>,
    /// Where it came from.
    pub source: Source,
    /// When it was read, in Unix seconds.
    pub at: u64,
}

/// Where a [`Quota`] came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Source {
    /// The headers of a model response.
    Headers,
    /// The provider's usage endpoint.
    Endpoint,
}

/// What a [`Window`] measures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WindowKind {
    /// A rolling session window, usually five hours.
    Session,
    /// A day.
    Daily,
    /// A week.
    Weekly,
    /// A month or a billing cycle.
    Monthly,
    /// Requests in a short window (API keys).
    Requests,
    /// Tokens in a short window (API keys).
    Tokens,
    /// Prepaid credits or a spending limit.
    Credits,
}

impl WindowKind {
    /// Whether it is a plan window, as opposed to a short API-key rate limit.
    #[must_use]
    pub const fn is_plan(self) -> bool {
        !matches!(self, Self::Requests | Self::Tokens)
    }
}

/// One allowance and how much of it is used.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Window {
    /// What it is called on screen: `5h`, `week`, `Opus week`, `requests`.
    pub label: String,
    /// What it measures.
    pub kind: WindowKind,
    /// How much is used, in thousandths: 0 to 1000.
    pub used: u16,
    /// When it resets, in Unix seconds.
    pub resets_at: Option<u64>,
    /// The model family it caps, when it caps only one.
    pub scope: Option<String>,
    /// The allowance and what is left of it, when the provider counts in units.
    pub limit: Option<u64>,
    /// What is left of `limit`.
    pub remaining: Option<u64>,
    /// Whether the provider refuses requests until it resets.
    pub exhausted: bool,
}

impl Window {
    /// A window `used` thousandths full.
    #[must_use]
    pub fn new(label: impl Into<String>, kind: WindowKind, used: u16) -> Self {
        Self {
            label: label.into(),
            kind,
            used: used.min(1000),
            resets_at: None,
            scope: None,
            limit: None,
            remaining: None,
            exhausted: false,
        }
    }

    /// The share used, as a whole percentage.
    #[must_use]
    pub const fn percent(&self) -> u16 {
        (self.used + 5) / 10
    }
}

impl Quota {
    /// An empty quota from `source`, read now.
    #[must_use]
    pub fn new(source: Source) -> Self {
        Self {
            provider: String::new(),
            plan: None,
            windows: Vec::new(),
            notes: Vec::new(),
            source,
            at: now(),
        }
    }

    /// The window closest to its limit, plan windows first: what a status line shows.
    #[must_use]
    pub fn tightest(&self) -> Option<&Window> {
        self.windows
            .iter()
            .max_by_key(|window| (window.exhausted, window.kind.is_plan(), window.used))
    }

    /// Takes the windows `newer` reports, keeping the ones it does not; notes and the plan follow
    /// `newer` when it has them. Headers carry only some windows, endpoints all of them.
    pub fn merge(&mut self, newer: Self) {
        for window in newer.windows {
            match self
                .windows
                .iter_mut()
                .find(|old| old.kind == window.kind && old.scope == window.scope)
            {
                Some(old) => *old = window,
                None => self.windows.push(window),
            }
        }
        self.windows
            .sort_by_key(|window| (window.kind, window.scope.clone()));
        if newer.plan.is_some() {
            self.plan = newer.plan;
        }
        if !newer.notes.is_empty() {
            self.notes = newer.notes;
        }
        self.at = self.at.max(newer.at);
        if newer.source == Source::Endpoint {
            self.source = Source::Endpoint;
        }
    }
}

/// A threshold a window passed: what a warning is about.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Crossing {
    /// The window's label.
    pub label: String,
    /// The threshold passed, in percent: 75, 90 or 100.
    pub threshold: u16,
    /// How much is used now, in thousandths.
    pub used: u16,
    /// When the window resets, in Unix seconds.
    pub resets_at: Option<u64>,
}

/// The percentages that are worth a warning as a plan window fills.
pub const THRESHOLDS: [u16; 3] = [75, 90, 100];

/// How far apart two readings of one window may say it resets, in seconds: endpoints round, and
/// a time given as "resets in" drifts with each request. A window that resets later than this
/// is the next one.
const DRIFT: u64 = 30 * 60;

/// The thresholds plan windows passed between `old` and `new`, highest per window.
///
/// Only a window seen before can pass one: the first reading of a window (a provider just
/// logged in to, say) is where it stands, which the footer shows, not something that happened.
/// A window that reset in between starts from nothing, so it warns again as it fills.
#[must_use]
pub fn crossings(old: Option<&Quota>, new: &Quota) -> Vec<Crossing> {
    new.windows
        .iter()
        .filter(|window| window.kind.is_plan())
        .filter_map(|window| {
            let earlier = old?
                .windows
                .iter()
                .find(|earlier| earlier.kind == window.kind && earlier.scope == window.scope)?;
            let same = match (earlier.resets_at, window.resets_at) {
                (Some(then), Some(now)) => then.abs_diff(now) <= DRIFT,
                (then, now) => then == now,
            };
            let before = if same { earlier.used } else { 0 };
            let now = if window.exhausted { 1000 } else { window.used };
            THRESHOLDS
                .iter()
                .rev()
                .find(|threshold| before < **threshold * 10 && now >= **threshold * 10)
                .map(|threshold| Crossing {
                    label: window.label.clone(),
                    threshold: *threshold,
                    used: now,
                    resets_at: window.resets_at,
                })
        })
        .collect()
}

/// The current time, in Unix seconds.
#[must_use]
pub fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_secs())
}

/// A fraction `numerator / denominator` in thousandths, clamped to 0..=1000.
#[must_use]
pub fn per_mille(numerator: u64, denominator: u64) -> u16 {
    if denominator == 0 {
        return 0;
    }
    let value = numerator.saturating_mul(1000) / denominator;
    u16::try_from(value.min(1000)).unwrap_or(1000)
}

/// A decimal number of `scale` (1.0 for a fraction, 100.0 for a percentage) in thousandths.
#[must_use]
pub fn per_mille_of(text: &str, scale: f64) -> Option<u16> {
    let value: f64 = text.trim().parse().ok()?;
    if !value.is_finite() || scale <= 0.0 {
        return None;
    }
    let thousandths = (value / scale * 1000.0).round().clamp(0.0, 1000.0);
    // Clamped to 0..=1000 above, so the conversion is exact.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped to 0..=1000"
    )]
    Some(thousandths as u16)
}

/// Parses an RFC 3339 timestamp (`2026-11-24T14:00:00Z`, `…+01:00`, fractional seconds allowed)
/// into Unix milliseconds.
#[must_use]
pub fn rfc3339_ms(text: &str) -> Option<u64> {
    let text = text.trim();
    let bytes = text.as_bytes();
    if bytes.len() < 19 || !matches!(bytes.get(10), Some(b'T' | b't' | b' ')) {
        return None;
    }
    let number = |range: std::ops::Range<usize>| text.get(range)?.parse::<i64>().ok();
    let (year, month, day) = (number(0..4)?, number(5..7)?, number(8..10)?);
    let (hour, minute, second) = (number(11..13)?, number(14..16)?, number(17..19)?);
    let mut rest = &text[19..];
    let millis = if let Some(fraction) = rest.strip_prefix('.') {
        let digits: String = fraction.chars().take_while(char::is_ascii_digit).collect();
        rest = &fraction[digits.len()..];
        let first: String = digits.chars().chain("000".chars()).take(3).collect();
        first.parse::<i64>().ok()?
    } else {
        0
    };
    let offset = match rest {
        "" | "Z" | "z" => 0,
        _ => {
            let sign = match rest.as_bytes().first() {
                Some(b'+') => 1,
                Some(b'-') => -1,
                _ => return None,
            };
            let hours: i64 = rest.get(1..3)?.parse().ok()?;
            let minutes: i64 = rest
                .get(3..)
                .map(|tail| tail.trim_start_matches(':'))
                .filter(|tail| !tail.is_empty())
                .map_or(Some(0), |tail| tail.parse().ok())?;
            sign * (hours * 3600 + minutes * 60)
        }
    };
    let days = days_from_civil(year, month, day)?;
    let seconds = days * 86_400 + hour * 3600 + minute * 60 + second - offset;
    u64::try_from(seconds * 1000 + millis).ok()
}

/// Howard Hinnant's `days_from_civil`: days since 1970-01-01.
#[must_use]
pub const fn days_from_civil(year: i64, month: i64, day: i64) -> Option<i64> {
    if month < 1 || month > 12 || day < 1 || day > 31 {
        return None;
    }
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let m = if month > 2 { month - 3 } else { month + 9 };
    let doy = (153 * m + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some(era * 146_097 + doe - 719_468)
}

/// Parses a reset written as a duration, the way OpenAI-style headers do: `1s`, `6m0s`,
/// `1h2m3.5s`, `20ms`, or bare seconds.
#[must_use]
pub fn duration_text(text: &str) -> Option<Duration> {
    let text = text.trim();
    if let Ok(seconds) = text.parse::<f64>() {
        return Duration::try_from_secs_f64(seconds).ok();
    }
    let mut total = 0.0;
    let mut number = String::new();
    let mut chars = text.chars().peekable();
    let mut any = false;
    while let Some(c) = chars.next() {
        if c.is_ascii_digit() || c == '.' {
            number.push(c);
            continue;
        }
        let value: f64 = number.parse().ok()?;
        number.clear();
        let unit = match c {
            'h' => 3600.0,
            'm' if chars.peek() == Some(&'s') => {
                chars.next();
                0.001
            }
            'm' => 60.0,
            's' => 1.0,
            _ => return None,
        };
        total = value.mul_add(unit, total);
        any = true;
    }
    if !number.is_empty() || !any {
        return None;
    }
    Duration::try_from_secs_f64(total).ok()
}

/// What a set of response headers says about limits, if anything.
///
/// `get` looks a header up by its lower-case name. Recognises Anthropic's subscription
/// (`unified`) and API-key headers, Codex's `x-codex-*` and the OpenAI-style `x-ratelimit-*`
/// most servers send.
#[must_use]
pub fn from_headers(get: &dyn Fn(&str) -> Option<String>) -> Option<Quota> {
    let now = now();
    let mut quota = Quota::new(Source::Headers);
    quota.at = now;
    anthropic_unified(get, &mut quota);
    codex(get, now, &mut quota);
    if quota.windows.is_empty() {
        anthropic_key(get, &mut quota);
    }
    if quota.windows.is_empty() {
        openai_style(get, now, &mut quota);
    }
    (!quota.windows.is_empty() || !quota.notes.is_empty()).then_some(quota)
}

/// `anthropic-ratelimit-unified-{5h,7d}-{utilization,reset}` and the overall status.
fn anthropic_unified(get: &dyn Fn(&str) -> Option<String>, quota: &mut Quota) {
    const PREFIX: &str = "anthropic-ratelimit-unified";
    let status = get(&format!("{PREFIX}-status"));
    let claim = get(&format!("{PREFIX}-representative-claim"));
    for (abbrev, claim_name, label, kind) in [
        ("5h", "five_hour", "5h", WindowKind::Session),
        ("7d", "seven_day", "week", WindowKind::Weekly),
        ("7d_opus", "seven_day_opus", "Opus week", WindowKind::Weekly),
        (
            "7d_sonnet",
            "seven_day_sonnet",
            "Sonnet week",
            WindowKind::Weekly,
        ),
    ] {
        let Some(used) = get(&format!("{PREFIX}-{abbrev}-utilization"))
            .and_then(|value| per_mille_of(&value, 1.0))
        else {
            continue;
        };
        let mut window = Window::new(label, kind, used);
        window.resets_at = get(&format!("{PREFIX}-{abbrev}-reset"))
            .and_then(|value| value.trim().parse::<u64>().ok());
        if abbrev.contains('_') {
            window.scope = abbrev.split('_').nth(1).map(str::to_owned);
        }
        let own_status = get(&format!("{PREFIX}-{abbrev}-status"));
        window.exhausted = own_status.as_deref() == Some("rejected")
            || (status.as_deref() == Some("rejected") && claim.as_deref() == Some(claim_name));
        quota.windows.push(window);
    }
    if get(&format!("{PREFIX}-overage-status")).as_deref() == Some("allowed")
        && status.as_deref() == Some("rejected")
    {
        quota
            .notes
            .push("the plan's limit is reached; extra usage is being billed".to_owned());
    }
}

/// `x-codex-{primary,secondary}-*` and the credit balance.
fn codex(get: &dyn Fn(&str) -> Option<String>, now: u64, quota: &mut Quota) {
    for lane in ["primary", "secondary"] {
        let Some(used) = get(&format!("x-codex-{lane}-used-percent"))
            .and_then(|value| per_mille_of(&value, 100.0))
        else {
            continue;
        };
        let minutes = get(&format!("x-codex-{lane}-window-minutes"))
            .and_then(|value| value.trim().parse::<u64>().ok());
        let (label, kind) = window_by_minutes(minutes, lane == "primary");
        let mut window = Window::new(label, kind, used);
        window.resets_at = get(&format!("x-codex-{lane}-reset-at"))
            .and_then(|value| value.trim().parse::<u64>().ok())
            .or_else(|| {
                get(&format!("x-codex-{lane}-reset-after-seconds"))
                    .and_then(|value| value.trim().parse::<u64>().ok())
                    .map(|seconds| now + seconds)
            });
        window.exhausted = window.used >= 1000;
        quota.windows.push(window);
    }
    if get("x-codex-credits-has-credits").as_deref() == Some("true") {
        if get("x-codex-credits-unlimited").as_deref() == Some("true") {
            quota.notes.push("credits: unlimited".to_owned());
        } else if let Some(balance) = get("x-codex-credits-balance") {
            quota.notes.push(format!("credits: {}", balance.trim()));
        }
    }
}

/// A window's name and kind from its length in minutes: Codex labels windows by length, and
/// a lone weekly window can come first (hermes #65387). `first` picks the fallback.
#[must_use]
pub fn window_by_minutes(minutes: Option<u64>, first: bool) -> (String, WindowKind) {
    match minutes {
        Some(300) => ("5h".to_owned(), WindowKind::Session),
        Some(1440) => ("day".to_owned(), WindowKind::Daily),
        Some(10_080) => ("week".to_owned(), WindowKind::Weekly),
        Some(minutes) if minutes >= 40_320 => ("month".to_owned(), WindowKind::Monthly),
        Some(minutes) if minutes % 1440 == 0 => {
            (format!("{}d", minutes / 1440), WindowKind::Weekly)
        }
        Some(minutes) if minutes % 60 == 0 => (format!("{}h", minutes / 60), WindowKind::Session),
        Some(minutes) => (format!("{minutes}m"), WindowKind::Session),
        None if first => ("5h".to_owned(), WindowKind::Session),
        None => ("week".to_owned(), WindowKind::Weekly),
    }
}

/// `anthropic-ratelimit-{requests,tokens,input-tokens,output-tokens}-{limit,remaining,reset}`.
fn anthropic_key(get: &dyn Fn(&str) -> Option<String>, quota: &mut Quota) {
    for (name, label, kind) in [
        ("requests", "requests", WindowKind::Requests),
        ("input-tokens", "input tokens", WindowKind::Tokens),
        ("output-tokens", "output tokens", WindowKind::Tokens),
        ("tokens", "tokens", WindowKind::Tokens),
    ] {
        let header = |part: &str| get(&format!("anthropic-ratelimit-{name}-{part}"));
        let Some(window) = counted(
            label,
            kind,
            header("limit"),
            header("remaining"),
            header("reset")
                .and_then(|value| rfc3339_ms(&value))
                .map(|ms| ms / 1000),
        ) else {
            continue;
        };
        // The combined token window repeats what the input and output windows say.
        if name == "tokens" && quota.windows.iter().any(|w| w.kind == WindowKind::Tokens) {
            continue;
        }
        quota.windows.push(window);
    }
}

/// `x-ratelimit-{limit,remaining,reset}-{requests,tokens}`, and the bare
/// `x-ratelimit-{limit,remaining,reset}` some routers send.
fn openai_style(get: &dyn Fn(&str) -> Option<String>, now: u64, quota: &mut Quota) {
    let reset = |value: String| -> Option<u64> {
        let trimmed = value.trim();
        // Routers send a Unix time in milliseconds; OpenAI sends a duration.
        match trimmed.parse::<u64>() {
            Ok(ms) if ms > 1_000_000_000_000 => Some(ms / 1000),
            Ok(seconds) if seconds > 1_000_000_000 => Some(seconds),
            _ => duration_text(trimmed).map(|wait| now + wait.as_secs().max(1)),
        }
    };
    for (suffix, label, kind) in [
        ("-requests", "requests", WindowKind::Requests),
        ("-tokens", "tokens", WindowKind::Tokens),
        ("", "requests", WindowKind::Requests),
    ] {
        if suffix.is_empty() && !quota.windows.is_empty() {
            break;
        }
        let header = |part: &str| get(&format!("x-ratelimit-{part}{suffix}"));
        if let Some(window) = counted(
            label,
            kind,
            header("limit"),
            header("remaining"),
            header("reset").and_then(reset),
        ) {
            quota.windows.push(window);
        }
    }
}

/// A window from a limit and what remains of it.
fn counted(
    label: &str,
    kind: WindowKind,
    limit: Option<String>,
    remaining: Option<String>,
    resets_at: Option<u64>,
) -> Option<Window> {
    let limit: u64 = limit?.trim().parse().ok()?;
    let remaining: u64 = remaining?.trim().parse().ok()?;
    if limit == 0 {
        return None;
    }
    let mut window = Window::new(
        label,
        kind,
        per_mille(limit.saturating_sub(remaining), limit),
    );
    window.limit = Some(limit);
    window.remaining = Some(remaining.min(limit));
    window.resets_at = resets_at;
    window.exhausted = remaining == 0;
    Some(window)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    fn headers(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect();
        move |name| map.get(name).cloned()
    }

    #[test]
    fn reads_claude_subscription_windows() {
        let get = headers(&[
            ("anthropic-ratelimit-unified-5h-utilization", "0.42"),
            ("anthropic-ratelimit-unified-5h-reset", "1795500000"),
            ("anthropic-ratelimit-unified-7d-utilization", "1.0"),
            ("anthropic-ratelimit-unified-7d-reset", "1795900000"),
            ("anthropic-ratelimit-unified-status", "rejected"),
            (
                "anthropic-ratelimit-unified-representative-claim",
                "seven_day",
            ),
        ]);
        let quota = from_headers(&get).expect("a quota");
        assert_eq!(quota.windows.len(), 2);
        let session = &quota.windows[0];
        assert_eq!((session.label.as_str(), session.used), ("5h", 420));
        assert_eq!(session.resets_at, Some(1_795_500_000));
        assert!(!session.exhausted);
        let week = &quota.windows[1];
        assert_eq!(
            (week.kind, week.used, week.exhausted),
            (WindowKind::Weekly, 1000, true)
        );
        assert_eq!(quota.tightest().map(|w| w.label.as_str()), Some("week"));
    }

    #[test]
    fn reads_codex_windows_by_length_not_position() {
        let get = headers(&[
            ("x-codex-primary-used-percent", "73.5"),
            ("x-codex-primary-window-minutes", "10080"),
            ("x-codex-primary-reset-after-seconds", "3600"),
            ("x-codex-credits-has-credits", "true"),
            ("x-codex-credits-balance", "12.50"),
        ]);
        let quota = from_headers(&get).expect("a quota");
        let window = &quota.windows[0];
        assert_eq!((window.label.as_str(), window.used), ("week", 735));
        assert!(window.resets_at.is_some_and(|at| at >= now() + 3599));
        assert_eq!(quota.notes, ["credits: 12.50"]);
    }

    #[test]
    fn reads_api_key_rate_limits() {
        let get = headers(&[
            ("x-ratelimit-limit-requests", "500"),
            ("x-ratelimit-remaining-requests", "125"),
            ("x-ratelimit-reset-requests", "6m0s"),
            ("x-ratelimit-limit-tokens", "30000"),
            ("x-ratelimit-remaining-tokens", "30000"),
            ("x-ratelimit-reset-tokens", "20ms"),
        ]);
        let quota = from_headers(&get).expect("a quota");
        assert_eq!(quota.windows.len(), 2);
        assert_eq!(quota.windows[0].used, 750);
        assert_eq!(quota.windows[0].remaining, Some(125));
        assert!(
            quota.windows[0]
                .resets_at
                .is_some_and(|at| at >= now() + 359)
        );
        assert_eq!(quota.windows[1].used, 0);

        let anthropic = headers(&[
            ("anthropic-ratelimit-requests-limit", "50"),
            ("anthropic-ratelimit-requests-remaining", "0"),
            ("anthropic-ratelimit-requests-reset", "2026-11-24T14:00:00Z"),
        ]);
        let quota = from_headers(&anthropic).expect("a quota");
        assert!(quota.windows[0].exhausted);
        assert_eq!(quota.windows[0].resets_at, Some(1_795_528_800));
        assert!(from_headers(&headers(&[("content-type", "text/event-stream")])).is_none());
    }

    #[test]
    fn parses_times_and_durations() {
        assert_eq!(rfc3339_ms("1970-01-01T00:00:00Z"), Some(0));
        assert_eq!(
            rfc3339_ms("2026-11-24T15:00:00.250+01:00"),
            Some(1_795_528_800_250)
        );
        assert_eq!(rfc3339_ms("2026-11-24"), None);
        assert_eq!(duration_text("6m0s"), Some(Duration::from_secs(360)));
        assert_eq!(
            duration_text("1h2m3.5s"),
            Some(Duration::from_millis(3_723_500))
        );
        assert_eq!(duration_text("20ms"), Some(Duration::from_millis(20)));
        assert_eq!(duration_text("12"), Some(Duration::from_secs(12)));
        assert_eq!(duration_text("soon"), None);
        assert_eq!(per_mille_of("0.4567", 1.0), Some(457));
        assert_eq!(per_mille_of("250", 100.0), Some(1000));
    }

    #[test]
    fn warns_once_per_threshold_and_again_after_a_reset() {
        let snapshot = |used: u16, resets_at: u64| {
            let mut quota = Quota::new(Source::Headers);
            let mut window = Window::new("5h", WindowKind::Session, used);
            window.resets_at = Some(resets_at);
            quota.windows.push(window);
            quota
        };
        let none = Vec::<Crossing>::new();
        // The first reading is where the window stands, not a crossing.
        assert_eq!(crossings(None, &snapshot(800, 10_000)), none);
        assert_eq!(
            crossings(Some(&Quota::new(Source::Headers)), &snapshot(800, 10_000)),
            none,
            "a window this provider never reported"
        );

        let first = snapshot(700, 10_000);
        let warned = crossings(Some(&first), &snapshot(800, 10_000));
        assert_eq!(warned.len(), 1);
        assert_eq!(warned[0].threshold, 75);
        assert_eq!(
            crossings(Some(&snapshot(800, 10_000)), &snapshot(850, 10_000)),
            none
        );
        // The reset time drifts a minute between readings: still the same window.
        assert_eq!(
            crossings(Some(&snapshot(800, 10_000)), &snapshot(850, 10_060)),
            none,
            "drift is not a new window"
        );
        assert_eq!(
            crossings(Some(&first), &snapshot(950, 10_030))[0].threshold,
            90
        );
        assert_eq!(
            crossings(Some(&snapshot(950, 10_000)), &snapshot(780, 28_000))[0].threshold,
            75,
            "a new window warns again"
        );
    }

    #[test]
    fn merging_keeps_windows_the_newer_snapshot_lacks() {
        let mut book = Quota::new(Source::Endpoint);
        book.windows = vec![
            Window::new("5h", WindowKind::Session, 100),
            Window::new("week", WindowKind::Weekly, 300),
        ];
        let mut newer = Quota::new(Source::Headers);
        newer.windows = vec![Window::new("5h", WindowKind::Session, 150)];
        book.merge(newer);
        assert_eq!(
            book.windows.iter().map(|w| w.used).collect::<Vec<_>>(),
            [150, 300]
        );
        assert_eq!(book.source, Source::Endpoint);
    }
}
