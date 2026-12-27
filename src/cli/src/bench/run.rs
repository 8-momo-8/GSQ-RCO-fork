//! `gufo bench` after its command line.

use std::time::Instant;

use crate::bench::Request;
use crate::host::crt::{error_text, print_text};
use crate::text::run::{Answer, Cache, Choice, Command, Model, Workload, choose, with_runner};

/// The checks after the command line was read; what to measure.
fn check(model: &mut impl Model, request: &Request) -> Result<Workload, Vec<u8>> {
    let mut request = request.clone();
    // Giving one workload drops the default of the other.
    match (&request.n_prompt, &request.n_gen) {
        (Some(_), None) => request.n_gen = Some(Vec::new()),
        (None, Some(_)) => request.n_prompt = Some(Vec::new()),
        _ => {}
    }
    let empty = |lengths: &Option<Vec<u64>>| lengths.as_ref().is_some_and(Vec::is_empty);
    if request.repetitions == Some(0)
        || (empty(&request.n_prompt)
            && empty(&request.n_gen)
            && request.validate_prefill.unwrap_or(0) == 0)
    {
        return Err(b"Benchmark needs positive repetitions and at least one workload".to_vec());
    }
    let workload = model.create_bench(&request)?;
    request.draft.warn_deprecated();
    Ok(workload)
}

/// Runs the benchmark over `model`; the exit code, and whether the usage
/// follows what was printed.
pub(crate) fn run(mut model: impl Model, request: &Request) -> (i32, bool) {
    let workload = match check(&mut model, request) {
        Ok(workload) => workload,
        Err(message) => {
            error_text(&[b"Error: ", &message, b"\n"]);
            return (2, true);
        }
    };
    let Some(path) = &request.model else {
        error_text(&[b"Error: --model <PATH> is required\n"]);
        return (2, false);
    };
    let start = Instant::now();
    let path = model.native(path);
    let concurrent = request.concurrency.iter().flatten().any(|&count| count != 1);
    let adapted = request.lora.requested();
    let backend = request.draft.backend();
    let command = Command::Bench { concurrent };
    let code = match choose(&mut model, command, &path, adapted, backend, b"", start) {
        Err(code) => code,
        Ok(Choice::Driver) => model.drive(),
        Ok(Choice::Runner) => with_runner(model, &path, start, |model, id| {
            measure(model, id, &workload, adapted, &mut print_text)
        }),
    };
    (code, false)
}

/// Standard MT19937, matching the C++ `std::mt19937(20261214U)` seed stream.
struct Mt19937 {
    state: [u32; 624],
    index: usize,
}

impl Mt19937 {
    fn new(seed: u32) -> Self {
        let mut state = [0u32; 624];
        state[0] = seed;
        for i in 1..624 {
            state[i] = 1812433253u32
                .wrapping_mul(state[i - 1] ^ (state[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        Self { state, index: 624 }
    }

    fn twist(&mut self) {
        for i in 0..624 {
            let y = (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % 624] & 0x7fff_ffff);
            let mut value = self.state[(i + 397) % 624] ^ (y >> 1);
            if y & 1 != 0 {
                value ^= 0x9908_b0df;
            }
            self.state[i] = value;
        }
        self.index = 0;
    }

    fn next_u32(&mut self) -> u32 {
        if self.index >= 624 {
            self.twist();
        }
        let mut y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }
}

/// A prompt of exactly `tokens` tokens, from seeded varied sentences.
/// (A single repeated sentence made speculative acceptance near-perfect and
/// tg unrepresentative of serving workloads.)
fn prompt_of(model: &impl Model, tokens: usize) -> Result<Vec<u8>, Vec<u8>> {
    static SENTENCES: [&[u8]; 16] = [
        b"The deployment pipeline handles retries with exponential backoff. ",
        b"Quarterly revenue grew while operating costs stayed flat. ",
        b"The kernel launches one thread block per row of the matrix. ",
        b"She opened the gate and walked into the garden before dawn. ",
        b"{\"id\": 42, \"status\": \"ready\", \"count\": 17} ",
        b"The committee requested a detailed report on market conditions. ",
        b"for (std::size_t i = 0; i < n; ++i) sum += values[i]; ",
        b"The river bends north past the mountain ridge at dawn. ",
        b"Customers reported an error after the second deployment. ",
        b"return std::optional<Tensor>(std::move(buffer)); ",
        b"The temperature outside rose slowly through the afternoon. ",
        b"SELECT id, title FROM docs WHERE score > 0.5 ORDER BY score; ",
        b"The buffer pool evicts the least recently used page first. ",
        b"A stable sort preserves the order of equal elements. ",
        b"The orchestra tuned their instruments before the concert. ",
        b"Gradient clipping prevents the loss from exploding suddenly. ",
    ];
    if model.count_tokens(b"")? >= tokens {
        return Ok(Vec::new());
    }
    let mut rng = Mt19937::new(20_261_214);
    let mut text = Vec::new();
    let mut ends = Vec::new();
    let append = |count: usize, rng: &mut Mt19937, text: &mut Vec<u8>, ends: &mut Vec<usize>| {
        for _ in 0..count {
            let sentence = SENTENCES[(rng.next_u32() as usize) % SENTENCES.len()];
            text.extend_from_slice(sentence);
            ends.push(text.len());
        }
    };
    // Bracket by doubling sentence counts, then binary search the exact
    // prefix at sentence boundaries so the same seeded stream is generated
    // without re-tokenizing every earlier phrase once per appended sentence.
    append(1, &mut rng, &mut text, &mut ends);
    let (mut low, mut high) = (0usize, 1usize);
    while model.count_tokens(&text)? < tokens {
        low = high;
        append(high, &mut rng, &mut text, &mut ends);
        high *= 2;
    }
    while high - low > 1 {
        let middle = low + (high - low) / 2;
        if model.count_tokens(&text[..ends[middle - 1]])? < tokens {
            low = middle;
        } else {
            high = middle;
        }
    }
    // Trim the last sentence to the longest prefix of at most `tokens`
    // tokens. Bisect instead of popping one byte per count: every count
    // tokenizes the whole prefix, and a long final sentence would otherwise
    // cost dozens of full passes over the prompt.
    let mut end = ends[high - 1];
    if model.count_tokens(&text[..end])? > tokens {
        let mut low = 0;
        let mut high = end;
        while high - low > 1 {
            let middle = low + (high - low) / 2;
            if model.count_tokens(&text[..middle])? <= tokens {
                low = middle;
            } else {
                high = middle;
            }
        }
        end = low;
    }
    text.truncate(end);
    Ok(text)
}

/// The mean of `rates` and their sample standard deviation.
#[allow(clippy::cast_precision_loss)]
fn spread(rates: &[f64]) -> String {
    let count = rates.len() as f64;
    let mean = rates.iter().sum::<f64>() / count;
    let squares: f64 = rates.iter().map(|rate| (rate - mean) * (rate - mean)).sum();
    let deviation = if rates.len() > 1 { (squares / (count - 1.0)).sqrt() } else { 0.0 };
    format!("{mean:.2} \u{b1} {deviation:.2}")
}

/// The table of the results, a row at a time.
struct Table<'a> {
    id: &'a str,
    width: usize,
    /// The rate of a test without a timed run.
    none: &'a str,
    print: &'a mut dyn FnMut(&[u8]),
}

impl Table<'_> {
    fn line(&mut self, name: &str, test: &str, rate: &str) {
        let width = self.width;
        (self.print)(format!("| {name:<width$} | {test:>18} | {rate:>21} |\n").as_bytes());
    }
    fn head(&mut self) {
        self.line("model", "test", "t/s");
        self.line(&"-".repeat(self.width), &"-".repeat(18), &"-".repeat(21));
    }
    fn row(&mut self, axis: &str, tokens: usize, depth: usize, rates: &[f64]) {
        let mut test = format!("{axis}{tokens}");
        if depth > 0 {
            test += &format!(" @ d{depth}");
        }
        let rate = if rates.is_empty() { self.none.to_owned() } else { spread(rates) };
        self.line(self.id, &test, &rate);
    }
}

/// Runs of one prompt after a context, which the session already holds: the
/// first run prefills it and later ones restore it from the prompt cache.
struct Runs<'a> {
    depth: usize,
    context: &'a [u8],
    prompt: Vec<u8>,
    prompted: usize,
    generated: usize,
    adapted: bool,
}

impl Runs<'_> {
    fn next(&self, model: &mut impl Model) -> Result<Answer, Vec<u8>> {
        let reuse = self.depth > 0;
        if reuse {
            model.measure(self.context, 1, Cache { reuse, capture: true })?;
        }
        let prompt = [self.context, &self.prompt].concat();
        let run = model.measure(&prompt, self.generated, Cache { reuse, capture: false })?;
        let asked = (self.depth + self.prompted, self.generated);
        if self.adapted && (run.prompt_tokens, run.completion_tokens) != asked {
            return Err(format!(
                "benchmark requested {} prompt and {} generated tokens, ran {} and {}",
                asked.0, asked.1, run.prompt_tokens, run.completion_tokens
            )
            .into_bytes());
        }
        Ok(run)
    }
}

/// Runs the workloads on the loaded model and gives `print` the table.
fn measure(
    model: &mut impl Model,
    id: &[u8],
    workload: &Workload,
    adapted: bool,
    print: &mut dyn FnMut(&[u8]),
) -> Result<(), Vec<u8>> {
    /// Generation without a context continues a prompt this long.
    const SEED_TOKENS: usize = 16;
    let none = if adapted { "n/a" } else { "0" };
    let name = String::from_utf8_lossy(id);
    let mut table = Table { id: &name, width: id.len().max(5), none, print };
    table.head();
    // Tokens every prompt starts with, such as a beginning-of-sequence token.
    let framing = model.count_tokens(b"")?;
    // The first pass of each test is not timed: it prepares the kernels of its
    // shape, and a draft model's calibration settles.
    let passes = workload.repetitions.max(1) + 1;
    for &depth in &workload.depths {
        let context = if depth > 0 { prompt_of(model, depth)? } else { Vec::new() };
        let context = &context[..];
        for &prompted in &workload.prompts {
            let prompt = prompt_of(model, prompted + if depth > 0 { framing } else { 0 })?;
            let runs = Runs { depth, context, prompt, prompted, generated: 1, adapted };
            let mut rates = Vec::new();
            for pass in 0..passes {
                let run = runs.next(model)?;
                let held = run.cached_prompt_tokens;
                // A model may continue from a boundary slightly before the
                // context's end. Anything less is another depth than the row's.
                if depth > 0 && (held == 0 || held + workload.prefill_unit < depth) {
                    return Err(format!(
                        "benchmark needs {depth} tokens of context, but the prompt cache held {held}"
                    )
                    .into_bytes());
                }
                if pass > 0 {
                    rates.extend(run.prefill_rate(run.prompt_tokens.saturating_sub(held)));
                }
            }
            table.row("pp", prompted, depth, &rates);
        }
        for &generated in &workload.generations {
            let prompted = if depth > 0 { 0 } else { SEED_TOKENS };
            let prompt = if depth > 0 { Vec::new() } else { prompt_of(model, prompted)? };
            let runs = Runs { depth, context, prompt, prompted, generated, adapted };
            let mut rates = Vec::new();
            for pass in 0..passes {
                let run = runs.next(model)?;
                if pass > 0 {
                    rates.extend(run.decode_rate());
                }
            }
            table.row("tg", generated, depth, &rates);
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "run_tests.rs"]
mod tests;
