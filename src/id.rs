//! Correlation identifiers for `run`, `compare` and `agent` (Task 9, Infrastructure C).
//!
//! An identifier ties audit records together: a decision to its outcome, a compare's models
//! to one another, an agent's turns to their session. **It is a label, never a credential:**
//! it grants nothing, and nothing in Assay checks it before acting.
//!
//! **Format:** `<prefix>-<counter>`. The prefix is 32 lower-case hexadecimal digits (128
//! bits). The counter is lower-case hexadecimal without leading zeros (`0`, `1`, ... `a`,
//! ...). The callers build child identifiers from it exactly as before: `<compare_id>-<n>`
//! and `<agent_id>-<turn>`.
//!
//! **Prefix:** 128 bits from the operating system's randomness source, [`ENTROPY_SOURCE`],
//! read when an identifier is needed and none is stored yet. Exactly one prefix is stored per
//! process, and every successful caller uses it; the source itself may be read more than once
//! (see "How often the source is read" below). **Counter:** one per process,
//! starting at 0. Each identifier takes the next value with one checked atomic step, so no
//! two callers get the same value, even on different threads. The counter never wraps: its
//! last value is `u64::MAX - 1`, and from then on every request fails with
//! [`IdError::Exhausted`]. No value is ever handed out twice.
//!
//! **Uniqueness:**
//! - **Within one process** it is guaranteed: one prefix, distinct counter values.
//! - **Across processes** it is collision resistance, not a guarantee. Two processes share a
//!   prefix only if two independent 128-bit random draws are equal. For `n` processes, the
//!   chance that any two share one is below `n² / 2¹²⁹` (about 1.5 × 10⁻²⁷ for a million
//!   processes).
//! - **Not checked:** nothing compares identifiers with earlier audit records.
//!
//! **No fallback.** If the randomness source cannot be opened or read, or the counter is
//! used up, the caller gets an [`IdError`]. `run`, `compare` and `agent` ask for their
//! identifier first, so they refuse before any session audit record, authorization decision
//! or connection. Nothing falls back to the clock or the process id (the scheme before
//! Infrastructure C).
//!
//! **What a refusal does not promise.** It does not mean the audit file is untouched. The
//! command-line program opens the audit log at startup, before the command asks for its
//! identifier, and that open may create the file or append one newline to finish a line an
//! earlier run left incomplete (`AuditLog::open` in `src/audit.rs`). Neither is a session
//! record.
//!
//! **Assumptions and limits:**
//! - **Platform.** A Unix system with [`ENTROPY_SOURCE`]. macOS is the platform this is
//!   built and tested on. On a system that is not Unix, every request fails with
//!   [`IdError::Unsupported`], so `run`, `compare` and `agent` refuse there. Before
//!   Infrastructure C they would have used the clock; such systems were never built or
//!   tested.
//! - **Process memory.** The prefix and counter live in this process's memory. Assay starts
//!   other programs only through `std::process::Command` (fork and then exec), and exec
//!   replaces the child's memory, so no child inherits them. A library caller that forks
//!   **without** exec, then makes identifiers in both processes, would get the same prefix and
//!   the same counter values in both. That use is not supported.
//! - **The read has no named timeout.** This is a specific exception to the rule that every
//!   wait has one, approved for Infrastructure C.
//!   - On macOS, [`ENTROPY_SOURCE`] does not block once the system is running.
//!   - A short read is continued and a read interrupted by a signal is retried
//!     (`Read::read_exact`), until all 16 bytes have arrived. A source that ends early is an
//!     error.
//!   - An open or read that the file system or kernel stalls is not bounded, and Ctrl-C is
//!     not heard during it: it runs on the async task's own thread, which listens for Ctrl-C
//!     only at its waits.
//!   - **How often the source is read.** Once a prefix is stored, the source is not read
//!     again. Until then, every caller that finds no stored prefix opens and reads the source
//!     itself: threads that arrive together each read their own 16 bytes, and a call after a
//!     failed attempt reads afresh. So the source can be opened and read more than once in a
//!     process, and each such read is unbounded in the way described above. Only one prefix
//!     is ever stored, and every caller that succeeds takes its identifier from it.

use std::fmt;
use std::fs::File;
use std::io::{self, Read};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Where the prefix's random bytes come from.
pub const ENTROPY_SOURCE: &str = "/dev/urandom";
/// The prefix's length in bytes (128 bits, shown as 32 hexadecimal digits).
const PREFIX_BYTES: usize = 16;

/// Why no identifier could be made. Every case refuses the operation; none falls back.
#[derive(Debug, Clone, PartialEq)]
pub enum IdError {
    /// The randomness source could not be opened or read (the system's reason).
    Entropy(String),
    /// This process has handed out the counter's last value.
    Exhausted,
    /// No randomness source is implemented for this system.
    Unsupported,
}

impl fmt::Display for IdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Entropy(why) => write!(
                f,
                "no identifier could be made: cannot read {ENTROPY_SOURCE} ({why})"
            ),
            Self::Exhausted => write!(
                f,
                "no identifier could be made: this process has used up its identifier counter"
            ),
            Self::Unsupported => write!(
                f,
                "no identifier could be made: this system has no supported randomness source"
            ),
        }
    }
}

/// One prefix and its counter.
struct Generator {
    prefix: String,
    next: AtomicU64,
}

impl Generator {
    /// Reads exactly `PREFIX_BYTES` bytes from `source`. `read_exact` continues after a
    /// short read and retries an interrupted one; a source that ends early is an error.
    fn from_source(source: &mut dyn Read) -> Result<Self, IdError> {
        let mut bytes = [0_u8; PREFIX_BYTES];
        source
            .read_exact(&mut bytes)
            .map_err(|error| IdError::Entropy(error.to_string()))?;
        Ok(Self::new(bytes, 0))
    }

    fn new(bytes: [u8; PREFIX_BYTES], next: u64) -> Self {
        let prefix = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
        Self {
            prefix,
            next: AtomicU64::new(next),
        }
    }

    /// The next identifier. `fetch_update` is one atomic read-modify-write: each successful
    /// call gets a different counter value. `checked_add` refuses to go past `u64::MAX`, so
    /// the counter never wraps. (`Relaxed` ordering is enough: only this one value is
    /// shared, and atomic updates to a single value are never lost or duplicated.)
    fn allocate(&self) -> Result<String, IdError> {
        let value = self
            .next
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map_err(|_| IdError::Exhausted)?;
        Ok(format!("{}-{value:x}", self.prefix))
    }
}

/// This process's generator, made on first use.
static GENERATOR: OnceLock<Generator> = OnceLock::new();

/// A new identifier for a `run` request, a `compare` or an `agent` session.
pub fn new_id() -> Result<String, IdError> {
    if cfg!(unix) {
        allocate_from(&GENERATOR, || File::open(ENTROPY_SOURCE))
    } else {
        Err(IdError::Unsupported)
    }
}

/// Takes the next identifier from `cell`'s generator. If there is none yet, it opens a
/// source with `open` and reads a prefix first.
///
/// Several threads can find the cell empty at the same moment. Each then reads its own
/// prefix, but `get_or_init` stores exactly one of them (the first to arrive), and every
/// thread takes its identifier from that stored generator. The others' prefixes are
/// discarded unused.
///
/// A failure stores nothing, so a later call tries again.
fn allocate_from<R: Read>(
    cell: &OnceLock<Generator>,
    open: impl FnOnce() -> io::Result<R>,
) -> Result<String, IdError> {
    let generator = match cell.get() {
        Some(generator) => generator,
        None => {
            let mut source = open().map_err(|error| IdError::Entropy(error.to_string()))?;
            let fresh = Generator::from_source(&mut source)?;
            cell.get_or_init(|| fresh)
        }
    };
    generator.allocate()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::sync::atomic::AtomicUsize;
    use std::sync::{Arc, Condvar, Mutex, mpsc};
    use std::time::Duration;

    /// True if `id` is `<32 lower-case hex digits>-<lower-case hex counter>`.
    fn well_formed(id: &str) -> bool {
        let Some((prefix, counter)) = id.split_once('-') else {
            return false;
        };
        let lower_hex = |text: &str| {
            text.bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        };
        prefix.len() == 32
            && lower_hex(prefix)
            && !counter.is_empty()
            && lower_hex(counter)
            && (counter == "0" || !counter.starts_with('0'))
    }

    fn prefix_of(id: &str) -> &str {
        id.split_once('-').map_or(id, |(prefix, _)| prefix)
    }

    fn sample_bytes() -> [u8; PREFIX_BYTES] {
        std::array::from_fn(|i| u8::try_from(i * 17).unwrap_or(0))
    }

    /// A source that gives its bytes in the pieces it is told to, with an interruption
    /// (a signal arriving during the read) wherever a piece is `None`.
    struct Scripted {
        steps: Vec<Option<Vec<u8>>>,
        reads: usize,
    }

    impl Read for Scripted {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.reads += 1;
            if self.steps.is_empty() {
                return Ok(0);
            }
            match self.steps.remove(0) {
                None => Err(io::Error::from(io::ErrorKind::Interrupted)),
                Some(mut piece) => {
                    let n = piece.len().min(buf.len());
                    buf[..n].copy_from_slice(&piece[..n]);
                    if n < piece.len() {
                        self.steps.insert(0, Some(piece.split_off(n)));
                    }
                    Ok(n)
                }
            }
        }
    }

    /// A source that fails with a fixed error.
    struct Failing(io::ErrorKind);

    impl Read for Failing {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            Err(io::Error::from(self.0))
        }
    }

    #[test]
    fn an_identifier_is_32_hex_digits_a_hyphen_and_a_hex_counter() {
        let generator = Generator::new(sample_bytes(), 0);
        assert_eq!(
            generator.allocate(),
            Ok("00112233445566778899aabbccddeeff-0".to_owned())
        );
        assert_eq!(
            generator.allocate(),
            Ok("00112233445566778899aabbccddeeff-1".to_owned())
        );
        let later = Generator::new(sample_bytes(), 0x2a);
        assert_eq!(
            later.allocate(),
            Ok("00112233445566778899aabbccddeeff-2a".to_owned())
        );
        // The real process-wide generator.
        let id = new_id().unwrap();
        assert!(well_formed(&id), "{id}");
        for bad in [
            "",
            "-0",
            "0-0",
            "00112233445566778899AABBCCDDEEFF-0",
            "00112233445566778899aabbccddeeff-",
            "00112233445566778899aabbccddeeff-01",
        ] {
            assert!(!well_formed(bad), "{bad}");
        }
    }

    #[test]
    fn repeated_allocation_counts_up_without_repeats() {
        let generator = Generator::new(sample_bytes(), 0);
        let ids: Vec<String> = (0..1000).map(|_| generator.allocate().unwrap()).collect();
        let distinct: HashSet<&String> = ids.iter().collect();
        assert_eq!(distinct.len(), 1000);
        assert_eq!(ids[999], "00112233445566778899aabbccddeeff-3e7");

        // The process-wide generator: one prefix, all distinct. (Other tests in this binary
        // may take identifiers in between, so only the order and uniqueness are checked.)
        let ids: Vec<String> = (0..100).map(|_| new_id().unwrap()).collect();
        let prefixes: HashSet<&str> = ids.iter().filter_map(|id| id.split('-').next()).collect();
        assert_eq!(prefixes.len(), 1);
        let counters: Vec<u64> = ids
            .iter()
            .filter_map(|id| id.split_once('-'))
            .filter_map(|(_, counter)| u64::from_str_radix(counter, 16).ok())
            .collect();
        assert_eq!(counters.len(), 100);
        assert!(
            counters.windows(2).all(|pair| pair[0] < pair[1]),
            "{counters:?}"
        );
    }

    /// How long the competing initializers wait for one another inside their sources, and
    /// how long the test waits for each worker's result. Generous: on a working machine the
    /// rendezvous completes in well under a millisecond.
    const RENDEZVOUS_LIMIT: Duration = Duration::from_secs(10);

    /// Counts the initializers that have reached their source's first read.
    struct Rendezvous {
        arrived: Mutex<usize>,
        all_here: Condvar,
        expected: usize,
    }

    impl Rendezvous {
        /// Records this arrival, then waits (at most `RENDEZVOUS_LIMIT`) until every expected
        /// initializer has arrived. A timeout is an error, so the read fails, and the test
        /// fails rather than hangs.
        fn arrive_and_wait(&self) -> io::Result<()> {
            let mut arrived = self.arrived.lock().unwrap();
            *arrived += 1;
            self.all_here.notify_all();
            let (arrived, waited) = self
                .all_here
                .wait_timeout_while(arrived, RENDEZVOUS_LIMIT, |n| *n < self.expected)
                .unwrap();
            if waited.timed_out() {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    format!(
                        "only {} of {} initializers arrived",
                        *arrived, self.expected
                    ),
                ));
            }
            Ok(())
        }
    }

    /// A source that, before giving its bytes, waits until every competing initializer has
    /// reached its own source. A thread only opens a source after finding the cell empty, so
    /// once all have arrived, every one of them is known to be initializing at the same time.
    struct Gated {
        bytes: io::Cursor<Vec<u8>>,
        gate: Arc<Rendezvous>,
        waited: bool,
    }

    impl Read for Gated {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if !self.waited {
                self.waited = true;
                self.gate.arrive_and_wait()?;
            }
            self.bytes.read(buf)
        }
    }

    #[test]
    fn competing_initializers_publish_one_prefix_and_never_repeat_a_value() {
        const THREADS: usize = 8;
        const EACH: usize = 200;
        let cell: Arc<OnceLock<Generator>> = Arc::new(OnceLock::new());
        let opens = Arc::new(AtomicUsize::new(0));
        let gate = Arc::new(Rendezvous {
            arrived: Mutex::new(0),
            all_here: Condvar::new(),
            expected: THREADS,
        });
        // Each thread's source gives its own bytes, so each competitor has a distinct prefix.
        let candidate = |thread: usize| vec![u8::try_from(thread).unwrap(); PREFIX_BYTES];
        let (results, received) = mpsc::channel();
        let workers: Vec<_> = (0..THREADS)
            .map(|thread| {
                let (cell, opens, gate, results) =
                    (cell.clone(), opens.clone(), gate.clone(), results.clone());
                let bytes = candidate(thread);
                std::thread::spawn(move || {
                    let ids: Result<Vec<String>, IdError> = (0..EACH)
                        .map(|_| {
                            allocate_from(&cell, || {
                                opens.fetch_add(1, Ordering::Relaxed);
                                Ok(Gated {
                                    bytes: io::Cursor::new(bytes.clone()),
                                    gate: gate.clone(),
                                    waited: false,
                                })
                            })
                        })
                        .collect();
                    // The receiver may have given up already; the test has failed then.
                    let _ = results.send(ids);
                })
            })
            .collect();
        drop(results);
        let mut ids: Vec<String> = Vec::new();
        for _ in 0..THREADS {
            let batch = received
                .recv_timeout(RENDEZVOUS_LIMIT)
                .expect("a worker did not report within the limit");
            ids.extend(batch.expect("every competing initializer succeeds"));
        }
        // Every worker has sent its result, so each join only waits for a thread's return.
        for worker in workers {
            worker.join().unwrap();
        }

        // Every thread found the cell empty and initialized: the rendezvous could only
        // complete once all of them were reading. Later calls found the stored generator.
        assert_eq!(opens.load(Ordering::Relaxed), THREADS);
        assert_eq!(*gate.arrived.lock().unwrap(), THREADS);

        // One published prefix, one of the competitors', used by every successful caller.
        let published = cell
            .get()
            .expect("a generator was published")
            .prefix
            .clone();
        let candidates: HashSet<String> = (0..THREADS)
            .map(|thread| Generator::new(candidate(thread).try_into().unwrap(), 0).prefix)
            .collect();
        assert_eq!(candidates.len(), THREADS);
        assert!(candidates.contains(&published), "{published}");
        assert_eq!(ids.len(), THREADS * EACH);
        assert!(
            ids.iter().all(|id| prefix_of(id) == published),
            "every caller uses the one published prefix"
        );

        // Distinct counter values: exactly 0 .. THREADS * EACH - 1.
        let distinct: HashSet<&String> = ids.iter().collect();
        assert_eq!(
            distinct.len(),
            THREADS * EACH,
            "an identifier was handed out twice"
        );
        let mut counters: Vec<u64> = ids
            .iter()
            .filter_map(|id| id.split_once('-'))
            .filter_map(|(_, counter)| u64::from_str_radix(counter, 16).ok())
            .collect();
        counters.sort_unstable();
        let expected: Vec<u64> = (0..u64::try_from(THREADS * EACH).unwrap()).collect();
        assert_eq!(counters, expected);
    }

    #[test]
    fn an_exhausted_counter_refuses_and_never_wraps() {
        let generator = Generator::new(sample_bytes(), u64::MAX - 2);
        assert_eq!(
            generator.allocate(),
            Ok("00112233445566778899aabbccddeeff-fffffffffffffffd".to_owned())
        );
        assert_eq!(
            generator.allocate(),
            Ok("00112233445566778899aabbccddeeff-fffffffffffffffe".to_owned())
        );
        // u64::MAX itself is never handed out, and nothing after it: no "-0" again.
        for _ in 0..3 {
            assert_eq!(generator.allocate(), Err(IdError::Exhausted));
        }
        assert_eq!(generator.next.load(Ordering::Relaxed), u64::MAX);
        assert!(IdError::Exhausted.to_string().contains("used up"));
    }

    #[test]
    fn short_and_interrupted_reads_still_give_the_full_prefix() {
        let bytes = sample_bytes();
        let mut source = Scripted {
            steps: vec![
                None,
                Some(bytes[..1].to_vec()),
                None,
                None,
                Some(bytes[1..7].to_vec()),
                Some(bytes[7..8].to_vec()),
                None,
                Some(bytes[8..].to_vec()),
                Some(vec![0xff; 4]), // never read: the prefix is already complete
            ],
            reads: 0,
        };
        let generator = Generator::from_source(&mut source).unwrap();
        assert_eq!(generator.prefix, "00112233445566778899aabbccddeeff");
        assert_eq!(source.reads, 8);
        assert_eq!(source.steps, vec![Some(vec![0xff; 4])]);
    }

    #[test]
    fn a_source_that_ends_early_or_fails_gives_no_identifier_and_stores_nothing() {
        let cell = OnceLock::new();
        // Ends after 10 of the 16 bytes.
        let early = allocate_from(&cell, || {
            Ok(Scripted {
                steps: vec![Some(vec![1; 6]), None, Some(vec![2; 4])],
                reads: 0,
            })
        });
        assert!(matches!(early, Err(IdError::Entropy(_))), "{early:?}");
        assert!(cell.get().is_none());

        // A read error that is not an interruption.
        let failed = allocate_from(&cell, || Ok(Failing(io::ErrorKind::PermissionDenied)));
        assert!(matches!(failed, Err(IdError::Entropy(_))), "{failed:?}");
        assert!(cell.get().is_none());

        // The source cannot be opened.
        let unopened = allocate_from(&cell, || -> io::Result<Failing> {
            Err(io::Error::from(io::ErrorKind::NotFound))
        });
        let Err(error) = unopened else {
            panic!("expected a failure, got {unopened:?}");
        };
        assert!(
            error
                .to_string()
                .starts_with("no identifier could be made: cannot read /dev/urandom ("),
            "{error}"
        );
        assert!(cell.get().is_none());

        // Nothing was stored, so a later call with a working source succeeds.
        let id = allocate_from(&cell, || Ok(io::Cursor::new(sample_bytes().to_vec()))).unwrap();
        assert_eq!(id, "00112233445566778899aabbccddeeff-0");
    }

    #[test]
    fn two_prefixes_read_from_the_system_differ() {
        // Probabilistic: equal by chance with probability 2^-128.
        let read = || {
            let mut source = File::open(ENTROPY_SOURCE).unwrap();
            Generator::from_source(&mut source).unwrap().prefix
        };
        let (first, second) = (read(), read());
        assert_eq!(first.len(), 32);
        assert_ne!(first, second);
    }
}
