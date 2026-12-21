//! A small hand-written "wait for all of these futures at once".
//!
//! Background, for a reader new to async Rust: a *future* is a task that can be asked
//! "are you done yet?" by calling `poll`. The answer is `Poll::Ready(value)` (done) or
//! `Poll::Pending` (not yet; I have noted how to wake you when something changes).
//! Nothing runs unless somebody polls it. `JoinAll` is the somebody: each time it is
//! polled, it polls every future that is still running.
//!
//! Why not `tokio::spawn`? A spawned task lives on its own, so dropping the handle
//! doesn't stop it. Here the futures live inside `JoinAll`, so dropping `JoinAll` (or
//! calling `finish`) drops them, and dropping a future stops it on the spot and closes
//! whatever it owns, such as a socket. That is how Ctrl-C closes every connection.

use std::future::{Future, poll_fn};
use std::pin::Pin;
use std::task::Poll;

pub struct JoinAll<F: Future> {
    /// The futures still running. A finished future's slot is set to `None`, which
    /// drops the future immediately (so its socket closes the moment it ends).
    /// `Pin<Box<F>>` keeps each future at a fixed place in memory, which `poll` needs.
    running: Vec<Option<Pin<Box<F>>>>,
    /// The answer of each future that has finished, at the same position as the future
    /// was given. Still `None` for a future that is running or was dropped unfinished.
    finished: Vec<Option<F::Output>>,
}

impl<F: Future> JoinAll<F> {
    pub fn new(futures: Vec<F>) -> Self {
        // One empty answer slot per future, so positions line up.
        let finished = futures.iter().map(|_| None).collect();
        let running = futures
            .into_iter()
            .map(|future| Some(Box::pin(future)))
            .collect();
        Self { running, finished }
    }

    /// Completes when every future has finished. Safe to drop and call again: all
    /// progress is kept in `self`, nothing is lost if this is dropped half-way.
    pub async fn wait(&mut self) {
        // `poll_fn` turns a closure into a future. Tokio (or a test) calls the closure
        // each time this future is polled; it must return `Ready` or `Pending`.
        poll_fn(|cx| {
            // `cx` carries the "waker": how a future tells the runtime "poll me again".
            // We pass it on unchanged to each child, so any child's progress wakes us.
            let mut all_done = true;
            // Walk the futures and their answer slots side by side.
            for (slot, answer) in self.running.iter_mut().zip(self.finished.iter_mut()) {
                // An empty slot is a future that already finished: skip it, never poll it
                // again (polling a finished future is a bug).
                let Some(future) = slot.as_mut() else {
                    continue;
                };
                match future.as_mut().poll(cx) {
                    Poll::Ready(output) => {
                        // Keep the answer in its original position...
                        *answer = Some(output);
                        // ...and drop the finished future right now, not at the end.
                        *slot = None;
                    }
                    // Not finished. It has registered the waker, so we will be polled
                    // again when it can make progress.
                    Poll::Pending => all_done = false,
                }
            }
            if all_done {
                Poll::Ready(())
            } else {
                // `Pending` means "not complete yet, wake me later". We only say it
                // when some child said it first, so a wake-up is guaranteed to come.
                Poll::Pending
            }
        })
        .await;
    }

    /// Drops every future that is still running (closing whatever it owns), then
    /// returns the answers: `Some` for futures that finished, `None` for the rest, in
    /// the order the futures were given.
    pub fn finish(mut self) -> Vec<Option<F::Output>> {
        self.running.clear();
        self.finished
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::rc::Rc;
    use std::task::{Context, Waker};

    /// A future the test controls by hand, with counters the test can read.
    struct Manual {
        value: u32,
        ready: Rc<Cell<bool>>,
        polls: Rc<Cell<u32>>,
        dropped: Rc<Cell<bool>>,
    }

    /// The test's handle on a `Manual`.
    struct Handle {
        ready: Rc<Cell<bool>>,
        polls: Rc<Cell<u32>>,
        dropped: Rc<Cell<bool>>,
    }

    fn manual(value: u32) -> (Manual, Handle) {
        let ready = Rc::new(Cell::new(false));
        let polls = Rc::new(Cell::new(0));
        let dropped = Rc::new(Cell::new(false));
        let future = Manual {
            value,
            ready: Rc::clone(&ready),
            polls: Rc::clone(&polls),
            dropped: Rc::clone(&dropped),
        };
        (
            future,
            Handle {
                ready,
                polls,
                dropped,
            },
        )
    }

    impl Future for Manual {
        type Output = u32;
        fn poll(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<u32> {
            self.polls.set(self.polls.get() + 1);
            if self.ready.get() {
                Poll::Ready(self.value)
            } else {
                Poll::Pending
            }
        }
    }

    impl Drop for Manual {
        fn drop(&mut self) {
            self.dropped.set(true);
        }
    }

    /// Polls once with a waker that does nothing: the tests poll by hand.
    fn poll_once<T>(future: &mut Pin<Box<impl Future<Output = T>>>) -> Poll<T> {
        future
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
    }

    #[test]
    fn answers_keep_input_order_when_futures_finish_out_of_order() {
        let (a, ha) = manual(10);
        let (b, hb) = manual(20);
        let (c, hc) = manual(30);
        let mut join = JoinAll::new(vec![a, b, c]);
        {
            let mut wait = Box::pin(join.wait());
            assert!(poll_once(&mut wait).is_pending());
            hc.ready.set(true); // the last one finishes first
            assert!(poll_once(&mut wait).is_pending());
            ha.ready.set(true);
            assert!(poll_once(&mut wait).is_pending());
            hb.ready.set(true); // the middle one finishes last
            assert!(poll_once(&mut wait).is_ready());
        }
        assert_eq!(join.finish(), [Some(10), Some(20), Some(30)]);
    }

    #[test]
    fn a_finished_future_is_dropped_immediately() {
        let (a, ha) = manual(1);
        let (b, hb) = manual(2);
        let mut join = JoinAll::new(vec![a, b]);
        let mut wait = Box::pin(join.wait());
        assert!(poll_once(&mut wait).is_pending());
        assert!(!ha.dropped.get() && !hb.dropped.get());
        ha.ready.set(true);
        // The join as a whole is still waiting for `b`, but `a` is already gone.
        assert!(poll_once(&mut wait).is_pending());
        assert!(ha.dropped.get(), "finished future was kept alive");
        assert!(!hb.dropped.get(), "running future was dropped too early");
    }

    #[test]
    fn only_running_futures_are_polled() {
        let (a, ha) = manual(1);
        let (b, hb) = manual(2);
        let mut join = JoinAll::new(vec![a, b]);
        let mut wait = Box::pin(join.wait());
        ha.ready.set(true);
        assert!(poll_once(&mut wait).is_pending()); // polls a (ready) and b (pending)
        assert_eq!((ha.polls.get(), hb.polls.get()), (1, 1));
        assert!(poll_once(&mut wait).is_pending());
        assert!(poll_once(&mut wait).is_pending());
        // `a` finished on the first poll and was never polled again.
        assert_eq!(ha.polls.get(), 1);
        assert_eq!(hb.polls.get(), 3);
    }

    #[test]
    fn finishing_early_drops_running_futures_and_keeps_finished_answers() {
        let (a, ha) = manual(1);
        let (b, hb) = manual(2);
        let (c, hc) = manual(3);
        let mut join = JoinAll::new(vec![a, b, c]);
        {
            let mut wait = Box::pin(join.wait());
            hb.ready.set(true);
            assert!(poll_once(&mut wait).is_pending());
        } // the wait is abandoned here, as when Ctrl-C wins a select
        assert!(!ha.dropped.get() && !hc.dropped.get());
        assert_eq!(join.finish(), [None, Some(2), None]);
        assert!(ha.dropped.get() && hc.dropped.get(), "running futures kept");
    }

    #[test]
    fn no_futures_is_already_done() {
        let mut join = JoinAll::<Manual>::new(Vec::new());
        let mut wait = Box::pin(join.wait());
        assert!(poll_once(&mut wait).is_ready());
    }
}
