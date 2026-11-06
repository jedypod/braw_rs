//! Time spent in each stage of the frame decode, for the `bench` example
//! (feature `bench`).
//!
//! The decoder adds the time of each stage of every tile, across all
//! threads, to process-wide counters: with several threads the totals are
//! CPU time, not wall time. Read them with [`take`], which also resets
//! them. Without the feature the clock compiles to nothing.

#[cfg(feature = "bench")]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(feature = "bench")]
use std::time::{Duration, Instant};

/// A stage of the frame decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// Generating the coefficient noise.
    Noise,
    /// Entropy decoding and dequantisation of the coded coefficients,
    /// including the side codes.
    Entropy,
    /// The inverse transforms.
    Transform,
    /// Deblocking the edges inside each tile.
    TileDeblock,
    /// Deblocking the tile boundaries.
    FrameDeblock,
}

impl Stage {
    /// Every stage, in [`take`] order.
    pub const ALL: [Stage; 5] = [
        Stage::Noise,
        Stage::Entropy,
        Stage::Transform,
        Stage::TileDeblock,
        Stage::FrameDeblock,
    ];
}

#[cfg(feature = "bench")]
static NANOS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// The time accumulated per stage since the last call, in
/// [`Stage::ALL`] order, and reset the counters.
#[cfg(feature = "bench")]
pub fn take() -> [Duration; 5] {
    NANOS
        .each_ref()
        .map(|n| Duration::from_nanos(n.swap(0, Ordering::Relaxed)))
}

/// Measures consecutive stretches of one thread's work and adds them to
/// the stage counters when dropped.
pub(crate) struct Clock {
    #[cfg(feature = "bench")]
    last: Instant,
    #[cfg(feature = "bench")]
    nanos: [u64; 5],
}

impl Clock {
    /// A clock starting now.
    #[inline]
    pub(crate) fn start() -> Clock {
        Clock {
            #[cfg(feature = "bench")]
            last: Instant::now(),
            #[cfg(feature = "bench")]
            nanos: [0; 5],
        }
    }

    /// Charge the time since the previous lap (or the start) to `stage`.
    #[inline]
    pub(crate) fn lap(&mut self, stage: Stage) {
        #[cfg(feature = "bench")]
        {
            let now = Instant::now();
            self.nanos[stage as usize] += (now - self.last).as_nanos() as u64;
            self.last = now;
        }
        #[cfg(not(feature = "bench"))]
        let _ = stage;
    }
}

#[cfg(feature = "bench")]
impl Drop for Clock {
    fn drop(&mut self) {
        for (total, &n) in NANOS.iter().zip(&self.nanos) {
            total.fetch_add(n, Ordering::Relaxed);
        }
    }
}
