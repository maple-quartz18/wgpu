//! Retire submissions in queue order without scheduling GPU waits on CPU feedback.
use super::{atomic, Arc, Condvar, Fence, MTLSharedEvent, Metal4QueueTimeline, Mutex};
use alloc::collections::VecDeque;

pub(super) type Metal4Completions = Arc<Mutex<VecDeque<Entry>>>;

#[derive(Debug)]
pub(super) struct Entry {
    remaining: Arc<atomic::AtomicUsize>,
    sync: Arc<(wgpu_sync::CondvarMutex<crate::FenceValue>, Condvar)>,
    value: crate::FenceValue,
    timeline: Arc<Fence>,
    sequence: u64,
}

#[derive(Clone)]
pub(super) struct Metal4Completion {
    pending: Metal4Completions,
    remaining: Arc<atomic::AtomicUsize>,
}

impl Metal4Completion {
    pub(super) fn register(
        queue: &Metal4QueueTimeline,
        fence: &Fence,
        value: crate::FenceValue,
        sequence: u64,
    ) -> Self {
        let remaining = Arc::new(atomic::AtomicUsize::new(1));
        queue.completions.lock().push_back(Entry {
            remaining: remaining.clone(),
            sync: fence.sync.clone(),
            value,
            timeline: queue.fence.clone(),
            sequence,
        });
        Self {
            pending: queue.completions.clone(),
            remaining,
        }
    }

    pub(super) fn ticket(&self) -> Feedback {
        self.remaining.fetch_add(1, atomic::Ordering::Relaxed);
        Feedback(self.clone())
    }

    pub(super) fn complete(&self) {
        if self.remaining.fetch_sub(1, atomic::Ordering::AcqRel) != 1 {
            return;
        }
        let mut pending = self.pending.lock();
        while pending
            .front()
            .is_some_and(|e| e.remaining.load(atomic::Ordering::Acquire) == 0)
        {
            let entry = pending.pop_front().unwrap();
            if let Some(event) = &entry.timeline.shared_event {
                event.setSignaledValue(entry.sequence);
            }
            let mut current = entry.sync.0.lock();
            *current = (*current).max(entry.value);
            drop(current);
            entry.sync.1.notify_all();
        }
    }
}

// A rejected submit drops the callback without invoking it.
pub(super) struct Feedback(Metal4Completion);
impl Drop for Feedback {
    fn drop(&mut self) {
        self.0.complete();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn later_progress_cannot_retire_before_earlier_feedback() {
        let pending = Metal4Completions::default();
        let fence = Arc::new(Fence {
            sync: Arc::new((wgpu_sync::CondvarMutex::new(0), Condvar::new())),
            shared_event: None,
            failed: Arc::new(atomic::AtomicBool::new(false)),
        });
        let register = |value| {
            let remaining = Arc::new(atomic::AtomicUsize::new(1));
            pending.lock().push_back(Entry {
                remaining: remaining.clone(),
                sync: fence.sync.clone(),
                value,
                timeline: fence.clone(),
                sequence: value,
            });
            Metal4Completion {
                pending: pending.clone(),
                remaining,
            }
        };
        let first = register(1);
        let last_feedback = first.ticket();
        let second = register(2);
        drop(second.ticket());
        second.complete();
        first.complete();
        assert_eq!(fence.get_latest(), 0);
        drop(last_feedback);
        assert_eq!(fence.get_latest(), 2);
        assert!(pending.lock().is_empty());
    }
}
