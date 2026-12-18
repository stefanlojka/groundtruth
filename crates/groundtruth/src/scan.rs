//! Sliding-window geometry and non-maximum suppression. No model involved, so all of it
//! is plain arithmetic that is easy to test.

use serde::{Deserialize, Serialize};

/// A square region of a scene, in pixels from the top-left corner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    pub x: u32,
    pub y: u32,
    pub size: u32,
}

/// A window the model scored at or above the threshold.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct Detection {
    /// What was found, for example `plane`.
    pub label: String,
    /// Left edge in pixels.
    pub x: u32,
    /// Top edge in pixels.
    pub y: u32,
    /// Side length in pixels.
    pub size: u32,
    /// Model probability, between 0 and 1.
    pub score: f32,
}

impl Detection {
    pub fn window(&self) -> Window {
        Window { x: self.x, y: self.y, size: self.size }
    }
}

/// Start positions of windows along one axis.
///
/// Windows start every `stride` pixels. If that leaves a strip at the far edge uncovered,
/// one extra window is placed flush against the edge, so objects near the border are
/// never skipped. Returns nothing when the axis is shorter than one window.
///
/// # Panics
///
/// Panics if `size` or `stride` is zero.
pub fn axis_origins(length: u32, size: u32, stride: u32) -> Vec<u32> {
    assert!(size > 0 && stride > 0, "size and stride must be positive");
    if length < size {
        return Vec::new();
    }
    let last = length - size;
    let mut origins: Vec<u32> = (0..=last).step_by(stride as usize).collect();
    if origins.last() != Some(&last) {
        origins.push(last);
    }
    origins
}

/// Every window of a `width` x `height` scene, row by row.
pub fn sliding_windows(width: u32, height: u32, size: u32, stride: u32) -> Vec<Window> {
    let xs = axis_origins(width, size, stride);
    let ys = axis_origins(height, size, stride);
    let mut windows = Vec::with_capacity(xs.len() * ys.len());
    for &y in &ys {
        for &x in &xs {
            windows.push(Window { x, y, size });
        }
    }
    windows
}

/// Intersection over union of two windows: 0 when they do not touch, 1 when identical.
pub fn iou(a: Window, b: Window) -> f32 {
    let overlap = |a0: u32, a_len: u32, b0: u32, b_len: u32| -> u64 {
        let start = a0.max(b0) as u64;
        let end = (a0 as u64 + a_len as u64).min(b0 as u64 + b_len as u64);
        end.saturating_sub(start)
    };
    let intersection = overlap(a.x, a.size, b.x, b.size) * overlap(a.y, a.size, b.y, b.size);
    let union = (a.size as u64).pow(2) + (b.size as u64).pow(2) - intersection;
    if union == 0 { 0.0 } else { intersection as f32 / union as f32 }
}

/// Greedy class-agnostic non-maximum suppression.
///
/// A sliding window fires several times on the same object, once for each window that
/// overlaps it. This keeps the highest-scoring window and drops every other window whose
/// overlap with an already kept one exceeds `iou_threshold`, regardless of `label`
/// (call it separately per class when combining multiple models). Any `NaN` scores sort
/// after finite scores so they never suppress valid detections. The result is sorted by
/// score, best first.
pub fn non_max_suppression(mut detections: Vec<Detection>, iou_threshold: f32) -> Vec<Detection> {
    use std::cmp::Ordering;

    detections.sort_by(|a, b| match (a.score.is_nan(), b.score.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => b.score.total_cmp(&a.score),
    });
    let mut kept: Vec<Detection> = Vec::new();
    for candidate in detections {
        let overlaps_kept =
            kept.iter().any(|k| iou(k.window(), candidate.window()) > iou_threshold);
        if !overlaps_kept {
            kept.push(candidate);
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(x: u32, y: u32, score: f32) -> Detection {
        Detection { label: "plane".into(), x, y, size: 20, score }
    }

    #[test]
    fn origins_step_by_stride() {
        assert_eq!(axis_origins(40, 20, 10), vec![0, 10, 20]);
    }

    #[test]
    fn origins_add_a_window_flush_with_the_edge() {
        // Stride 10 alone would stop at 20 and leave pixels 40..45 unseen.
        assert_eq!(axis_origins(45, 20, 10), vec![0, 10, 20, 25]);
    }

    #[test]
    fn origins_for_exact_fit_and_too_small() {
        assert_eq!(axis_origins(20, 20, 5), vec![0]);
        assert!(axis_origins(19, 20, 5).is_empty());
    }

    #[test]
    fn windows_cover_the_whole_scene() {
        let (width, height, size) = (53, 31, 20);
        let windows = sliding_windows(width, height, size, 7);
        let mut covered = vec![false; (width * height) as usize];
        for w in &windows {
            assert!(w.x + size <= width && w.y + size <= height);
            for y in w.y..w.y + size {
                for x in w.x..w.x + size {
                    covered[(y * width + x) as usize] = true;
                }
            }
        }
        assert!(covered.into_iter().all(|c| c));
    }

    #[test]
    fn iou_of_identical_disjoint_and_half_overlapping() {
        let a = Window { x: 0, y: 0, size: 20 };
        assert_eq!(iou(a, a), 1.0);
        assert_eq!(iou(a, Window { x: 20, y: 0, size: 20 }), 0.0);
        // Half of each window overlaps: 200 / (400 + 400 - 200).
        let half = iou(a, Window { x: 10, y: 0, size: 20 });
        assert!((half - 1.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn nms_keeps_the_best_of_each_cluster() {
        let kept = non_max_suppression(
            vec![det(0, 0, 0.7), det(5, 0, 0.9), det(2, 3, 0.8), det(100, 100, 0.6)],
            0.2,
        );
        assert_eq!(kept.len(), 2);
        assert_eq!((kept[0].x, kept[0].score), (5, 0.9));
        assert_eq!((kept[1].x, kept[1].score), (100, 0.6));
    }

    #[test]
    fn nms_with_threshold_one_keeps_everything() {
        let input = vec![det(0, 0, 0.7), det(0, 0, 0.9)];
        assert_eq!(non_max_suppression(input, 1.0).len(), 2);
    }

    #[test]
    fn nms_sorts_nan_after_finite_scores() {
        let kept = non_max_suppression(vec![det(0, 0, f32::NAN), det(0, 0, 0.8)], 0.2);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].score, 0.8);
    }
}
