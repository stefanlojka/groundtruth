//! Drawing detections onto a scene.

use image::{Rgb, RgbImage};

use crate::scan::Detection;

/// Outline each detection with a square frame `thickness` pixels wide.
///
/// The frame is drawn inward from the window edge and clipped to the image.
pub fn draw_detections(
    image: &mut RgbImage,
    detections: &[Detection],
    color: Rgb<u8>,
    thickness: u32,
) {
    for detection in detections {
        draw_frame(image, detection.x, detection.y, detection.size, color, thickness);
    }
}

/// Outline each box, given as left, top, right and bottom in pixels, with a frame
/// `thickness` pixels wide, drawn inward from the box's edge and clipped to the image.
pub fn draw_boxes(
    image: &mut RgbImage,
    boxes: impl IntoIterator<Item = [f64; 4]>,
    color: Rgb<u8>,
    thickness: u32,
) {
    for edges in boxes {
        // `as` holds a float within what an `i64` can be.
        let [left, top, right, bottom] = edges.map(|edge| edge.round() as i64);
        draw_rectangle(image, [left, top, right, bottom], color, thickness);
    }
}

fn draw_frame(image: &mut RgbImage, x: u32, y: u32, size: u32, color: Rgb<u8>, thickness: u32) {
    let (left, top, size) = (i64::from(x), i64::from(y), i64::from(size));
    draw_rectangle(image, [left, top, left + size, top + size], color, thickness);
}

/// A frame just inside the box from `left`, `top` up to but not including `right`, `bottom`.
fn draw_rectangle(
    image: &mut RgbImage,
    [left, top, right, bottom]: [i64; 4],
    color: Rgb<u8>,
    thickness: u32,
) {
    if right <= left || bottom <= top || thickness == 0 {
        return;
    }
    let thickness = i64::from(thickness).min(((right - left).min(bottom - top) + 1) / 2);
    for py in top.max(0)..bottom.min(i64::from(image.height())) {
        for px in left.max(0)..right.min(i64::from(image.width())) {
            let on_frame = px - left < thickness
                || py - top < thickness
                || right - px <= thickness
                || bottom - py <= thickness;
            if on_frame {
                image.put_pixel(px as u32, py as u32, color);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RED: Rgb<u8> = Rgb([255, 0, 0]);
    const BLACK: Rgb<u8> = Rgb([0, 0, 0]);

    fn det(x: u32, y: u32, size: u32) -> Detection {
        Detection { label: "ship".into(), x, y, size, score: 1.0 }
    }

    #[test]
    fn draws_an_outline_and_leaves_the_inside_alone() {
        let mut image = RgbImage::new(10, 10);
        draw_detections(&mut image, &[det(2, 2, 5)], RED, 1);
        assert_eq!(*image.get_pixel(2, 2), RED); // corner
        assert_eq!(*image.get_pixel(6, 4), RED); // right edge
        assert_eq!(*image.get_pixel(4, 6), RED); // bottom edge
        assert_eq!(*image.get_pixel(4, 4), BLACK); // inside
        assert_eq!(*image.get_pixel(7, 7), BLACK); // outside
    }

    #[test]
    fn clips_frames_that_run_off_the_image_without_drawing_false_edges() {
        let mut image = RgbImage::new(6, 6);
        draw_detections(&mut image, &[det(4, 4, 5)], RED, 1);
        assert_eq!(*image.get_pixel(4, 4), RED); // top-left corner
        assert_eq!(*image.get_pixel(5, 4), RED); // top edge
        assert_eq!(*image.get_pixel(4, 5), RED); // left edge
        assert_eq!(*image.get_pixel(5, 5), BLACK); // interior of the clipped box
    }

    #[test]
    fn boxes_may_be_oblong_and_reach_past_any_edge() {
        let mut image = RgbImage::new(8, 6);
        draw_boxes(&mut image, [[1.4, 1.0, 6.6, 4.0], [-2.0, 3.0, 2.0, 9.0]], RED, 1);
        let drawn = |x, y| *image.get_pixel(x, y) == RED;
        // The first box covers columns 1 to 6 and rows 1 to 3.
        assert!(drawn(1, 1) && drawn(6, 1) && drawn(1, 3) && drawn(6, 3) && drawn(4, 1));
        assert!(!drawn(4, 2) && !drawn(7, 1) && !drawn(0, 1) && !drawn(4, 4));
        // The second is cut by the left and bottom edges, which get no frame of their own.
        assert!(drawn(0, 3) && drawn(1, 3) && drawn(1, 5));
        assert!(!drawn(0, 4) && !drawn(0, 5) && !drawn(2, 4));
        // An empty box and one outside the image change nothing.
        let before = image.clone();
        draw_boxes(&mut image, [[3.0, 3.0, 3.0, 5.0], [9.0, 9.0, 12.0, 12.0]], BLACK, 1);
        assert_eq!(image, before);
    }

    #[test]
    fn handles_zero_thickness_and_out_of_bounds_boxes() {
        let mut image = RgbImage::new(6, 6);
        draw_detections(&mut image, &[det(1, 1, 4)], RED, 0);
        draw_detections(&mut image, &[det(10, 10, 4)], RED, 1);
        assert!(image.pixels().all(|p| *p == BLACK));
    }
}
