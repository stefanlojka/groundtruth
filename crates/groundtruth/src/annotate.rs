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

fn draw_frame(image: &mut RgbImage, x: u32, y: u32, size: u32, color: Rgb<u8>, thickness: u32) {
    if size == 0 || thickness == 0 {
        return;
    }
    let box_right = x.saturating_add(size);
    let box_bottom = y.saturating_add(size);
    let right = box_right.min(image.width());
    let bottom = box_bottom.min(image.height());
    let thickness = thickness.min(size.div_ceil(2));
    for py in y..bottom {
        for px in x..right {
            let on_frame = px - x < thickness
                || py - y < thickness
                || box_right - px <= thickness
                || box_bottom - py <= thickness;
            if on_frame {
                image.put_pixel(px, py, color);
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
    fn handles_zero_thickness_and_out_of_bounds_boxes() {
        let mut image = RgbImage::new(6, 6);
        draw_detections(&mut image, &[det(1, 1, 4)], RED, 0);
        draw_detections(&mut image, &[det(10, 10, 4)], RED, 1);
        assert!(image.pixels().all(|p| *p == BLACK));
    }
}
