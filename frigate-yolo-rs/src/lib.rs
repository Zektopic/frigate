//! YOLO post-processing for Frigate NVR.
//!
//! Replaces the pure-Python nested loops in `__post_process_multipart_yolo`
//! and `_nms` with Rust.  Exposes a flat C ABI for Python `ctypes`
//! (see `frigate/detectors/rust_yolo.py`).

// ── C ABI types ────────────────────────────────────────────────────

/// Maximum detections either post-processor will report. The caller's
/// `out_dets` buffer is exactly `MAX_DETECTIONS * 6` f32 wide, so this
/// is a hard bound on the write, not a tuning knob.
pub const MAX_DETECTIONS: usize = 20;
const DETECTION_STRIDE: usize = 6;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Detection {
    pub class_id: i32,
    pub score: f32,
    pub y1: f32,
    pub x1: f32,
    pub y2: f32,
    pub x2: f32,
}

// ── YOLO anchors / strides ─────────────────────────────────────────

const ANCHORS: [[(f32, f32); 3]; 3] = [
    [(12.0, 16.0), (19.0, 36.0), (40.0, 28.0)],
    [(36.0, 75.0), (76.0, 55.0), (72.0, 146.0)],
    [(142.0, 110.0), (192.0, 243.0), (459.0, 401.0)],
];

const STRIDES: [f32; 3] = [8.0, 16.0, 32.0];

// ── YOLO multipart grid decoding ───────────────────────────────────

/// Pixel-space box `(x1, y1, x2, y2)`.
type PixelBox = (f32, f32, f32, f32);

/// Detection candidates accumulated across output scales, before NMS.
#[derive(Default)]
struct Candidates {
    boxes: Vec<PixelBox>,
    scores: Vec<f32>,
    class_ids: Vec<i32>,
}

/// Decode one `(3 * 85, ny, nx)` YOLO output scale and append every cell
/// whose `objectness * best class score` reaches `score_thresh` to `out`.
///
/// `grid` is `(ny, nx)` and `frame` is the `(width, height)` boxes are
/// clipped to.
#[inline(always)]
fn decode_yolo_scale(
    output: &[f32],
    grid: (usize, usize),
    stride: f32,
    anchors: &[(f32, f32); 3],
    frame: (f32, f32),
    score_thresh: f32,
    out: &mut Candidates,
) {
    let (ny, nx) = grid;
    let (width, height) = frame;
    let cell_stride = ny * nx;
    let per_anchor_stride = 85 * cell_stride;

    for (a_idx, &(anchor_w, anchor_h)) in anchors.iter().enumerate() {
        let anchor_base = a_idx * per_anchor_stride;
        let obj_conf_base = anchor_base + 4 * cell_stride;

        for y in 0..ny {
            let row_offset = y * nx;

            for x in 0..nx {
                let cell_idx = row_offset + x;
                let obj_conf = output[obj_conf_base + cell_idx];

                // Skip 80-way class search if obj_conf alone cannot pass score_thresh
                if obj_conf < score_thresh {
                    continue;
                }

                let mut best_class: i32 = 0;
                let mut best_score: f32 = 0.0;
                for c in 0..80 {
                    let s = output[anchor_base + (5 + c) * cell_stride + cell_idx];
                    if s > best_score {
                        best_score = s;
                        best_class = c as i32;
                    }
                }

                let conf = best_score * obj_conf;
                // Reject NaN explicitly (e.g. 0 * inf, or a NaN
                // objectness from an fp16 overflow): `conf < t` alone keeps it.
                if conf.is_nan() || conf < score_thresh {
                    continue;
                }

                let dx = output[anchor_base + cell_idx];
                let dy = output[anchor_base + cell_stride + cell_idx];
                let dw = output[anchor_base + 2 * cell_stride + cell_idx];
                let dh = output[anchor_base + 3 * cell_stride + cell_idx];

                let bx = ((dx * 2.0 - 0.5) + x as f32) * stride;
                let by = ((dy * 2.0 - 0.5) + y as f32) * stride;
                let bw = (dw * 2.0).powi(2) * anchor_w;
                let bh = (dh * 2.0).powi(2) * anchor_h;

                let x1 = (bx - bw / 2.0).max(0.0);
                let y1 = (by - bh / 2.0).max(0.0);
                let x2 = (bx + bw / 2.0).min(width);
                let y2 = (by + bh / 2.0).min(height);

                if x2 <= x1 || y2 <= y1 {
                    continue;
                }

                out.boxes.push((x1, y1, x2, y2));
                out.scores.push(conf);
                out.class_ids.push(best_class);
            }
        }
    }
}

// ── Greedy NMS ─────────────────────────────────────────────────────

/// Descending score order that is a *total* order even with NaN.
///
/// `partial_cmp(..).unwrap_or(Equal)` is not a total order once a NaN is
/// present, and since Rust 1.81 `sort_unstable_by` may panic ("user-provided
/// comparison function does not correctly implement a total order") when it
/// detects that.  These crates are cdylibs with `panic = "abort"`, so a
/// single NaN score from a model aborted the whole detector process.  NaN is
/// mapped to -inf so it sorts last and never survives NMS ahead of a real box.
#[inline]
fn score_desc(a: f32, b: f32) -> std::cmp::Ordering {
    let key = |s: f32| if s.is_nan() { f32::NEG_INFINITY } else { s };
    key(b).total_cmp(&key(a))
}

fn greedy_nms(
    boxes: &[(f32, f32, f32, f32)],
    scores: &[f32],
    iou_threshold: f32,
    max_detections: usize,
) -> Vec<usize> {
    let n = boxes.len();
    if n == 0 {
        return Vec::new();
    }

    let mut indices: Vec<usize> = (0..n).collect();
    indices.sort_unstable_by(|&a, &b| score_desc(scores[a], scores[b]));

    let areas: Vec<f32> = boxes
        .iter()
        .map(|(x1, y1, x2, y2)| (x2 - x1) * (y2 - y1))
        .collect();

    let mut keep: Vec<usize> = Vec::with_capacity(max_detections);

    for &i in &indices {
        if keep.len() >= max_detections {
            break;
        }
        let mut suppressed = false;
        for &j in &keep {
            if box_iou(&boxes[i], &boxes[j], areas[i], areas[j]) > iou_threshold {
                suppressed = true;
                break;
            }
        }
        if !suppressed {
            keep.push(i);
        }
    }
    keep
}

#[inline]
fn box_iou(a: &(f32, f32, f32, f32), b: &(f32, f32, f32, f32), area_a: f32, area_b: f32) -> f32 {
    let xx1 = a.0.max(b.0);
    let yy1 = a.1.max(b.1);
    let xx2 = a.2.min(b.2);
    let yy2 = a.3.min(b.3);
    let w = (xx2 - xx1).max(0.0);
    let h = (yy2 - yy1).max(0.0);
    let inter = w * h;
    let denom = area_a + area_b - inter;
    if denom <= 0.0 {
        0.0
    } else {
        inter / denom
    }
}

// ── Public C ABI ───────────────────────────────────────────────────

/// Decode the three YOLO (v3/v4/v5-style, 3 anchors × 85 channels) output
/// scales, run class-agnostic greedy NMS and write up to `max_dets`
/// detections with coordinates normalized by `width` / `height`.
///
/// Returns the number of detections written.
///
/// # Safety
/// * `ny_nx` must be valid for reads of 6 `u32`s: `(ny, nx)` per scale.
/// * `outputs` must be valid for reads of 3 pointers.  Each must be null
///   (the scale is skipped) or valid for reads of `ny * nx * 3 * 85` `f32`s,
///   using that scale's `(ny, nx)`.
/// * `out_dets` must be valid for writes of `max_dets` [`Detection`]s.
///
/// A null `outputs`, `ny_nx` or `out_dets`, or `max_dets == 0`, returns 0.
#[no_mangle]
pub unsafe extern "C" fn yolo_post_process(
    outputs: *const *const f32,
    ny_nx: *const u32,
    width: f32,
    height: f32,
    score_thresh: f32,
    iou_thresh: f32,
    out_dets: *mut Detection,
    max_dets: u32,
) -> u32 {
    if outputs.is_null() || ny_nx.is_null() || out_dets.is_null() || max_dets == 0 {
        return 0;
    }

    let dims = std::slice::from_raw_parts(ny_nx, 6);
    let mut candidates = Candidates::default();

    for scale in 0..3 {
        let ny = dims[scale * 2] as usize;
        let nx = dims[scale * 2 + 1] as usize;
        let len = ny * nx * 3 * 85;
        let scale_ptr = *outputs.add(scale);
        // A zero-sized or absent scale is skipped rather than turned
        // into a zero-length slice from a possibly-null pointer.
        if scale_ptr.is_null() || len == 0 {
            continue;
        }
        let output = std::slice::from_raw_parts(scale_ptr, len);

        decode_yolo_scale(
            output,
            (ny, nx),
            STRIDES[scale],
            &ANCHORS[scale],
            (width, height),
            score_thresh,
            &mut candidates,
        );
    }

    let Candidates {
        boxes: all_boxes,
        scores: all_scores,
        class_ids: all_class_ids,
    } = candidates;
    let keep = greedy_nms(&all_boxes, &all_scores, iou_thresh, max_dets as usize);
    let n = keep.len().min(max_dets as usize);
    let out = std::slice::from_raw_parts_mut(out_dets, n);
    for (i, &idx) in keep.iter().take(n).enumerate() {
        let (x1, y1, x2, y2) = all_boxes[idx];
        out[i] = Detection {
            class_id: all_class_ids[idx],
            score: all_scores[idx],
            y1: y1 / height,
            x1: x1 / width,
            y2: y2 / height,
            x2: x2 / width,
        };
    }
    n as u32
}

/// Greedy NMS over `n` boxes; writes the kept indices, best score first.
///
/// Returns the number of indices written (at most `max_indices`).  Boxes
/// with a NaN score are never kept.
///
/// # Safety
/// * `boxes` must be valid for reads of `n * 4` `f32`s (`x1, y1, x2, y2`).
/// * `scores` must be valid for reads of `n` `f32`s.
/// * `out_indices` must be valid for writes of `max_indices` `u32`s.
///
/// Null pointers, `n == 0` or `max_indices == 0` return 0.
#[no_mangle]
pub unsafe extern "C" fn nms_boxes(
    boxes: *const f32,
    scores: *const f32,
    n: u32,
    iou_threshold: f32,
    out_indices: *mut u32,
    max_indices: u32,
) -> u32 {
    let n = n as usize;
    let max_indices = max_indices as usize;

    // Reject the degenerate cases before forming any slice: a null
    // pointer or a zero length would otherwise be handed straight to
    // from_raw_parts, which is UB.
    if boxes.is_null() || scores.is_null() || out_indices.is_null() || n == 0 || max_indices == 0 {
        return 0;
    }

    let b = std::slice::from_raw_parts(boxes, n * 4);
    let s = std::slice::from_raw_parts(scores, n);
    let boxes_vec: Vec<(f32, f32, f32, f32)> = (0..n)
        .map(|i| (b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]))
        .collect();
    let keep: Vec<usize> = greedy_nms(&boxes_vec, s, iou_threshold, max_indices)
        .into_iter()
        .filter(|&i| !s[i].is_nan())
        .collect();
    // Clamp to the caller's buffer rather than trusting greedy_nms to
    // have honoured max_indices — the write must be bounded by the
    // capacity we were actually given.
    let written = keep.len().min(max_indices);
    let out = std::slice::from_raw_parts_mut(out_indices, written);
    for (i, &idx) in keep.iter().take(written).enumerate() {
        out[i] = idx as u32;
    }
    // Report what was written, not what was kept — the caller reads
    // this many entries out of the buffer.
    written as u32
}

// ── YOLO26 decoded-output post-processing ──────────────────────────

/// Post-process YOLO26 decoded output: bbox conversion + NMS.
/// Input: raw (84, N) f32 — rows 0-3 are cx,cy,w,h, rows 4-83 are class scores.
/// Output: (20, 6) f32 in Frigate format [class_id, score, x1, y1, x2, y2].
///
/// # Safety
/// * `out_dets` must be null (nothing is done) or valid for writes of
///   `MAX_DETECTIONS * 6` (= 120) `f32`s; it is always zeroed first.
/// * `raw` must be null or valid for reads of `n * 84` `f32`s.
#[no_mangle]
pub unsafe extern "C" fn yolo26_post_process(
    raw: *const f32,
    n: u32,
    model_size: f32,
    frame_w: f32,
    frame_h: f32,
    score_thresh: f32,
    nms_thresh: f32,
    out_dets: *mut f32, // (20, 6) pre-allocated
) {
    let n = n as usize;

    // Nothing can be reported without an output buffer.
    if out_dets.is_null() {
        return;
    }
    let out = std::slice::from_raw_parts_mut(out_dets, MAX_DETECTIONS * DETECTION_STRIDE);

    // Zero output first, so every early return below leaves the caller
    // with a well-defined "no detections" result.
    for v in out.iter_mut() {
        *v = 0.0;
    }

    // Form the input slice only once we know it is non-null and
    // non-empty — from_raw_parts on a null pointer is UB even for a
    // zero length.
    if raw.is_null() || n == 0 {
        return;
    }
    let raw = std::slice::from_raw_parts(raw, n * 84);

    // Step 1: Convert cx,cy,w,h → x1,y1,x2,y2 + find best class
    let mut boxes: Vec<(f32, f32, f32, f32)> = Vec::with_capacity(n);
    let mut best_scores: Vec<f32> = Vec::with_capacity(n);
    let mut class_ids: Vec<i32> = Vec::with_capacity(n);

    for i in 0..n {
        let base = i * 84;
        let cx = raw[base];
        let cy = raw[base + 1];
        let bw = raw[base + 2];
        let bh = raw[base + 3];

        let x1 = (cx - bw / 2.0).max(0.0);
        let y1 = (cy - bh / 2.0).max(0.0);
        let x2 = (cx + bw / 2.0).min(model_size);
        let y2 = (cy + bh / 2.0).min(model_size);

        if x2 <= x1 || y2 <= y1 {
            continue;
        }

        // Find best class score
        let mut best_class: i32 = 0;
        let mut best_score: f32 = 0.0;
        for c in 0..80 {
            let s = raw[base + 4 + c];
            if s > best_score {
                best_score = s;
                best_class = c as i32;
            }
        }

        if best_score < score_thresh {
            continue;
        }

        boxes.push((x1, y1, x2, y2));
        best_scores.push(best_score);
        class_ids.push(best_class);
    }

    if boxes.is_empty() {
        return;
    }

    // Step 2: NMS (greedy, same algorithm as Python worker)
    let areas: Vec<f32> = boxes
        .iter()
        .map(|(x1, y1, x2, y2)| (x2 - x1) * (y2 - y1))
        .collect();
    let mut order: Vec<usize> = (0..boxes.len()).collect();
    order.sort_unstable_by(|&a, &b| score_desc(best_scores[a], best_scores[b]));

    let mut keep: Vec<usize> = Vec::with_capacity(20);
    let sx = frame_w / model_size;
    let sy = frame_h / model_size;

    for &i in &order {
        if keep.len() >= 20 {
            break;
        }
        let mut suppressed = false;
        for &j in &keep {
            let (ax1, ay1, ax2, ay2) = boxes[i];
            let (bx1, by1, bx2, by2) = boxes[j];
            let xx1 = ax1.max(bx1);
            let yy1 = ay1.max(by1);
            let xx2 = ax2.min(bx2);
            let yy2 = ay2.min(by2);
            let w = (xx2 - xx1).max(0.0);
            let h = (yy2 - yy1).max(0.0);
            let inter = w * h;
            let iou = inter / (areas[i] + areas[j] - inter);
            if iou > nms_thresh {
                suppressed = true;
                break;
            }
        }
        if !suppressed {
            keep.push(i);
        }
    }

    for (k, &idx) in keep.iter().take(MAX_DETECTIONS).enumerate() {
        let (x1, y1, x2, y2) = boxes[idx];
        let o = k * DETECTION_STRIDE;
        out[o] = class_ids[idx] as f32;
        out[o + 1] = best_scores[idx];
        out[o + 2] = y1 * sy;
        out[o + 3] = x1 * sx;
        out[o + 4] = y2 * sy;
        out[o + 5] = x2 * sx;
    }
}

// ── Tests ──────────────────────────────────────────────────────────

#[cfg(test)]
#[allow(clippy::erasing_op)] // index math documents tensor layout
mod tests {
    use super::*;

    /// Grid centres as get_anchor_free_grid_points builds them.
    fn grid_points(model_size: usize) -> Vec<f32> {
        let mut pts = Vec::new();
        for stride in [8usize, 16, 32] {
            let side = model_size / stride;
            for y in 0..side {
                for x in 0..side {
                    pts.push((x as f32 + 0.5) * stride as f32);
                    pts.push((y as f32 + 0.5) * stride as f32);
                }
            }
        }
        pts
    }

    #[test]
    fn anchor_strides_follow_the_grid_layout() {
        assert_eq!(anchor_stride(0, 640.0), 8.0);
        assert_eq!(anchor_stride(6399, 640.0), 8.0);
        assert_eq!(anchor_stride(6400, 640.0), 16.0);
        assert_eq!(anchor_stride(7999, 640.0), 16.0);
        assert_eq!(anchor_stride(8000, 640.0), 32.0);
        assert_eq!(anchor_stride(8399, 640.0), 32.0);
        // 320 input: 1600 + 400 + 100 cells
        assert_eq!(anchor_stride(1599, 320.0), 8.0);
        assert_eq!(anchor_stride(1600, 320.0), 16.0);
        assert_eq!(anchor_stride(2000, 320.0), 32.0);
    }

    #[test]
    fn anchor_free_boxes_are_scaled_by_stride() {
        // One confident anchor per stride, each with a DFL peak at bin 4 on
        // all four sides, i.e. a box 4 grid cells from the centre per side.
        let n = 8400;
        let mut raw = vec![-10.0f32; n * 144];
        let pts = grid_points(640);
        let cells = [
            (80 * 40 + 40, 0usize),
            (6400 + 40 * 20 + 20, 1),
            (8000 + 20 * 10 + 10, 2),
        ];
        for &(cell, class) in &cells {
            for side in 0..4 {
                raw[cell * 144 + side * 16 + 4] = 10.0;
            }
            raw[cell * 144 + 64 + class] = 5.0;
        }
        let mut out = vec![0.0f32; MAX_DETECTIONS * DETECTION_STRIDE];
        let written = unsafe {
            yolo_anchor_free_post_process(
                raw.as_ptr(),
                n as u32,
                pts.as_ptr(),
                640.0,
                640.0, // frame size = model size, so boxes stay in pixels
                640.0,
                0.4,
                0.45,
                out.as_mut_ptr(),
            )
        };
        assert_eq!(written, 3);
        for row in out.chunks(DETECTION_STRIDE).take(3) {
            let (class, ymin, xmin, ymax, xmax) = (row[0] as usize, row[2], row[3], row[4], row[5]);
            let (cell, _) = cells[class];
            let stride = [8.0f32, 16.0, 32.0][class];
            let (cx, cy) = (pts[cell * 2], pts[cell * 2 + 1]);
            let half = 4.0 * stride; // 32, 64 and 128 px
            for (got, want) in [
                (xmin, cx - half),
                (ymin, cy - half),
                (xmax, cx + half),
                (ymax, cy + half),
            ] {
                assert!(
                    (got - want).abs() < 1e-2,
                    "class {class}: got {got}, want {want}"
                );
            }
        }
    }

    #[test]
    fn test_nms_single() {
        let b = vec![(0.0, 0.0, 1.0, 1.0)];
        let s = vec![0.9];
        assert_eq!(greedy_nms(&b, &s, 0.5, 20), vec![0]);
    }

    #[test]
    fn test_nms_suppress_overlapping() {
        let b = vec![
            (0.0, 0.0, 1.0, 1.0),
            (0.1, 0.1, 1.1, 1.1),
            (5.0, 5.0, 6.0, 6.0),
        ];
        let s = vec![0.9, 0.8, 0.7];
        let keep = greedy_nms(&b, &s, 0.5, 20);
        assert_eq!(keep.len(), 2);
        assert!(keep.contains(&0));
        assert!(keep.contains(&2));
    }

    #[test]
    fn test_box_iou_quarter() {
        let a = (0.0, 0.0, 2.0, 2.0);
        let b = (1.0, 1.0, 3.0, 3.0);
        let iou = box_iou(&a, &b, 4.0, 4.0);
        assert!((iou - 1.0 / 7.0).abs() < 0.01);
    }

    #[test]
    fn test_decode_basic() {
        let ny = 10;
        let nx = 10;
        let cell_stride = ny * nx;
        let mut output = vec![0.0f32; 3 * 85 * cell_stride];
        let cell_idx = 5 * nx + 5;
        // channel-major layout: channel c of this cell is at c * cell_stride
        let channels = [0.0, 0.0, 0.5, 0.5, 0.9, 1.0]; // dx, dy, dw, dh, obj, class 0
        for (c, &v) in channels.iter().enumerate() {
            output[c * cell_stride + cell_idx] = v;
        }

        let mut found = Candidates::default();
        decode_yolo_scale(
            &output,
            (ny, nx),
            8.0,
            &ANCHORS[0],
            (640.0, 640.0),
            0.1,
            &mut found,
        );
        assert!(!found.boxes.is_empty());
        assert!(found.scores[0] > 0.5);
        assert_eq!(found.class_ids[0], 0);
    }
}

// ── YOLOv8/YOLO11 anchor-free post-process ─────────────────────────
// Replaces the numpy _process() function in the ONNX plugin worker.

const DFL_BINS: [f32; 16] = [
    0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
];

/// Stride of anchor `idx` for a square `model_size` input, in the order
/// `get_anchor_free_grid_points` (frigate/detectors/rust_yolo.py) lays the
/// grid out: every stride-8 cell, then every stride-16 cell, then stride 32.
fn anchor_stride(idx: usize, model_size: f32) -> f32 {
    let ms = model_size as usize;
    let mut end = 0;
    for stride in [8usize, 16, 32] {
        let side = ms / stride;
        end += side * side;
        if idx < end {
            return stride as f32;
        }
    }
    32.0
}

/// YOLOv8/YOLO11 anchor-free post-process: sigmoid + DFL + grid decode + NMS.
/// `raw` has shape (N, 144) where 144 = 64(reg) + 80(cls).
/// `all_pts` is concatenated grid points for all 3 scales, in model pixels.
/// DFL distances are in grid cells, so they are scaled by each anchor's
/// stride (see [`anchor_stride`]) to get pixels.
///
/// Returns the number of detections written.
///
/// # Safety
/// * `out_dets` must be null (returns 0) or valid for writes of
///   `MAX_DETECTIONS * 6` (= 120) `f32`s; it is always zeroed first.
/// * `raw` must be null or valid for reads of `n_total * 144` `f32`s.
/// * `all_pts` must be null or valid for reads of `n_total * 2` `f32`s.
#[no_mangle]
pub unsafe extern "C" fn yolo_anchor_free_post_process(
    raw: *const f32,
    n_total: u32,
    all_pts: *const f32, // (n_total, 2) pre-computed grid points
    model_size: f32,
    frame_w: f32,
    frame_h: f32,
    score_thresh: f32,
    nms_thresh: f32,
    out_dets: *mut f32, // (20, 6)
) -> u32 {
    let n = n_total as usize;

    if out_dets.is_null() {
        return 0;
    }
    let out = std::slice::from_raw_parts_mut(out_dets, MAX_DETECTIONS * DETECTION_STRIDE);
    for v in out.iter_mut() {
        *v = 0.0;
    }

    // Guard before slicing: from_raw_parts on a null pointer is UB
    // even at zero length.
    if raw.is_null() || all_pts.is_null() || n == 0 {
        return 0;
    }
    let raw = std::slice::from_raw_parts(raw, n * 144);
    let pts = std::slice::from_raw_parts(all_pts, n * 2);

    // Step 1: sigmoid on class logits + argmax
    let mut candidates: Vec<usize> = Vec::with_capacity(512);
    let mut cand_scores: Vec<f32> = Vec::with_capacity(512);
    let mut cand_classes: Vec<i32> = Vec::with_capacity(512);

    for i in 0..n {
        let base = i * 144;
        // class logits at offset 64..144 (80 classes)
        let mut best_c: i32 = 0;
        let mut best_s: f32 = 0.0;
        for c in 0..80 {
            let logit = raw[base + 64 + c];
            // sigmoid
            let s = if logit < -20.0 {
                0.0
            } else if logit > 20.0 {
                1.0
            } else {
                1.0 / (1.0 + (-logit).exp())
            };
            if s > best_s {
                best_s = s;
                best_c = c as i32;
            }
        }
        if best_s >= score_thresh {
            candidates.push(i);
            cand_scores.push(best_s);
            cand_classes.push(best_c);
        }
    }

    if candidates.is_empty() {
        return 0;
    }

    // Step 2: DFL decode for candidates only
    let mut boxes: Vec<(f32, f32, f32, f32)> = Vec::with_capacity(candidates.len());
    let mut final_scores: Vec<f32> = Vec::with_capacity(candidates.len());
    let mut final_classes: Vec<i32> = Vec::with_capacity(candidates.len());

    for (k, &idx) in candidates.iter().enumerate() {
        let base = idx * 144;
        // DFL: reg[0..64] → 4 values via softmax over 16 bins
        let mut dist = [0.0f32; 4];
        for (d, side) in dist.iter_mut().enumerate() {
            let bins = &raw[base + d * 16..base + (d + 1) * 16];
            let max_val = bins[1..].iter().fold(bins[0], |m, &v| m.max(v));
            let mut sum = 0.0f32;
            let mut exp_vals = [0.0f32; 16];
            for (slot, &v) in exp_vals.iter_mut().zip(bins) {
                let e = (v - max_val).exp();
                *slot = e;
                sum += e;
            }
            for (&e, &bin) in exp_vals.iter().zip(DFL_BINS.iter()) {
                *side += (e / sum) * bin;
            }
        }

        let px = pts[idx * 2];
        let py = pts[idx * 2 + 1];
        let stride = anchor_stride(idx, model_size);
        let x1 = (px - dist[0] * stride).max(0.0).min(model_size);
        let y1 = (py - dist[1] * stride).max(0.0).min(model_size);
        let x2 = (px + dist[2] * stride).max(0.0).min(model_size);
        let y2 = (py + dist[3] * stride).max(0.0).min(model_size);

        if x2 <= x1 || y2 <= y1 {
            continue;
        }

        boxes.push((x1, y1, x2, y2));
        final_scores.push(cand_scores[k]);
        final_classes.push(cand_classes[k]);
    }

    if boxes.is_empty() {
        return 0;
    }

    // Step 3: NMS
    let n_boxes = boxes.len();
    let areas: Vec<f32> = boxes
        .iter()
        .map(|(x1, y1, x2, y2)| (x2 - x1) * (y2 - y1))
        .collect();
    let mut order: Vec<usize> = (0..n_boxes).collect();
    order.sort_unstable_by(|&a, &b| score_desc(final_scores[a], final_scores[b]));

    // Top-K (max 1000)
    let order = if order.len() > 1000 {
        order[..1000].to_vec()
    } else {
        order
    };

    let mut keep: Vec<usize> = Vec::with_capacity(20);
    let sx = frame_w / model_size;
    let sy = frame_h / model_size;

    for &i in &order {
        if keep.len() >= 20 {
            break;
        }
        let sup = keep.iter().any(|&j| {
            let (ax1, ay1, ax2, ay2) = boxes[i];
            let (bx1, by1, bx2, by2) = boxes[j];
            let xx1 = ax1.max(bx1);
            let yy1 = ay1.max(by1);
            let xx2 = ax2.min(bx2);
            let yy2 = ay2.min(by2);
            let w = (xx2 - xx1).max(0.0);
            let h = (yy2 - yy1).max(0.0);
            (w * h) / (areas[i] + areas[j] - w * h) > nms_thresh
        });
        if !sup {
            keep.push(i);
        }
    }

    let written = keep.len().min(MAX_DETECTIONS);
    for (k, &idx) in keep.iter().take(written).enumerate() {
        let (x1, y1, x2, y2) = boxes[idx];
        let o = k * DETECTION_STRIDE;
        out[o] = final_classes[idx] as f32;
        out[o + 1] = final_scores[idx];
        out[o + 2] = y1 * sy;
        out[o + 3] = x1 * sx;
        out[o + 4] = y2 * sy;
        out[o + 5] = x2 * sx;
    }
    // Report what was written, not what was kept.
    written as u32
}

// ═══════════════════════════════════════════════════════════════════
//  FFI boundary guards — see the note in frigate-motion-rs.
// ═══════════════════════════════════════════════════════════════════
#[cfg(test)]
#[allow(clippy::erasing_op)] // index math documents tensor layout
mod ffi_guard_tests {
    use super::*;

    #[test]
    fn yolo26_rejects_null_input_and_still_zeroes_output() {
        let mut out = vec![9.9f32; 20 * 6];
        unsafe {
            yolo26_post_process(
                std::ptr::null(),
                100,
                640.0,
                1.0,
                1.0,
                0.4,
                0.5,
                out.as_mut_ptr(),
            )
        };
        assert!(
            out.iter().all(|&v| v == 0.0),
            "guard path must zero the output"
        );
    }

    #[test]
    fn yolo26_rejects_null_output() {
        let raw = vec![0f32; 84];
        // Must not fault.
        unsafe {
            yolo26_post_process(
                raw.as_ptr(),
                1,
                640.0,
                1.0,
                1.0,
                0.4,
                0.5,
                std::ptr::null_mut(),
            )
        };
    }

    #[test]
    fn yolo26_zero_detections_zeroes_output() {
        let raw = vec![0f32; 84];
        let mut out = vec![9.9f32; 20 * 6];
        unsafe {
            yolo26_post_process(raw.as_ptr(), 0, 640.0, 1.0, 1.0, 0.4, 0.5, out.as_mut_ptr())
        };
        assert!(out.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn nms_boxes_rejects_null_and_zero() {
        let mut out = vec![0u32; 8];
        assert_eq!(
            unsafe {
                nms_boxes(
                    std::ptr::null(),
                    std::ptr::null(),
                    4,
                    0.5,
                    out.as_mut_ptr(),
                    8,
                )
            },
            0
        );
        let boxes = [0f32; 16];
        let scores = [0.9f32; 4];
        assert_eq!(
            unsafe { nms_boxes(boxes.as_ptr(), scores.as_ptr(), 0, 0.5, out.as_mut_ptr(), 8) },
            0
        );
        assert_eq!(
            unsafe {
                nms_boxes(
                    boxes.as_ptr(),
                    scores.as_ptr(),
                    4,
                    0.5,
                    std::ptr::null_mut(),
                    8,
                )
            },
            0
        );
    }

    /// `nms_boxes` takes corner boxes `(x1, y1, x2, y2)`.  Upstream Frigate
    /// #23876 fixed Python callers that passed corner boxes to
    /// `cv2.dnn.NMSBoxes`, which reads them as `(x, y, w, h)`: every box
    /// grows toward the bottom-right by its distance from the origin, so
    /// separate objects far from (0, 0) overlap and suppress each other.
    /// This pins the Rust NMS (the fork's first choice before that cv2
    /// fallback) to corner semantics.
    #[test]
    fn nms_boxes_keeps_separate_boxes_far_from_origin() {
        #[rustfmt::skip]
        let boxes = [
            600.0f32, 400.0, 650.0, 450.0, // A
            660.0, 400.0, 710.0, 450.0,    // B: 10 px right of A, no overlap
            602.0, 402.0, 652.0, 452.0,    // C: near-duplicate of A (IoU ~0.85)
        ];
        let scores = [0.9f32, 0.8, 0.7];
        let mut out = vec![u32::MAX; 3];
        let kept =
            unsafe { nms_boxes(boxes.as_ptr(), scores.as_ptr(), 3, 0.4, out.as_mut_ptr(), 3) };
        assert_eq!(&out[..kept as usize], &[0, 1], "A and B kept, C suppressed");

        // Read as (x, y, w, h), A and B would be 650x450 and 710x450 boxes
        // with IoU ~0.77, so B would be dropped.
        let as_xywh = |b: &[f32]| (b[0], b[1], b[0] + b[2], b[1] + b[3]);
        let (a, b) = (as_xywh(&boxes[0..4]), as_xywh(&boxes[4..8]));
        let area = |r: &(f32, f32, f32, f32)| (r.2 - r.0) * (r.3 - r.1);
        assert!(box_iou(&a, &b, area(&a), area(&b)) > 0.4);
    }

    /// A NaN score must not abort the process.  Before `score_desc` this
    /// panicked inside sort_unstable_by for ~60% of seeds at n >= 21.
    #[test]
    fn nms_boxes_survives_nan_scores() {
        let mut state = 0x1234_5678_u64;
        let mut rnd = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 40) as f32 / (1u64 << 24) as f32
        };
        for n in [21usize, 25, 32, 33, 50, 64, 100, 1000] {
            for _ in 0..40 {
                let mut boxes = Vec::with_capacity(n * 4);
                let mut scores = Vec::with_capacity(n);
                for _ in 0..n {
                    let x = rnd() * 600.0;
                    let y = rnd() * 600.0;
                    boxes.extend_from_slice(&[x, y, x + 10.0, y + 10.0]);
                    scores.push(if rnd() < 0.3 { f32::NAN } else { rnd() });
                }
                let mut out = vec![u32::MAX; 100];
                let k = unsafe {
                    nms_boxes(
                        boxes.as_ptr(),
                        scores.as_ptr(),
                        n as u32,
                        0.5,
                        out.as_mut_ptr(),
                        100,
                    )
                };
                for &idx in &out[..k as usize] {
                    assert!(!scores[idx as usize].is_nan(), "NaN-scored box was kept");
                }
            }
        }
    }

    /// The write must be bounded by the caller's capacity, and the
    /// returned count must match what was actually written.
    #[test]
    fn nms_boxes_never_writes_past_max_indices() {
        // Four boxes far apart, so NMS keeps all of them...
        let boxes: Vec<f32> = vec![
            0.0, 0.0, 10.0, 10.0, 100.0, 100.0, 110.0, 110.0, 200.0, 200.0, 210.0, 210.0, 300.0,
            300.0, 310.0, 310.0,
        ];
        let scores = [0.9f32, 0.8, 0.7, 0.6];
        // ...but the caller only offers room for two.
        const CAP: usize = 2;
        let mut out = vec![u32::MAX; CAP + 4];
        let n = unsafe {
            nms_boxes(
                boxes.as_ptr(),
                scores.as_ptr(),
                4,
                0.5,
                out.as_mut_ptr(),
                CAP as u32,
            )
        };
        assert!(n as usize <= CAP, "returned {n}, capacity was {CAP}");
        for (i, &v) in out.iter().enumerate().skip(CAP) {
            assert_eq!(v, u32::MAX, "wrote past the caller's buffer at index {i}");
        }
    }

    #[test]
    fn multipart_yolo_full_3scale_post_process() {
        // Ported from test_rust_ffi_guards.py: three YOLOv5-style NCHW scales (80x80, 40x40, 20x20)
        // with one planted detection at scale 0, anchor 0, y=10, x=12, class=3.
        let mut s0 = vec![0.0f32; 255 * 80 * 80];
        let s1 = vec![0.0f32; 255 * 40 * 40];
        let s2 = vec![0.0f32; 255 * 20 * 20];
        let cell_stride = 80 * 80;
        let cell_idx = 10 * 80 + 12;
        for ch in 0..4 {
            s0[ch * cell_stride + cell_idx] = 0.5;
        }
        s0[4 * cell_stride + cell_idx] = 0.9; // obj_conf
        s0[(5 + 3) * cell_stride + cell_idx] = 0.95; // class 3

        let ptrs = [s0.as_ptr(), s1.as_ptr(), s2.as_ptr()];
        let dims = [80u32, 80, 40, 40, 20, 20];
        let mut out = vec![
            Detection {
                class_id: 0,
                score: 0.0,
                y1: 0.0,
                x1: 0.0,
                y2: 0.0,
                x2: 0.0
            };
            MAX_DETECTIONS
        ];
        let n = unsafe {
            yolo_post_process(
                ptrs.as_ptr(),
                dims.as_ptr(),
                640.0,
                640.0,
                0.4,
                0.4,
                out.as_mut_ptr(),
                MAX_DETECTIONS as u32,
            )
        };
        assert_eq!(n, 1);
        assert_eq!(out[0].class_id, 3);
        assert!((out[0].score - 0.9 * 0.95).abs() < 1e-5);
    }

    #[test]
    fn fuzz_yolo26_post_process_corrupted_tensors() {
        // Ported from test_fuzzing.py: random noise (8400x84) and NaN/Inf tensors
        let mut state = 0xCAFE_BABE_u64;
        let mut rnd = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 20.0 - 10.0
        };
        let raw_noise: Vec<f32> = (0..(8400 * 84)).map(|_| rnd()).collect();
        let mut out = vec![0.0f32; 20 * 6];
        unsafe {
            yolo26_post_process(
                raw_noise.as_ptr(),
                8400,
                640.0,
                1.0,
                1.0,
                0.5,
                0.5,
                out.as_mut_ptr(),
            );
        }

        let mut raw_corrupt = vec![0.0f32; 100 * 84];
        for i in 0..100 {
            raw_corrupt[i * 84] = f32::NAN;
            raw_corrupt[i * 84 + 1] = f32::INFINITY;
            raw_corrupt[i * 84 + 4] = 0.9;
        }
        unsafe {
            yolo26_post_process(
                raw_corrupt.as_ptr(),
                100,
                640.0,
                1.0,
                1.0,
                0.4,
                0.5,
                out.as_mut_ptr(),
            );
        }
        assert!(out.iter().all(|v| v.is_finite()));
    }
}
