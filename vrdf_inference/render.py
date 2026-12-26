"""Annotated-video rendering: one renderer per mode, sharing the label and codec machinery.

Both renderers are always called. The annotated video is a required deliverable of both modes, so
neither has a "skip rendering" path, and both write a playable file even when there is nothing to
draw -- an empty annotated video is itself the diagnosis.
"""

import numpy as np
import torch
from torchvision.ops import nms

from util.box_ops import box_iou
from vrdf_inference.console import die, log, warn
from vrdf_inference.video import iter_decoded_frames

# One object can be the subject of one pair and the object of another, so every box shares a colour;
# relations are arrows in a second one. BGR.
BOX_COLOR = (255, 190, 60)
RELATION_COLOR = (60, 190, 255)


def put_label(image, text, origin, color, scale, thickness):
    import cv2

    (text_w, text_h), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
    )
    x, y = origin
    height, width = image.shape[:2]
    x = max(0, min(x, width - text_w - 2))
    y = max(text_h + 2, min(y, height - baseline - 2))
    cv2.rectangle(
        image,
        (x - 1, y - text_h - 2),
        (x + text_w + 1, y + baseline),
        (0, 0, 0),
        cv2.FILLED,
    )
    cv2.putText(
        image,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def label_style(source_h):
    """Text scale and thickness for a frame this tall.

    Legibility is about the drawn pixels, not the frame's nominal size: at 320x240 a fixed 0.4
    floor produced ~5px text, so the scale is anchored to the frame height instead.
    """
    return min(1.2, max(0.45, source_h / 400.0)), max(1, round(source_h / 320.0))


def draw_header(canvas, text, source_h, scale, thickness):
    """The one-line status strip along the bottom of every frame."""
    put_label(canvas, text, (8, source_h - 8), (255, 255, 255), scale * 0.9, thickness)


def open_writer(out_path, fps, size):
    """Open an mp4 writer, trying codecs until one works.

    OpenCV's available codecs vary by build and platform, so the first three that commonly encode
    mp4 are tried in order. Failing all three is fatal: the annotated video is a required
    deliverable, so there is nothing sensible to continue with.
    """
    import cv2

    out_path.parent.mkdir(parents=True, exist_ok=True)
    for codec in ("mp4v", "avc1", "H264"):
        writer = cv2.VideoWriter(
            str(out_path), cv2.VideoWriter_fourcc(*codec), fps, size
        )
        if writer.isOpened():
            log(f"writing {out_path} at {fps:.2f} fps ({codec})")
            return writer
        writer.release()
    die(
        f"could not open a VideoWriter for {out_path}; no working mp4 codec "
        f"(tried mp4v, avc1, H264)"
    )


def _fit_to_container(canvas, source_w, source_h, written):
    """Resize a frame the container disagrees about, warning once.

    The writer's frame size is fixed at open time, and decord's reported size can disagree with the
    decoded pixels (odd containers, rotation metadata). Resizing beats writing a skewed stream or
    having every frame silently dropped.
    """
    import cv2

    frame_h, frame_w = canvas.shape[:2]
    if (frame_w, frame_h) == (source_w, source_h):
        return canvas
    if written == 0:
        warn(
            f"decoded frames are {frame_w}x{frame_h} but the container reports "
            f"{source_w}x{source_h}; resizing to the reported size"
        )
    return cv2.resize(canvas, (source_w, source_h))


def unique_objects(detections, iou_thresh):
    """The distinct objects behind a frame's pairs, as ``(box, cls, score)``, strongest first.

    Pairs A->B, B->A and C->B are different relations, so ``--dedup_iou`` rightly keeps them all,
    but between them they carry several near-identical boxes for A and B. This is plain per-box NMS
    over every subject and object box. It ignores class, so an object labelled ``adult`` by one
    query and ``child`` by another is still a single box.
    """
    if not detections:
        return []
    objects = [
        (det[f"box_px_{side}"], det[f"{side}_cls"], det[f"{side}_score"])
        for det in detections
        for side in ("sub", "obj")
    ]
    boxes = torch.as_tensor(np.stack([o[0] for o in objects]), dtype=torch.float32)
    scores = torch.tensor([o[2] for o in objects], dtype=torch.float32)
    return [objects[i] for i in nms(boxes, scores, iou_thresh).tolist()]


def render_detections(video_path, out_path, per_frame, meta, args):
    """Annotate a detection-only run: one box per object, with its class and score.

    Boxes are the distinct objects from :func:`unique_objects`, not both boxes of every pair, which
    would redraw each object once per pair it takes part in. The pairs themselves are all in
    ``results.json``. Only the ``--max_labels_per_frame`` most confident objects are labelled.

    Frames are re-decoded rather than cached, so the annotated video costs one more sequential read
    of the input instead of a full-resolution frame cache.
    """
    import cv2

    names = args.obj_names
    source_w, source_h = meta["source_width"], meta["source_height"]
    scale, thickness = label_style(source_h)
    max_labels = max(1, args.max_labels_per_frame)

    writer = None
    written = 0
    for index, source_fid, frame_rgb in iter_decoded_frames(
        video_path, args.every_n_frames, args.max_frames, args.decode_chunk
    ):
        canvas = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        detections = per_frame[index] if index < len(per_frame) else []
        objects = unique_objects(detections, args.box_nms_iou)

        for rank, (box, cls, score) in enumerate(objects):
            x1, y1, x2, y2 = [round(float(v)) for v in box]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), BOX_COLOR, thickness)
            if rank < max_labels:
                label = f"{names[cls]} {score:.2f}"
                put_label(canvas, label, (x1, y1 - 4), BOX_COLOR, scale, thickness)

        header = (
            f"{meta['video_id']}  frame {index}/{meta['num_decoded_frames'] - 1} "
            f"(source {source_fid})  {len(objects)} object(s), {len(detections)} pair(s)"
        )
        draw_header(canvas, header, source_h, scale, thickness)
        canvas = _fit_to_container(canvas, source_w, source_h, written)

        if writer is None:
            fps = max(1.0, meta["fps"] / max(1, args.every_n_frames))
            writer = open_writer(out_path, fps, (source_w, source_h))
        writer.write(canvas)
        written += 1

    if writer is not None:
        writer.release()
    log(f"wrote {out_path} ({written} frames)")


def merge_relations(active, iou_thresh):
    """The distinct objects behind a frame's relations, and those relations between them.

    ``active`` is a list of ``(prediction, position)``. Returns ``(objects, relations)``: objects
    are ``(box, class name)`` after per-box NMS, relations are ``(subject index, object index,
    prediction)``, strongest first. Only the best relation per ordered object pair survives, and one
    whose two boxes merge into the same object is dropped.

    The class is a vote over what the Stage-1 detector called the object: Stage 2 classifies each
    relation separately, so its names for one object can disagree from relation to relation.
    """
    from vrdf_inference.tracklets import weighted_vote

    if not active:
        return [], []
    active = sorted(active, key=lambda item: -item[0]["score"])
    boxes, scores, classes = [], [], []
    for prediction, position in active:
        for side, key in (("subject", "sub_boxes"), ("object", "obj_boxes")):
            boxes.append(prediction[key][position])
            scores.append(prediction["score"])
            classes.append(prediction["detector_classes"][side])
    boxes = torch.tensor(boxes, dtype=torch.float32)
    kept = nms(boxes, torch.tensor(scores, dtype=torch.float32), iou_thresh)
    # NMS says which boxes survive, not which survivor each box merged into.
    owner = torch.nan_to_num(box_iou(boxes, boxes[kept])[0]).argmax(1).tolist()

    objects = []
    for index, box in enumerate(boxes[kept].tolist()):
        members = [i for i, o in enumerate(owner) if o == index]
        name = weighted_vote(
            [classes[i] for i in members], [scores[i] for i in members]
        )
        objects.append((box, name))

    relations = {}
    for row, (prediction, _) in enumerate(active):
        sub, obj = owner[2 * row], owner[2 * row + 1]
        if sub != obj:
            relations.setdefault((sub, obj), prediction)
    return objects, [(sub, obj, p) for (sub, obj), p in relations.items()]


def render_triplets(video_path, out_path, predictions, meta, args):
    """Draw each object once, and the strongest relations between them as labelled arrows.

    Frames are re-decoded rather than held in memory, so the annotated video costs one more
    sequential read of the input instead of a full-resolution frame cache.

    Objects and relations are merged per frame by :func:`merge_relations`. Every object gets a box,
    but this pipeline is commonly run on 320x240 clips, so only the ``--max_labels_per_frame``
    strongest relations get a subject-to-object arrow with their verb, and only the objects those
    connect get a class label. Every triplet is in ``results.json`` regardless.
    """
    import cv2

    by_frame = {}
    for prediction in predictions:
        # Position of each decoded frame inside the prediction's own frame list.
        positions = {
            frame_index: i for i, frame_index in enumerate(prediction["frames"])
        }
        for frame_index in prediction["observed_frames"]:
            by_frame.setdefault(frame_index, []).append(
                (prediction, positions[frame_index])
            )

    source_w, source_h = meta["source_width"], meta["source_height"]
    scale, thickness = label_style(source_h)
    max_labels = max(1, args.max_labels_per_frame)

    writer = None
    written = 0
    for index, source_fid, frame_rgb in iter_decoded_frames(
        video_path, args.every_n_frames, args.max_frames, args.decode_chunk
    ):
        canvas = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        active = by_frame.get(index, [])
        objects, relations = merge_relations(active, args.box_nms_iou)
        shown = relations[:max_labels]

        centers = []
        for box, _ in objects:
            x1, y1, x2, y2 = [round(v) for v in box]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), BOX_COLOR, thickness)
            centers.append(((x1 + x2) // 2, (y1 + y2) // 2))
        # Arrows first, then text, so no arrow crosses a label.
        for sub, obj, _ in shown:
            cv2.arrowedLine(
                canvas,
                centers[sub],
                centers[obj],
                RELATION_COLOR,
                thickness,
                cv2.LINE_AA,
                tipLength=0.08,
            )
        for obj_index in sorted({i for sub, obj, _ in shown for i in (sub, obj)}):
            box, name = objects[obj_index]
            origin = (round(box[0]), round(box[1]) - 4)
            put_label(canvas, name, origin, BOX_COLOR, scale, thickness)
        for sub, obj, prediction in shown:
            middle = (
                (centers[sub][0] + centers[obj][0]) // 2,
                (centers[sub][1] + centers[obj][1]) // 2,
            )
            label = f"{prediction['verb']} {prediction['score']:.2f}"
            put_label(canvas, label, middle, RELATION_COLOR, scale, thickness)

        header = (
            f"{meta['video_id']}  frame {index}/{meta['num_decoded_frames'] - 1} "
            f"(source {source_fid})  {len(objects)} object(s), {len(relations)} relation(s)"
        )
        draw_header(canvas, header, source_h, scale, thickness)
        canvas = _fit_to_container(canvas, source_w, source_h, written)

        if writer is None:
            fps = max(1.0, meta["fps"] / max(1, args.every_n_frames))
            writer = open_writer(out_path, fps, (source_w, source_h))
        writer.write(canvas)
        written += 1

    if writer is not None:
        writer.release()
    log(f"wrote {out_path} ({written} frames)")
