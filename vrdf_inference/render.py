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

# One object can be the subject of one pair and the object of another, so every box shares a colour.
# The subject of a relation label uses it too. BGR.
BOX_COLOR = (255, 190, 60)
VERB_COLOR = (60, 190, 255)
OBJ_COLOR = (120, 220, 60)
SEPARATOR_COLOR = (200, 200, 200)

# Stage 2 enlarges smaller videos to at least this height, so its small labels stay legible.
MIN_RENDER_HEIGHT = 720
# Linking one object's boxes across decoded frames, for the ids in the stage-2 labels.
OBJECT_ID_IOU = 0.3
OBJECT_ID_MAX_GAP = 10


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


def assign_object_ids(frames):
    """Name every object ``class(id)``, keeping the name while the object stays in view.

    ``frames`` holds one list of ``(box, class name)`` per decoded frame; the result has the same
    shape with names in place of objects. Boxes are linked over time on IoU alone, then each object
    gets one class for the whole video by vote, numbered within that class by first appearance.
    An object missing for more than ``OBJECT_ID_MAX_GAP`` frames comes back as a new one.
    """
    from scipy.optimize import linear_sum_assignment

    from vrdf_inference.tracklets import weighted_vote

    tracks = []
    assigned = []
    for index, objects in enumerate(frames):
        live = [t for t in tracks if index - t["last"] <= OBJECT_ID_MAX_GAP]
        owners = [None] * len(objects)
        if live and objects:
            iou = torch.nan_to_num(
                box_iou(
                    torch.tensor([t["box"] for t in live], dtype=torch.float32),
                    torch.tensor([box for box, _ in objects], dtype=torch.float32),
                )[0]
            ).numpy()
            for row, col in zip(*linear_sum_assignment(-iou)):
                if iou[row, col] >= OBJECT_ID_IOU:
                    owners[col] = live[row]
        for col, (box, name) in enumerate(objects):
            if owners[col] is None:
                owners[col] = {"classes": []}
                tracks.append(owners[col])
            owners[col].update(box=box, last=index)
            owners[col]["classes"].append(name)
        assigned.append(owners)

    counts = {}
    for track in tracks:
        name = weighted_vote(track["classes"], [1.0] * len(track["classes"]))
        track["name"] = f"{name}({counts.get(name, 0)})"
        counts[name] = counts.get(name, 0) + 1
    return [[track["name"] for track in owners] for owners in assigned]


def free_label_spot(x, bottom, width, height, frame_size, taken):
    """Top-left corner for a label sitting on ``bottom``, clear of the ones in ``taken``.

    Tries just above the box, then higher, then lower. The chosen rectangle is added to ``taken``.
    With no free spot left the label stays above its box and overlaps.
    """
    frame_w, frame_h = frame_size
    x = max(0, min(x, frame_w - width))
    first = max(0, min(bottom - height, frame_h - height))
    above = range(first, -1, -height)
    below = range(first + height, frame_h - height + 1, height)
    for y in (*above, *below):
        if all(
            x >= tx + tw or tx >= x + width or y >= ty + th or ty >= y + height
            for tx, ty, tw, th in taken
        ):
            break
    else:
        y = first
    taken.append((x, y, width, height))
    return x, y


def draw_box_label(canvas, parts, box, scale, thickness, taken):
    """One line of ``(text, colour)`` parts on a dark strip above ``box``."""
    import cv2

    font = cv2.FONT_HERSHEY_SIMPLEX
    widths = [cv2.getTextSize(text, font, scale, thickness)[0][0] for text, _ in parts]
    (_, text_h), baseline = cv2.getTextSize("Ag", font, scale, thickness)
    width, height = sum(widths) + 4, text_h + baseline + 2
    frame_h, frame_w = canvas.shape[:2]
    x, y = free_label_spot(box[0], box[1] - 1, width, height, (frame_w, frame_h), taken)
    cv2.rectangle(canvas, (x, y), (x + width, y + height - 1), (0, 0, 0), cv2.FILLED)
    x += 2
    for (text, color), text_w in zip(parts, widths):
        origin = (x, y + text_h + 1)
        cv2.putText(canvas, text, origin, font, scale, color, thickness, cv2.LINE_AA)
        x += text_w


def render_triplets(video_path, out_path, predictions, meta, args):
    """Draw each object once, with ``subject(id)-verb-object(id)`` in small text above its box.

    Frames are re-decoded rather than held in memory, so the annotated video costs one more
    sequential read of the input instead of a full-resolution frame cache.

    Objects and relations are merged per frame by :func:`merge_relations`, then named over time by
    :func:`assign_object_ids`. A box shows its strongest relation as the subject, and keeps showing
    the same object while that pair lasts so the text does not flicker. Boxes with none, or past
    ``--max_labels_per_frame``, show only their name. Every triplet is in ``results.json``.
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

    merged = [
        merge_relations(by_frame.get(index, []), args.box_nms_iou)
        for index in range(meta["num_decoded_frames"])
    ]
    names = assign_object_ids([objects for objects, _ in merged])

    source_w, source_h = meta["source_width"], meta["source_height"]
    zoom = max(1, -(-MIN_RENDER_HEIGHT // source_h))
    out_w, out_h = source_w * zoom, source_h * zoom
    scale = 0.45 * out_h / MIN_RENDER_HEIGHT
    thickness = max(1, round(out_h / MIN_RENDER_HEIGHT))
    max_labels = max(1, args.max_labels_per_frame)
    last_shown = {}

    writer = None
    written = 0
    for index, source_fid, frame_rgb in iter_decoded_frames(
        video_path, args.every_n_frames, args.max_frames, args.decode_chunk
    ):
        canvas = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        canvas = _fit_to_container(canvas, source_w, source_h, written)
        if zoom > 1:
            canvas = cv2.resize(canvas, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
        objects, relations = merged[index] if index < len(merged) else ([], [])

        # Strongest relation per subject, unless the pair shown last is still there.
        shown = {}
        for sub, obj, prediction in relations:
            pair = (names[index][obj], prediction["verb"])
            if sub not in shown or last_shown.get(names[index][sub]) == pair[0]:
                shown[sub] = pair
        shown = dict(list(shown.items())[:max_labels])
        last_shown.update({names[index][sub]: pair[0] for sub, pair in shown.items()})

        boxes = [[round(v * zoom) for v in box] for box, _ in objects]
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), BOX_COLOR, thickness)

        header = (
            f"{meta['video_id']}  frame {index}/{meta['num_decoded_frames'] - 1} "
            f"(source {source_fid})  {len(objects)} object(s), {len(relations)} relation(s)"
        )
        taken = []
        header_parts = [(header, (255, 255, 255))]
        draw_box_label(canvas, header_parts, (8, out_h), scale, thickness, taken)
        for i, box in enumerate(boxes):
            parts = [(names[index][i], BOX_COLOR)]
            if i in shown:
                obj_name, verb = shown[i]
                parts += [
                    ("-", SEPARATOR_COLOR),
                    (verb, VERB_COLOR),
                    ("-", SEPARATOR_COLOR),
                    (obj_name, OBJ_COLOR),
                ]
            draw_box_label(canvas, parts, box, scale, thickness, taken)

        if writer is None:
            fps = max(1.0, meta["fps"] / max(1, args.every_n_frames))
            writer = open_writer(out_path, fps, (out_w, out_h))
        writer.write(canvas)
        written += 1

    if writer is not None:
        writer.release()
    log(f"wrote {out_path} ({written} frames)")
