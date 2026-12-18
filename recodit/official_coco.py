"""Independent single-category, ordinary-GT COCOeval adapter."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO

import numpy as np
from .contract import exact64


def ordered(scores):
    return np.argsort(-exact64(scores).ravel(), kind='stable')


def evaluate(boxes, scores, gt, cap=100):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    """Return AP points and an identity-keyed matching and label digest."""
    local = np.argsort(-exact64(scores), axis=1, kind='stable')[:, :cap]

    def box_record(i, box):
        x, y, w, h = map(float, box)
        return dict(image_id=i+1, category_id=1, bbox=[x, y, w, h], area=w*h, iscrowd=0)

    anns = [box_record(i, [x, y, r-x, b-y])
            for i, row in enumerate(gt) for x, y, r, b in row]
    for aid, ann in enumerate(anns, 1):
        ann['id'] = aid

    records, roster = [], []
    for i, (slots, row, value) in enumerate(zip(local, boxes, scores, strict=True)):
        for slot in slots:
            x, y, w, h = map(float, row[slot])
            records.append(dict(box_record(i, [x-w/2, y-h/2, w, h]),
                                score=float(value[slot])))
            roster.append((i, int(slot)))
    with redirect_stdout(StringIO()):
        coco = COCO()
        coco.dataset = dict(images=[dict(id=i+1) for i in range(len(gt))],
                            annotations=anns, categories=[dict(id=1, name='Car')], info={})
        coco.createIndex()
        evaluator = COCOeval(coco, coco.loadRes(records), 'bbox')
        evaluator.params.maxDets = [cap]
        evaluator.params.areaRng = [[0, 1e10]]
        evaluator.params.areaRngLbl = ['all']
        evaluator.evaluate()
        evaluator.accumulate()

    eq = evaluator.eval['precision']
    matches = np.concatenate([e['dtMatches'] for e in evaluator.evalImgs], axis=1)
    ignore = np.concatenate([e['dtIgnore'] for e in evaluator.evalImgs], axis=1)
    ids = np.concatenate([e['dtIds'] for e in evaluator.evalImgs]) - np.int64(1)
    order = ordered(np.asarray([records[i]['score'] for i in ids]))
    identity = np.asarray(roster, dtype='<i8')[ids[order]]
    matching = matches[:, order].astype('<i8')
    labels = np.where(ignore[:, order], -1, matching > 0).astype('i1')
    return (float(100 * eq[eq >= 0].mean()), sha256(identity.tobytes()).hexdigest(),
            sha256(matching.tobytes() + labels.tobytes()).hexdigest(),
            sha256(labels.tobytes()).hexdigest())
