"""Rank cross-split HAM10000 pairs by geometric and photometric agreement."""

import csv
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'data/processed/repair-v3'
OUTPUT = ROOT / 'outputs/repair-v3-verification/skin_duplicate_review'
PUBLISHED = OUTPUT.parent / 'newly_discovered_duplicates.csv'


class PairComparison:
    def __init__(self, images):
        self.images = images
        self.sift = cv2.SIFT_create(nfeatures=1400)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)

    @lru_cache(maxsize=512)
    def features(self, image_id, reflected=False):
        path = ROOT / self.images[image_id]['image_path']
        with Image.open(path) as source:
            image = source.convert('L')
            image.thumbnail((480, 480), Image.Resampling.LANCZOS)
            if reflected:
                image = ImageOps.mirror(image)
            gray = np.array(image)
        # Dark lens borders and peripheral text should contribute less to the match.
        h, w = gray.shape
        mask = np.zeros_like(gray)
        cv2.ellipse(mask, (w // 2, h // 2), (int(.44 * w), int(.44 * h)),
                    0, 0, 360, 255, -1)
        keypoints, descriptors = self.sift.detectAndCompute(gray, mask)
        return gray, mask, np.float32([k.pt for k in keypoints]), descriptors

    def match_indices(self, source, target):
        return {
            match.queryIdx: match.trainIdx
            for matches in self.matcher.knnMatch(source, target, k=2)
            if len(matches) == 2
            for match, second in [matches]
            if match.distance < .75 * second.distance
        }

    def compare_orientation(self, a, b, reflected):
        gray_a, mask_a, points_a, desc_a = self.features(a, reflected)
        gray_b, mask_b, points_b, desc_b = self.features(b)
        result = dict(inliers=0, mutual_matches=0, inlier_ratio=0.0,
                      spatial_coverage=0.0, aligned_correlation=None, reflected=reflected)
        if desc_a is None or desc_b is None or min(len(desc_a), len(desc_b)) < 2:
            return result
        forward = self.match_indices(desc_a, desc_b)
        reverse = self.match_indices(desc_b, desc_a)
        pairs = [(i, j) for i, j in forward.items() if reverse.get(j) == i]
        result['mutual_matches'] = len(pairs)
        if len(pairs) < 4:
            return result
        i, j = np.asarray(pairs).T
        matched_a, matched_b = points_a[i], points_b[j]
        cv2.setRNGSeed(42)
        matrix, inlier_mask = cv2.estimateAffinePartial2D(
            matched_a, matched_b, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if matrix is None:
            return result
        keep = inlier_mask.ravel().astype(bool)
        n = int(keep.sum())
        result.update(inliers=n, inlier_ratio=n / len(pairs))
        if n < 4:
            return result
        result['spatial_coverage'] = min(
            cv2.contourArea(cv2.convexHull(points[keep])) / np.count_nonzero(mask)
            for points, mask in [(matched_a, mask_a), (matched_b, mask_b)]
        )
        size = gray_b.shape[::-1]
        warped = cv2.warpAffine(gray_a, matrix, size)
        overlap = (cv2.warpAffine(mask_a, matrix, size, flags=cv2.INTER_NEAREST) > 0) & (mask_b > 0)
        if overlap.sum() >= .15 * np.count_nonzero(mask_b):
            x, y = warped[overlap].astype(float), gray_b[overlap].astype(float)
            if min(x.std(), y.std()) > 1:
                result['aligned_correlation'] = float(np.corrcoef(x, y)[0, 1])
        return result

    def compare(self, a, b):
        return max((self.compare_orientation(a, b, reflected) for reflected in (False, True)),
                   key=lambda result: (result['inliers'], result['spatial_coverage']))


def write_sheets(records, images, directory):
    """Keep full-frame views together so visual review includes the lesion and surrounding skin."""
    directory.mkdir(exist_ok=True)
    for start in range(0, len(records), 15):
        page = records[start:start + 15]
        sheet = Image.new('RGB', (1152, 162 * ((len(page) + 2) // 3)), 'white')
        draw = ImageDraw.Draw(sheet)
        for index, row in enumerate(page):
            x, y = index % 3 * 384, index // 3 * 162
            draw.text((x + 5, y + 3), f"{row['id']}  dHash {row['distance']}  keypoints {row['inliers']}", fill='black')
            for offset, side in enumerate(('a', 'b')):
                image_id = row[side]
                with Image.open(ROOT / images[image_id]['image_path']) as source:
                    thumb = ImageOps.contain(source.convert('RGB'), (186, 124))
                left = x + offset * 190 + 5
                sheet.paste(thumb, (left + (186 - thumb.width) // 2, y + 19))
                draw.text((left, y + 144), f"{image_id} {row['split_' + side]}", fill='black')
        sheet.save(directory / f'page_{start // 15 + 1:02d}.jpg', quality=90)


def main():
    path = MANIFEST / 'skin.jsonl'
    images = {row['image_id']: row for line in path.read_text(encoding='utf-8').splitlines()
              for row in [json.loads(line)]}
    candidates = json.loads((MANIFEST / 'skin_similarity_candidates.json').read_text(encoding='utf-8'))
    active = []
    for pair in candidates:
        split_a, split_b = (images[pair[side]]['split'] for side in ('a', 'b'))
        if split_a != split_b and 'excluded' not in (split_a, split_b):
            active.append(dict(pair, split_a=split_a, split_b=split_b,
                               touches_test='test' in (split_a, split_b)))
    priority = [pair for pair in active if pair['distance'] <= 1]
    priority.sort(key=lambda pair: (not pair['touches_test'], pair['distance'], pair['a'], pair['b']))
    comparison = PairComparison(images)
    with PUBLISHED.open(newline='', encoding='utf-8') as source:
        controls = []
        for row in csv.DictReader(source):
            a, b = (Path(row[column]).stem for column in ('from_img', 'to_img'))
            controls.append(dict(a=a, b=b, **comparison.compare(a, b)))
    for index, pair in enumerate(priority, 1):
        pair.update(id=f'P{index:03d}', **comparison.compare(pair['a'], pair['b']))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / 'priority_pairs.csv').open('w', newline='', encoding='utf-8') as target:
        writer = csv.DictWriter(target, fieldnames=list(priority[0]))
        writer.writeheader()
        writer.writerows(priority)
    summary = {
        'candidates': len(candidates),
        'cross_split': len(active),
        'cross_split_touching_test': sum(pair['touches_test'] for pair in active),
        'screened': len(priority),
        'screened_touching_test': sum(pair['touches_test'] for pair in priority),
        'candidate_inlier_counts': dict(Counter(pair['inliers'] for pair in priority)),
        'positive_controls': controls,
    }
    (OUTPUT / 'screening.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    for touches_test, name in [(True, 'test_pairs'), (False, 'development_pairs')]:
        subset = [pair for pair in priority if pair['touches_test'] == touches_test]
        subset.sort(key=lambda pair: (-pair['inliers'], pair['distance'], pair['id']))
        write_sheets(subset, images, OUTPUT / name)
    print(f"Screened {len(priority)} pairs, including {summary['screened_touching_test']} touching test.")
    print('Candidate inliers:', summary['candidate_inlier_counts'])
    print('Published same-lesion control inliers:', [row['inliers'] for row in controls])


if __name__ == '__main__':
    cv2.setNumThreads(2)
    main()
