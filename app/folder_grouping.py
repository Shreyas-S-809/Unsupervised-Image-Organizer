"""Automatic group discovery with optional conservative membership checks."""
import numpy as np
from sklearn.cluster import HDBSCAN

BASELINE = {'method': 'eom', 'min_size': 0, 'min_samples': 2,
            'strength': 0.5, 'consistency': False, 'margin': 0.02}


def validate(options=None):
    values = dict(BASELINE)
    if options is not None:
        if not isinstance(options, dict) or set(options) - set(values):
            raise ValueError('Invalid folder grouping configuration.')
        values.update(options)
    if values['method'] not in {'eom', 'leaf'}:
        raise ValueError('Invalid cluster selection method.')
    for name, allowed in [('min_size', {0, 2, 3, 4, 5, 6, 8}), ('min_samples', {2, 3, 4, 5})]:
        if type(values[name]) is not int or values[name] not in allowed:
            raise ValueError(f'Invalid {name}.')
    for name in ('strength', 'margin'):
        if type(values[name]) not in (int, float) or not 0 <= values[name] <= 1:
            raise ValueError(f'Invalid {name}.')
    if type(values['consistency']) is not bool:
        raise ValueError('Invalid consistency setting.')
    return values


def consistent_members(features, labels, margin):
    """Require nearby peers and an advantage over competing groups; never rescue noise."""
    result = labels.copy()
    similarities = np.clip(features @ features.T, -1, 1)
    np.fill_diagonal(similarities, -np.inf)
    groups = sorted(set(labels) - {-1})
    for index, label in enumerate(labels):
        if label < 0:
            continue
        peers = np.flatnonzero((labels == label) & (np.arange(len(labels)) != index))
        if len(peers) < 2:
            result[index] = -1
            continue
        nearest = np.argsort(-similarities[index], kind='stable')[:min(3, len(labels) - 1)]
        if np.count_nonzero(labels[nearest] == label) < 2:
            result[index] = -1
            continue
        own = np.mean(np.sort(similarities[index, peers])[-3:])
        rivals = [np.mean(np.sort(similarities[index, labels == group])[-3:])
                  for group in groups if group != label]
        if rivals and own - max(rivals) < margin:
            result[index] = -1
    return result


def group(features, options=None):
    options = validate(options)
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2 or not len(features) or not np.isfinite(features).all():
        raise ValueError('The collection has no usable image features.')
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError('The collection contains an empty image embedding.')
    features = features / norms
    count = len(features)
    if count >= 2 and np.max(np.linalg.norm(features - features[0], axis=1)) < 1e-6:
        labels = np.zeros(count, dtype=int)
    elif count < 3:
        labels = np.full(count, -1, dtype=int)
    else:
        minimum = options['min_size'] or max(2, min(5, int(np.sqrt(count))))
        if minimum > count or options['min_samples'] > count:
            labels = np.full(count, -1, dtype=int)
        else:
            model = HDBSCAN(min_cluster_size=minimum, min_samples=options['min_samples'],
                            metric='euclidean', cluster_selection_method=options['method'],
                            allow_single_cluster=False)
            labels = model.fit_predict(features)
            labels[model.probabilities_ < options['strength']] = -1
            if options['consistency']:
                labels = consistent_members(features, labels, options['margin'])
            for label in set(labels) - {-1}:
                if np.count_nonzero(labels == label) < minimum:
                    labels[labels == label] = -1
    mapping = {label: index for index, label in enumerate(
        label for label in dict.fromkeys(labels.tolist()) if label >= 0)}
    labels = np.array([mapping.get(label, -1) for label in labels], dtype=int)
    review = int(np.count_nonzero(labels == -1))
    note = (f'Discovered {len(mapping)} visual groups. {review} images placed in Review. '
            'Groups reflect visual similarity, not guaranteed object categories.')
    if not mapping:
        note = 'No well-supported groups were found. All images are in Review; none were forced into a cluster.'
    return labels, note
