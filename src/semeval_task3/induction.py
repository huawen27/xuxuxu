"""Word-local induction and calibrated similarity fusion."""
from collections import Counter
import numpy as np


def split_singletons(predictions, matrices, min_clusters=2):
    """Post-hoc split words that collapsed to a single cluster."""
    by_word = {}
    for index, row in enumerate(predictions):
        by_word.setdefault(row['word'], []).append(index)
    for word, indices in by_word.items():
        if len({tuple(predictions[i]['label']) for i in indices}) >= min_clusters:
            continue
        matrix = matrices.get(word)
        if matrix is None or len(matrix) != len(indices):
            continue
        labels = cluster(matrix, None, method='kclusters', k=min_clusters)
        for index, label in zip(indices, labels):
            predictions[index]['label'] = list(label)
    return predictions


def jaccard(a,b):
    a,b = set(a),set(b)
    return len(a&b)/len(a|b)


def cosine(values):
    values = np.asarray(values,dtype=float)
    values = values / np.maximum(np.linalg.norm(values,axis=1,keepdims=True),1e-12)
    return np.clip(values@values.T,-1,1)


def _stability_groups(similarity, max_k=12, samples=6, seed=42):
    """Choose k by bootstrap agreement between clusterings on subsamples."""
    from sklearn.metrics import adjusted_rand_score
    n = len(similarity)
    if n < 4:
        return [list(range(n))]
    rng = np.random.RandomState(seed)
    best = (-np.inf, None)
    for k in range(2, min(max_k, n - 1) + 1):
        full = cluster(similarity, None, method='kclusters', k=k)
        sizes = Counter(label[0] for label in full)
        if min(sizes.values()) < 2:
            continue
        runs = []
        for _ in range(samples):
            pick = np.sort(rng.choice(n, size=max(3, int(round(.8 * n))), replace=False))
            labels = cluster(similarity[np.ix_(pick, pick)], None, method='kclusters', k=k)
            runs.append((pick, np.array([label[0] for label in labels])))
        scores = []
        for i in range(len(runs)):
            for j in range(i + 1, len(runs)):
                common = np.intersect1d(runs[i][0], runs[j][0])
                if len(common) < 2:
                    continue
                left = runs[i][1][np.searchsorted(runs[i][0], common)]
                right = runs[j][1][np.searchsorted(runs[j][0], common)]
                scores.append(adjusted_rand_score(left, right))
        stability = float(np.mean(scores)) if scores else 0.
        stability -= 0.002 * k
        if stability > best[0]:
            best = (stability, k)
    if best[1] is None:
        return [list(range(n))]
    labels = cluster(similarity, None, method='kclusters', k=best[1])
    values = sorted({label[0] for label in labels})
    return [[index for index, label in enumerate(labels) if label[0] == value] for value in values]


def _silhouette_groups(similarity, max_k=15):
    """Choose k by average-link agglomeration and silhouette on distances."""
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score
    n = len(similarity)
    if n < 3:
        return [list(range(n))]
    distances = np.clip(1-similarity, 0, 2)
    np.fill_diagonal(distances, 0)
    if np.allclose(distances, distances[0, 0]):
        return [list(range(n))]
    best = (-np.inf, None)
    for k in range(2, min(max_k, n-1)+1):
        labels = AgglomerativeClustering(n_clusters=k, metric='precomputed',
                                         linkage='average').fit_predict(distances)
        if len(set(labels)) < 2:
            continue
        score = silhouette_score(distances, labels, metric='precomputed')
        if score > best[0]:
            best = (score, labels)
    if best[1] is None:
        return [list(range(n))]
    labels = best[1]
    return [[i for i,label in enumerate(labels) if label==value] for value in sorted(set(labels))]


def cluster(similarity,threshold,method='average',overlap=None,k=None,min_clusters=None):
    s = np.asarray(similarity,float)
    if s.ndim != 2 or s.shape[0] != s.shape[1] or not np.isfinite(s).all() or not np.allclose(s,s.T):
        raise ValueError('Expected finite symmetric similarity matrix')
    n = len(s)
    if n == 0: return []
    if method == 'stability':
        groups = _stability_groups(s)
    elif method == 'kclusters':
        if k is None or n == 1:
            groups = [list(range(n))] if n else []
        else:
            from scipy.cluster.hierarchy import fcluster, linkage
            from scipy.spatial.distance import squareform
            distances = np.clip(1 - s, 0, 2); np.fill_diagonal(distances, 0)
            labels = fcluster(linkage(squareform(distances, checks=False), method='average'),
                              t=min(int(k), n), criterion='maxclust')
            groups = [[i for i, label in enumerate(labels) if label == value]
                      for value in sorted(set(labels))]
    elif method == 'silhouette':
        groups = _silhouette_groups(s)
    elif threshold is None: groups = [list(range(n))]
    elif method == 'graph':
        groups, remaining = [],set(range(n))
        while remaining:
            group, todo = [],[min(remaining)]
            while todo:
                i = todo.pop()
                if i not in remaining: continue
                remaining.remove(i); group.append(i)
                todo.extend(j for j in remaining if 1-s[i,j] <= threshold)
            groups.append(group)
    elif method in ('average', 'complete', 'single'):
        try:
            from scipy.cluster.hierarchy import linkage,fcluster
            from scipy.spatial.distance import squareform
            if n == 1: groups = [[0]]
            else:
                distances = np.clip(1-s,0,2); np.fill_diagonal(distances,0)
                labels = fcluster(linkage(squareform(distances,checks=False),method=method),threshold,criterion='distance')
                groups = [[i for i,l in enumerate(labels) if l==v] for v in sorted(set(labels))]
        except ImportError:
            # Small CPU fixtures only; full Colab dependency includes scipy.
            if method != 'average' or n > 40:
                raise RuntimeError('Install scipy for full linkage clustering')
            groups = [[i] for i in range(n)]
            while len(groups)>1:
                score,a,b = min((float(np.mean(1-s[np.ix_(x,y)])),a,b) for a,x in enumerate(groups) for b,y in enumerate(groups) if a<b)
                if score > threshold: break
                groups[a] += groups.pop(b)
    else: raise ValueError('Unknown clustering method')
    if min_clusters and n >= int(min_clusters) and len(groups) < int(min_clusters):
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import squareform
        fallback = method if method in ('average', 'complete', 'single') else 'average'
        distances = np.clip(1 - s, 0, 2); np.fill_diagonal(distances, 0)
        split = fcluster(linkage(squareform(distances, checks=False), method=fallback),
                         t=int(min_clusters), criterion='maxclust')
        groups = [[i for i, label in enumerate(split) if label == value]
                  for value in sorted(set(split))]
    groups.sort(key=min)
    labels = [[] for _ in range(n)]
    for c,group in enumerate(groups):
        for i in group: labels[i] = [c]
    if overlap is not None:
        relative = isinstance(overlap, dict) and overlap.get('mode') == 'relative'
        margin = float(overlap.get('margin', 0.05)) if relative else None
        for i in range(n):
            scores = [(c, float(np.mean(s[i, group]))) for c, group in enumerate(groups)]
            best = max(score for _, score in scores)
            for c, score in scores:
                if c in labels[i]:
                    continue
                if (score >= best - margin) if relative else (score >= overlap):
                    labels[i].append(c)
    return labels


def apply_calibration(scores,params):
    z = np.asarray(scores,float)*params['a'] + params['b']
    return 1/(1+np.exp(-np.clip(z,-30,30)))


def calibrate(scores,targets):
    """Regularized logistic calibration, accepting soft Jaccard targets."""
    x,y = np.asarray(scores,float),np.asarray(targets,float)
    if x.size == 0 or x.shape != y.shape: raise ValueError('Empty or unaligned calibration data')
    a,b = 1.,0.
    for _ in range(600):
        error = apply_calibration(x,{'a':a,'b':b})-y
        a -= .1*(float(np.mean(error*x))+.001*a)
        b -= .1*float(np.mean(error))
    return {'a':a,'b':b}


def fuse(matrices,calibrations,weights):
    weights = np.asarray(weights,float)
    if len(matrices)!=len(weights) or len(matrices)!=len(calibrations) or np.any(weights<0) or weights.sum()<=0:
        raise ValueError('Invalid fusion weights')
    result = sum(w*apply_calibration(s,c) for w,s,c in zip(weights/weights.sum(),matrices,calibrations))
    np.fill_diagonal(result,1)
    return result
