from sklearn.metrics.cluster import normalized_mutual_info_score as nmi_score
from sklearn.metrics import adjusted_rand_score as ari_score
import numpy as np
from scipy.optimize import linear_sum_assignment as linear_assignment
import torch


def simple_classificatgion_acc(pred, gt):
    top1_correct = 0
    total = len(gt)
    for p, g in zip(pred, gt):
        if p == g:
            top1_correct += 1
    top1_acc = top1_correct / total
    return top1_acc





def cluster_acc(y_true, y_pred, return_ind=False):
    """
    Calculate clustering accuracy using the Hungarian (linear assignment) algorithm.
    Requires scikit-learn or scipy installed for the linear_assignment function.

    # Arguments:
        y_true: True labels, numpy array of shape `(n_samples,)`.
        y_pred: Predicted labels, numpy array of shape `(n_samples,)`.
        return_ind: Boolean, whether to return the optimal cluster assignment (`ind`).

    # Returns:
        accuracy: Clustering accuracy, value in [0, 1].
        If return_ind is True, also returns:
            - ind: Optimal assignment matrix of shape `(D, 2)`, where D is the number
                   of clusters in the data. Each row `(i, j)` represents a mapping
                   between predicted cluster `i` in `y_pred` and true cluster `j`
                   in `y_true`.
            - w: Confusion matrix of shape `(D, D)` representing matches between predicted
                 and true labels for each cluster.

    ## Explanation of `ind`:
    The `ind` variable is an optimal assignment array returned by the `linear_assignment`
    algorithm. Each row `(i, j)` in `ind` represents the best matching between:
      - `i`: Predicted cluster label from `y_pred`.
      - `j`: Corresponding true cluster label from `y_true`.

    This optimal assignment is determined by minimizing the cost of mismatches between
    clusters, where the cost matrix is derived from the confusion matrix `w`.

    ## What happens if len(y_pred) < len(y_true)?
    If the number of predicted clusters in `y_pred` is fewer than the number of true
    clusters in `y_true`, the following occurs:
      - The confusion matrix `w` will still be constructed to have dimensions `(D, D)`,
        where D is the maximum cluster label from either `y_pred` or `y_true`, plus 1.
      - The Hungarian algorithm (via `linear_assignment`) will attempt to match all
        clusters, even if there are no predicted labels corresponding to some of the
        true clusters. As a result, the algorithm may assign predicted cluster labels
        to true cluster labels even when they don't exist in `y_pred`.
      - In such cases, the optimal assignment `ind` may include mappings for non-existent
        clusters (e.g., matching `y_pred = 3` to `y_true = 1`, even if `y_pred` only
        contains clusters 0, 1, and 2).
      - The accuracy is still computed based on the available clusters, but you can safely
        ignore the mappings for non-existent clusters if they're not relevant to your analysis.
    """
    y_true = y_true.astype(int)
    assert y_pred.size == y_true.size
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=int)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1

    ind = linear_assignment(w.max() - w)
    ind = np.vstack(ind).T

    if return_ind:
        return sum([w[i, j] for i, j in ind]) * 1.0 / y_pred.size, ind, w
    else:
        return sum([w[i, j] for i, j in ind]) * 1.0 / y_pred.size


def test_clustering(predictions, labels):
    acc = cluster_acc(labels.astype(int), predictions.astype(int))
    nmi = nmi_score(labels, predictions)
    ari = ari_score(labels, predictions)
    return acc, nmi, ari


def test_semantic_accuracy(pred_names, gt_names, encoder, template=None):
    if template:
        pred_names = [template.format(name) for name in pred_names]
        gt_names   = [template.format(name) for name in gt_names]

    pred_embeddings = encoder.encode_text(pred_names)
    gt_embeddings   = encoder.encode_text(gt_names)
    semantic_scores = torch.einsum('ij, ij->i', pred_embeddings, gt_embeddings)
    return semantic_scores.mean()
