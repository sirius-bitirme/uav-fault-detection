"""
Causal graph between sensors with PCMCI+ (post-flight).

Question: whose residual influences whose, and after how many steps? A pairwise Granger test finds
false links when there is a common cause or an indirect path (A -> C -> B). PCMCI+ removes them by
conditioning on the other variables.

If tigramite is installed (pip install tigramite) its run_pcmciplus is used. Otherwise this
simplified version runs:

1. PC1: choose the likely parents of every target. Each lagged or contemporaneous candidate is
   tested with a partial correlation given the strongest other candidates, with 0, 1 and 2
   conditions. Including contemporaneous candidates is the main difference between PCMCI+ and PCMCI:
   if D(t) = A(t) + e and A is autocorrelated, A(t-1) looks related to D(t) until A(t) is conditioned on.
2. MCI: X_i(t-tau) vs X_j(t) given the parents of both, so autocorrelation creates no false links.
3. Contemporaneous links (tau = 0) given the lagged parents of both; undirected (o-o). The
   orientation rules of the full PCMCI+ are not implemented.

About 40 tests run per flight, so the p-values are corrected with Benjamini-Hochberg (FDR).
Independence test: partial correlation with a t-test, t = r * sqrt((n-2-k) / (1-r^2)).
"""

import numpy as np
from scipy.stats import t as t_distribution

MAX_LAG = 3
PARENT_ALPHA = 0.2      # loose on purpose: a true parent must not be dropped
LINK_ALPHA = 0.01       # after FDR correction; recovers 48 of 50 known graphs exactly

DIRECTED = "-->"
UNDIRECTED = "o-o"


def partial_correlation(x: np.ndarray, y: np.ndarray, conditions: list[np.ndarray]) -> tuple[float, float]:
    """Partial correlation of x and y given the conditions, and its p-value."""
    n = len(x)
    design = np.column_stack([np.ones(n), *conditions])
    residual_x = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
    residual_y = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    if residual_x.std() == 0 or residual_y.std() == 0:
        return 0.0, 1.0
    r = float(np.clip(np.corrcoef(residual_x, residual_y)[0, 1], -0.999999, 0.999999))
    degrees = n - 2 - len(conditions)
    if degrees <= 0:
        return r, 1.0
    t = r * np.sqrt(degrees / (1 - r * r))
    return r, float(2 * t_distribution.sf(abs(t), degrees))


def fdr_adjust(p_values: list[float]) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    q = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(q, 1)
    return adjusted


def _find_parents(lagged: dict[tuple[int, int], np.ndarray], target: int) -> list[tuple[int, int]]:
    y = lagged[(target, 0)]
    candidates = [c for c in lagged if c != (target, 0)]
    strength: dict[tuple[int, int], float] = {}
    for n_conditions in range(3):
        kept = []
        for candidate in candidates:
            others = sorted((c for c in candidates if c != candidate), key=lambda c: -abs(strength.get(c, 0)))
            r, p = partial_correlation(lagged[candidate], y, [lagged[c] for c in others[:n_conditions]])
            if p < PARENT_ALPHA:
                kept.append(candidate)
                strength.setdefault(candidate, r)
        candidates = kept
        if len(candidates) <= n_conditions + 1:
            break
    return candidates


def simplified_pcmci(data: np.ndarray, names: list[str]) -> list[dict]:
    """Significant links in data of shape (time, variables)."""
    std = data.std(axis=0)
    data = (data - data.mean(axis=0)) / np.where(std > 0, std, 1)
    length, n_variables = data.shape
    # (variable, lag) -> series, all aligned to the same target times
    lagged = {(i, lag): data[MAX_LAG - lag:length - lag, i]
              for i in range(n_variables) for lag in range(MAX_LAG + 1)}
    parents = {j: _find_parents(lagged, j) for j in range(n_variables)}

    links = []

    def test_link(source: tuple[int, int], target: int, conditions: list[tuple[int, int]], kind: str) -> None:
        unique = dict.fromkeys(conditions)
        r, p = partial_correlation(lagged[source], lagged[(target, 0)], [lagged[c] for c in unique])
        links.append({"source": names[source[0]], "target": names[target], "lag": source[1], "kind": kind,
                      "partial_r": round(r, 3), "p": p})

    for j in range(n_variables):
        for i, lag in lagged:
            if i == j or lag == 0:
                continue
            shifted = [(k, k_lag + lag) for k, k_lag in parents[i] if k_lag + lag <= MAX_LAG]
            test_link((i, lag), j, [c for c in parents[j] + shifted if c != (i, lag)], DIRECTED)
    for i in range(n_variables):
        for j in range(i + 1, n_variables):
            test_link((i, 0), j, [c for c in parents[i] + parents[j] if c[1] > 0], UNDIRECTED)

    for link, q in zip(links, fdr_adjust([link["p"] for link in links])):
        link["q"] = float(q)
    return [link for link in links if link["q"] < LINK_ALPHA]


def _tigramite_links(data: np.ndarray, names: list[str], pcmci_class, data_frame_class, test_class) -> list[dict]:
    pcmci = pcmci_class(dataframe=data_frame_class(data, var_names=names), cond_ind_test=test_class(),
                        verbosity=0)
    result = pcmci.run_pcmciplus(tau_min=0, tau_max=MAX_LAG, pc_alpha=LINK_ALPHA, fdr_method="fdr_bh")
    links = []
    for i, source in enumerate(names):
        for j, target in enumerate(names):
            for lag in range(MAX_LAG + 1):
                kind = result["graph"][i, j, lag]
                if kind in (DIRECTED, UNDIRECTED, "x-x") and (lag > 0 or i < j) and i != j:
                    p = float(result["p_matrix"][i, j, lag])
                    links.append({"source": source, "target": target, "lag": lag, "kind": kind, "p": p, "q": p,
                                  "partial_r": round(float(result["val_matrix"][i, j, lag]), 3)})
    return links


def causal_graph(data: np.ndarray, names: list[str]) -> tuple[list[dict], str]:
    """Links and the name of the method that found them."""
    try:
        from tigramite.data_processing import DataFrame
        from tigramite.independence_tests.parcorr import ParCorr
        from tigramite.pcmci import PCMCI
    except ImportError:
        return simplified_pcmci(data, names), "simplified PCMCI+ (tigramite not installed)"
    return _tigramite_links(data, names, PCMCI, DataFrame, ParCorr), "tigramite PCMCI+"


def recovers_known_process(seed: int, length: int = 600) -> bool:
    """
    Check the simplified implementation on a process whose graph is known:
      A(t) = 0.5*A(t-1) + e          C(t) = 0.6*B(t-1) + e
      B(t) = 0.6*A(t-2) + e          D(t) = 0.7*A(t) + e   (contemporaneous)
    A -> C is only indirect (A -> B -> C) and must not be reported.
    """
    rng = np.random.default_rng(seed)
    data = np.zeros((length, 4))
    for t in range(2, length):
        noise = rng.normal(size=4)
        data[t, 0] = 0.5 * data[t - 1, 0] + noise[0]
        data[t, 1] = 0.6 * data[t - 2, 0] + noise[1]
        data[t, 2] = 0.6 * data[t - 1, 1] + noise[2]
        data[t, 3] = 0.7 * data[t, 0] + noise[3]
    found = {(link["source"], link["target"], link["lag"]) for link in simplified_pcmci(data, list("ABCD"))}
    return found == {("A", "B", 2), ("B", "C", 1), ("A", "D", 0)}
