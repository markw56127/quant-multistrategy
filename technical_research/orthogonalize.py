"""
Sequential orthogonalisation — "does family X tell me anything beyond family Y?"

This is the module that separates PROBLEM A from PROBLEM B.

Each family is residualised, cross-sectionally and one date at a time, on ALL
families ahead of it in the pre-registered order:

    trend  ->  reversal  ->  volatility  ->  volume  ->  shape

The incremental IC of the residualised family answers the only question that
matters once you know the indicators are collinear: *after the established
effects have taken what is theirs, is there anything left?*

Why the order is pre-registered
-------------------------------
The answer depends on the order — whichever family goes first is credited with
everything it shares with the others. So the order is fixed in config.yaml by
strength of prior in the literature, most-established first, which makes it the
CONSERVATIVE choice: speculative families (volume, shape) must earn their keep
beyond documented ones (trend, reversal), never the reverse. Reordering to
flatter a result would be exactly the sin `sector_rotation` logged three of.

The statistical point that makes this work
------------------------------------------
The regressors are severely collinear — VIFs in the hundreds. That makes the
COEFFICIENTS unidentified: "how much weight does RSI get" has no stable answer.
But the PROJECTION onto their column space is unique regardless, so the
RESIDUAL is well-defined even when the coefficients are not. That is the whole
trick: we never ask which indicator matters (unanswerable under collinearity),
only whether the span of one family adds anything to the span of another
(perfectly well-posed). `np.linalg.pinv` returns the least-norm solution and
the correct projection.

And the limit, stated plainly
-----------------------------
Orthogonalisation cannot create information. If the residual of `shape` on
trend+reversal has no IC, the honest conclusion is that shape carries nothing
incremental — not that a cleverer rotation is needed. A residual is a
statistically independent direction; whether it is an INFORMATIVE direction is
an empirical question with a real chance of answering "no". That answer is the
deliverable, not a failure of method.
"""

from pathlib import Path
from typing import Dict, List

import _console  # noqa: F401  -- forces UTF-8 stdout; see module docstring

import numpy as np
import pandas as pd
from loguru import logger

HERE = Path(__file__).resolve().parent


def _rank_norm(panel: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """Cross-sectional rank to [-0.5, +0.5], per date. Heavy tails handled."""
    return panel.groupby("date")[cols].rank(pct=True) - 0.5


def residualise_families(
    panel: pd.DataFrame, families: Dict[str, List[str]], order: List[str],
) -> pd.DataFrame:
    """
    Return a panel of residualised indicators, family by family, in `order`.

    The first family passes through unchanged (nothing precedes it). Every
    later family is replaced by its cross-sectional residual on the union of
    all prior families' RAW (rank-normalised) columns.

    Residualising on the raw prior columns rather than on the already-residual
    ones is deliberate: the span is identical either way, and using raw columns
    keeps each step's regressor set interpretable.
    """
    present = {f: [c for c in members if c in panel.columns]
               for f, members in families.items()}
    order = [f for f in order if present.get(f)]

    ranked = _rank_norm(panel, [c for f in order for c in present[f]])
    ranked["date"] = panel["date"].values

    out = pd.DataFrame(index=panel.index)
    out["date"] = panel["date"].values

    prior: List[str] = []
    for fam in order:
        cur = present[fam]
        if not prior:
            for c in cur:
                out[f"{c}__orth"] = ranked[c]
            logger.info(f"  {fam:<11} {len(cur):>2} indicators — passthrough (first)")
            prior += cur
            continue

        resid = pd.Series(np.nan, index=panel.index, dtype=float)
        res_block = pd.DataFrame(np.nan, index=panel.index, columns=cur, dtype=float)

        for _, idx in ranked.groupby("date").groups.items():
            block = ranked.loc[idx]
            X = block[prior].to_numpy(dtype=float)
            Y = block[cur].to_numpy(dtype=float)

            ok = np.isfinite(X).all(axis=1) & np.isfinite(Y).any(axis=1)
            if ok.sum() < len(prior) + 10:
                continue
            Xo = np.column_stack([np.ones(ok.sum()), X[ok]])
            Yo = np.nan_to_num(Y[ok], nan=0.0)

            # pinv: the projection is unique even though the coefficients are
            # not, which is exactly what collinearity does and does not break.
            beta = np.linalg.pinv(Xo) @ Yo
            R = Yo - Xo @ beta
            R[~np.isfinite(Y[ok])] = np.nan
            res_block.loc[np.asarray(idx)[ok], cur] = R

        for c in cur:
            out[f"{c}__orth"] = res_block[c]

        # How much of this family did the prior families already explain?
        raw_var = ranked.loc[:, cur].var().mean()
        res_var = res_block.var().mean()
        absorbed = 1.0 - (res_var / raw_var if raw_var > 0 else np.nan)
        logger.info(f"  {fam:<11} {len(cur):>2} indicators — "
                    f"{absorbed:.0%} of variance absorbed by "
                    f"[{', '.join(order[:order.index(fam)])}]")
        prior += cur

    return out


def report(
    panel: pd.DataFrame, cfg: dict, target: str, nw_lags: int,
) -> pd.DataFrame:
    """
    Incremental IC per family, before and after orthogonalisation.

    The column that matters is `orth_dev_t`: the t-stat of the family AFTER
    everything ahead of it has taken its share. A family with a big raw IC and
    a dead orthogonal IC is a rotation of its predecessors — the single most
    likely outcome for most of these, and worth stating with a number.
    """
    from ic_study import ic_series, newey_west_t  # noqa: PLC0415

    fam_cfg = cfg["families"]
    order = cfg["orthogonalisation"]["order"]
    oos = cfg["oos_start"]

    print(f"\n{'=' * 78}")
    print(f"SEQUENTIAL ORTHOGONALISATION — target={target}")
    print(f"order: {' -> '.join(order)}   (pre-registered, literature-prior)")
    print(f"{'=' * 78}")

    orth = residualise_families(panel, fam_cfg, order)
    orth[target] = panel[target].values

    rows = []
    for fam in order:
        members = [c for c in fam_cfg[fam] if c in panel.columns]
        if not members:
            continue

        # Family composite: equal-weight over rank-normalised members, raw...
        raw = _rank_norm(panel, members).mean(axis=1)
        raw_p = pd.DataFrame({"date": panel["date"].values, "f": raw.values,
                              target: panel[target].values})
        raw_ic = ic_series(raw_p, "f", target)

        # ...and the same composite over the ORTHOGONALISED members.
        ocols = [f"{c}__orth" for c in members if f"{c}__orth" in orth.columns]
        oc = orth[ocols].mean(axis=1)
        orth_p = pd.DataFrame({"date": panel["date"].values, "f": oc.values,
                               target: panel[target].values})
        orth_ic = ic_series(orth_p, "f", target)

        def split(s: pd.Series):
            return (s[s.index < oos], s[s.index >= oos]) if oos else (s, pd.Series(dtype=float))

        rd, ro = split(raw_ic)
        od, oo = split(orth_ic)
        rows.append({
            "family": fam,
            "raw_dev_ic": rd.mean(), "raw_dev_t": newey_west_t(rd, nw_lags),
            "orth_dev_ic": od.mean(), "orth_dev_t": newey_west_t(od, nw_lags),
            "orth_oos_ic": oo.mean() if len(oo) else np.nan,
            "retained": (abs(od.mean()) / abs(rd.mean())
                         if rd.mean() not in (0, np.nan) and abs(rd.mean()) > 1e-9
                         else np.nan),
        })

    df = pd.DataFrame(rows).set_index("family")
    fi = cfg["bars"]["family_informative"]
    bar, keep_bar = fi["dev_ic_t_min"], fi["min_retained"]

    def verdict_for(r: pd.Series) -> str:
        """
        Significance AND effect size, never significance alone.

        A family must clear the t-bar *and* retain at least `min_retained` of
        its raw IC magnitude. The retention floor exists because
        orthogonalising on noisily-measured regressors under-removes the
        common factor, so a pure duplicate can still post a significant
        residual (see config.yaml under `min_retained`). 'rotation (partial)'
        is that case made explicit rather than rounded to 'incremental'.
        """
        sig = abs(r["orth_dev_t"]) >= bar
        kept = r["retained"]
        if sig and (not np.isfinite(kept) or kept >= keep_bar):
            return "incremental"
        if sig:
            return "rotation(part)"
        if abs(r["raw_dev_t"]) >= bar:
            return "rotation"
        return "nothing"

    print(f"\n  {'family':<12}{'raw IC':>9}{'raw t':>8}{'orth IC':>9}"
          f"{'orth t':>8}{'kept':>7}{'OOS IC':>9}{'VERDICT':>15}")
    for fam, r in df.iterrows():
        verdict = verdict_for(r)
        print(f"  {fam:<12}{r['raw_dev_ic']:>+9.4f}{r['raw_dev_t']:>+8.2f}"
              f"{r['orth_dev_ic']:>+9.4f}{r['orth_dev_t']:>+8.2f}"
              f"{r['retained']:>6.0%}{r['orth_oos_ic']:>+9.4f}{verdict:>15}")

    df["verdict"] = [verdict_for(r) for _, r in df.iterrows()]

    print(f"\n  incremental    = genuinely adds a direction: |orth t| >= {bar}")
    print(f"                   AND keeps >= {keep_bar:.0%} of its raw IC.")
    print(f"  rotation(part) = statistically significant residual but most of")
    print(f"                   the effect is gone. Treat as redundant: the")
    print(f"                   surviving sliver is what errors-in-variables")
    print(f"                   leaves behind when the earlier families measure")
    print(f"                   their factor with noise, not a new signal.")
    print(f"  rotation       = raw power, nothing the earlier families lacked.")
    print(f"  nothing        = no predictive power to begin with.")

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    df.to_csv(out / f"orthogonalisation_{target}.csv")
    return df
