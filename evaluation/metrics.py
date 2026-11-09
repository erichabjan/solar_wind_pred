"""Lead-wise competition loss and reporting metrics."""
import numpy as np
import jax
import jax.numpy as jnp

def lead_time_scores(pred_kms, obs_kms, valid, eps=1e-6):
    """Competition score per lead time (TIMSE_implementation.pdf, sections 5-8).

    pred_kms, obs_kms, valid: (N, 72). For each lead, over the N forecasts with a
    valid observation: RMSE; 101 empirical quantiles of the observations (linear
    interpolation, numpy's default); TIMSE = sum_k (q_{k+1} - q_k) M_k / (v_max - v_min)
    with M_k the MSE over observations >= q_k; S = sqrt(RMSE * sqrt(TIMSE)).
    Quantiles depend only on observations (no gradient flows through them).
    Returns per-lead arrays (72,) and the number of valid pairs per lead.
    """
    obs = jax.lax.stop_gradient(jnp.asarray(obs_kms, jnp.float32)).T     # (72, N)
    pred = jnp.asarray(pred_kms, jnp.float32).T
    valid = jnp.asarray(valid, bool).T
    n = valid.sum(-1)
    e2 = jnp.where(valid, (obs - pred) ** 2, 0.0)
    rmse = jnp.sqrt(e2.sum(-1) / jnp.maximum(n, 1) + eps)
    s = jnp.sort(jnp.where(valid, obs, jnp.inf), axis=-1)
    pos = jnp.arange(101) / 100.0 * jnp.maximum(n - 1, 0)[:, None]        # (72, 101)
    lo = jnp.floor(pos).astype(jnp.int32)
    hi = jnp.minimum(lo + 1, jnp.maximum(n - 1, 0)[:, None])
    s_lo = jnp.take_along_axis(s, lo, -1)
    s_hi = jnp.take_along_axis(s, hi, -1)
    q = jax.lax.stop_gradient(jnp.where(n[:, None] > 0, s_lo + (pos - lo) * (s_hi - s_lo), 0.0))
    above = valid[:, None, :] & (obs[:, None, :] >= q[..., None])          # (72, 101, N)
    m = (above * e2[:, None, :]).sum(-1) / jnp.maximum(above.sum(-1), 1)
    width = q[:, 1:] - q[:, :-1]
    span = q[:, -1] - q[:, 0]
    timse = jnp.where(span > 0, (width * m[:, :-1]).sum(-1) / jnp.where(span > 0, span, 1.0), rmse ** 2)
    trmse = jnp.sqrt(timse + eps)
    score = jnp.sqrt(rmse * trmse)
    return {"score": score, "rmse": rmse, "trmse": trmse, "n": n,
            "bias": jnp.where(valid, pred - obs, 0.0).sum(-1) / jnp.maximum(n, 1)}


def competition_loss(pred_kms, obs_kms, valid):
    """Mean over lead times with >= 1 valid pair of the per-lead score (km/s). Leads
    are weighted equally, as in the competition, whatever their valid counts."""
    per = lead_time_scores(pred_kms, obs_kms, valid)
    has = per["n"] > 0
    loss = jnp.sum(jnp.where(has, per["score"], 0.0)) / jnp.maximum(has.sum(), 1)
    return loss, per


def score_summary(pred_kms, obs_kms, valid, persistence_kms):
    """The competition's reported quantities over a full evaluation set (section 9).
    Missing (non-finite) predictions are replaced by persistence, as the scorer does."""
    pred = np.where(np.isfinite(pred_kms), pred_kms, persistence_kms)
    per = jax.device_get(lead_time_scores(pred, obs_kms, valid, eps=0.0))
    err = (pred - obs_kms)[valid]
    has = per["n"] > 0        # every lead for a full split; a regime subset can leave a lead empty
    mean = lambda a, sl=slice(None): float(a[sl][has[sl]].mean()) if has[sl].any() else float("nan")
    return {"S_final": mean(per["score"]), "S_49_72": mean(per["score"], slice(48, None)),
            "rmse_mean": mean(per["rmse"]), "trmse_mean": mean(per["trmse"]),
            "bias_mean": float(err.mean()) if err.size else float("nan"), "n_pairs": int(valid.sum()),
            "S_curve": np.where(has, per["score"], np.nan), "rmse_curve": np.where(has, per["rmse"], np.nan),
            "trmse_curve": np.where(has, per["trmse"], np.nan), "n_curve": per["n"]}


