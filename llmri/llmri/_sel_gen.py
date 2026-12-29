# Generated from sel/llmri.sel by src/lower_sel.py through sel2metal AST-to-AST symbolic autodiff IR.
# Do not edit by hand; edit sel/llmri.sel and re-run `python3 src/lower_sel.py`.
import numpy as np


def s_erf(a):
    a_arr = np.asarray(a, dtype=np.float64)
    sg = np.where(a_arr >= 0.0, 1.0, -1.0)
    x = np.abs(a_arr)
    t = 1.0 / (1.0 + 0.3275911 * np.minimum(x, 4.0))
    poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
    res = sg * (1.0 - poly * np.exp(-np.minimum(x, 4.0) ** 2))
    res = np.where(x >= 4.0, sg, res)
    return float(res) if np.ndim(a) == 0 else res


def gelu_f_df(u):
    t0 = (0.5 * u)
    t1 = (u / 1.4142135623730951)
    t2 = s_erf(t1)
    t3 = (1.0 + t2)
    t4 = (t0 * t3)
    t5 = (1.0 / 1.4142135623730951)
    t6 = (t1 * t1)
    t7 = (-t6)
    t8 = np.exp(t7)
    t9 = (1.1283791670955126 * t8)
    t10 = (t5 * t9)
    t11 = (0.5 * t3)
    t12 = (t10 * t0)
    t13 = (t11 + t12)
    return (t4, t13,)


def silu_f_df(u):
    t0 = (-u)
    t1 = np.exp(t0)
    t2 = (1.0 + t1)
    t3 = (u / t2)
    t4 = (-1.0)
    t5 = (t1 * t4)
    t6 = (t2 * t2)
    t7 = (1.0 / t2)
    t8 = (t5 * u)
    t9 = (t8 / t6)
    t10 = (t7 - t9)
    return (t3, t10,)


def swiglu_f_df(g, u):
    t0 = (-g)
    t1 = np.exp(t0)
    t2 = (1.0 + t1)
    t3 = (g / t2)
    t4 = (t3 * u)
    t5 = (-1.0)
    t6 = (t5 * t1)
    t7 = (t2 * t2)
    t8 = (1.0 / t2)
    t9 = (t6 * g)
    t10 = (t9 / t7)
    t11 = (t8 - t10)
    t12 = (t11 * u)
    return (t4, t12, t3,)


def rope_pair_f_df(x0, x1, c, s):
    t0 = (c * x0)
    t1 = (s * x1)
    t2 = (t0 - t1)
    t3 = (-s)
    t4 = (c * x1)
    t5 = (s * x0)
    t6 = (t5 + t4)
    return (t2, c, t3, t6, s, c,)


def norm_elem_f(x, mu, inv_std, w, b):
    t0 = (x - mu)
    t1 = (t0 * inv_std)
    t2 = (t1 * w)
    t3 = (t2 + b)
    return (t3,)


def norm_vjp_f(x, mu, inv_std, w, g, mean_gw, mean_gwx, is_ln):
    t0 = (g * w)
    t1 = (is_ln * mean_gw)
    t2 = (t0 - t1)
    t3 = (is_ln * mu)
    t4 = (x - t3)
    t5 = (inv_std * inv_std)
    t6 = (t4 * t5)
    t7 = (t6 * mean_gwx)
    t8 = (t2 - t7)
    t9 = (t8 * inv_std)
    return (t9,)


def intervene_f_df(h, scale, offset, mask, cval, steer):
    t0 = (1.0 - mask)
    t1 = (h * scale)
    t2 = (t1 + offset)
    t3 = (t0 * t2)
    t4 = (cval * mask)
    t5 = (t3 + t4)
    t6 = (t5 + steer)
    t7 = np.maximum((-10000.0), t6)
    t8 = np.minimum(10000.0, t7)
    t9 = (t0 * scale)
    t10 = np.where(t6 < (-10000.0), 1.0, 0.0)
    t11 = np.where((-10000.0) == t6, 1.0, 0.0)
    t12 = (t11 * 0.5)
    t13 = (t10 + t12)
    t14 = (1.0 - t13)
    t15 = (t9 * t14)
    t16 = np.where(10000.0 < t7, 1.0, 0.0)
    t17 = np.where(10000.0 == t7, 1.0, 0.0)
    t18 = (0.5 * t17)
    t19 = (t16 + t18)
    t20 = (1.0 - t19)
    t21 = (t15 * t20)
    return (t8, t21,)


def attn_prob_f(score, max_score, inv_denom):
    t0 = (score - max_score)
    t1 = np.exp(t0)
    t2 = (t1 * inv_denom)
    return (t2,)


def attn_score_vjp_f(prob, dprob, dot_p_dp, inv_sqrt_dk):
    t0 = (dprob - dot_p_dp)
    t1 = (t0 * prob)
    t2 = (t1 * inv_sqrt_dk)
    return (t2,)


def kl_term_f(p_base, log_p_base, log_p_int):
    t0 = (log_p_base - log_p_int)
    t1 = (t0 * p_base)
    return (t1,)
