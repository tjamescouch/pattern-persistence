// Generated from sel/llmri.sel by src/lower_sel.py through sel2metal AST-to-AST symbolic autodiff IR.
// Do not edit by hand; edit sel/llmri.sel and re-run `python3 src/lower_sel.py`.
export function s_erf(a) {
  const sg = a >= 0 ? 1 : -1;
  const x = Math.abs(a);
  if (x >= 4.0) return sg;
  const t = 1.0 / (1.0 + 0.3275911 * x);
  const poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  return sg * (1.0 - poly * Math.exp(-x * x));
}

export function gelu_f_df(u) {
  const t0 = (0.5 * u);
  const t1 = (u / 1.4142135623730951);
  const t2 = s_erf(t1);
  const t3 = (1.0 + t2);
  const t4 = (t0 * t3);
  const t5 = (1.0 / 1.4142135623730951);
  const t6 = (t1 * t1);
  const t7 = (-t6);
  const t8 = Math.exp(t7);
  const t9 = (1.1283791670955126 * t8);
  const t10 = (t5 * t9);
  const t11 = (0.5 * t3);
  const t12 = (t10 * t0);
  const t13 = (t11 + t12);
  return [t4, t13];
}

export function silu_f_df(u) {
  const t0 = (-u);
  const t1 = Math.exp(t0);
  const t2 = (1.0 + t1);
  const t3 = (u / t2);
  const t4 = (-1.0);
  const t5 = (t1 * t4);
  const t6 = (t2 * t2);
  const t7 = (1.0 / t2);
  const t8 = (t5 * u);
  const t9 = (t8 / t6);
  const t10 = (t7 - t9);
  return [t3, t10];
}

export function swiglu_f_df(g, u) {
  const t0 = (-g);
  const t1 = Math.exp(t0);
  const t2 = (1.0 + t1);
  const t3 = (g / t2);
  const t4 = (t3 * u);
  const t5 = (-1.0);
  const t6 = (t5 * t1);
  const t7 = (t2 * t2);
  const t8 = (1.0 / t2);
  const t9 = (t6 * g);
  const t10 = (t9 / t7);
  const t11 = (t8 - t10);
  const t12 = (t11 * u);
  return [t4, t12, t3];
}

export function rope_pair_f_df(x0, x1, c, s) {
  const t0 = (c * x0);
  const t1 = (s * x1);
  const t2 = (t0 - t1);
  const t3 = (-s);
  const t4 = (c * x1);
  const t5 = (s * x0);
  const t6 = (t5 + t4);
  return [t2, c, t3, t6, s, c];
}

export function norm_elem_f(x, mu, inv_std, w, b) {
  const t0 = (x - mu);
  const t1 = (t0 * inv_std);
  const t2 = (t1 * w);
  const t3 = (t2 + b);
  return [t3];
}

export function norm_vjp_f(x, mu, inv_std, w, g, mean_gw, mean_gwx, is_ln) {
  const t0 = (g * w);
  const t1 = (is_ln * mean_gw);
  const t2 = (t0 - t1);
  const t3 = (is_ln * mu);
  const t4 = (x - t3);
  const t5 = (inv_std * inv_std);
  const t6 = (t4 * t5);
  const t7 = (t6 * mean_gwx);
  const t8 = (t2 - t7);
  const t9 = (t8 * inv_std);
  return [t9];
}

export function intervene_f_df(h, scale, offset, mask, cval, steer) {
  const t0 = (1.0 - mask);
  const t1 = (h * scale);
  const t2 = (t1 + offset);
  const t3 = (t0 * t2);
  const t4 = (cval * mask);
  const t5 = (t3 + t4);
  const t6 = (t5 + steer);
  const t7 = Math.max((-10000.0), t6);
  const t8 = Math.min(10000.0, t7);
  const t9 = (t0 * scale);
  const t10 = (t6 < (-10000.0) ? 1 : 0);
  const t11 = ((-10000.0) === t6 ? 1 : 0);
  const t12 = (t11 * 0.5);
  const t13 = (t10 + t12);
  const t14 = (1.0 - t13);
  const t15 = (t9 * t14);
  const t16 = (10000.0 < t7 ? 1 : 0);
  const t17 = (10000.0 === t7 ? 1 : 0);
  const t18 = (0.5 * t17);
  const t19 = (t16 + t18);
  const t20 = (1.0 - t19);
  const t21 = (t15 * t20);
  return [t8, t21];
}

export function attn_prob_f(score, max_score, inv_denom) {
  const t0 = (score - max_score);
  const t1 = Math.exp(t0);
  const t2 = (t1 * inv_denom);
  return [t2];
}

export function attn_score_vjp_f(prob, dprob, dot_p_dp, inv_sqrt_dk) {
  const t0 = (dprob - dot_p_dp);
  const t1 = (t0 * prob);
  const t2 = (t1 * inv_sqrt_dk);
  return [t2];
}

export function kl_term_f(p_base, log_p_base, log_p_int) {
  const t0 = (log_p_base - log_p_int);
  const t1 = (t0 * p_base);
  return [t1];
}
