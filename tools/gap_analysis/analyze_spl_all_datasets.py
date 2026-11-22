"""Compare the group's current SPL with the 'both' variant (warm-up + authors' training scheme) against the paper, all datasets.

Usage: python analyze_spl_all_datasets.py
Convention = doc 19 / stats.py: Welch t-test from (mean, population SD ddof=0, n=30) of the group and of the paper, two-sided.
Holm is applied separately for each variant over its 30 SPL cells (10 datasets x 3 SPL strategies).
Paired columns compare 'both' with the current SPL on the same seeds (same split, same init): mean diff, bootstrap 95% CI, Wilcoxon p.
Writes outputs/gap_analysis/spl_factor_ablation/all_datasets_{summary.md,summary.csv}.
"""
import json, csv
from pathlib import Path
import numpy as np
from scipy import stats

PROJ = Path(__file__).resolve().parents[2]
OUT = PROJ / "outputs/gap_analysis/spl_factor_ablation"
ORDER = ["no_curriculum", "ddcl_density", "ddcl_point", "self_paced", "sp_ddcl_density", "sp_ddcl_point"]
PAPER_MEAN = {  # dynamic-ddcl.pdf Table 1 (p.8) and Table 2 (p.9)
 "breast_cancer_diagnostic": [96.232, 96.594, 97.319, 96.304, 96.739, 97.319],
 "cancer": [94.955, 96.852, 96.574, 95.586, 96.204, 96.667],
 "haberman": [65.833, 69.167, 67.222, 64.861, 69.028, 68.056],
 "liver": [69.048, 68.214, 69.524, 68.095, 69.048, 69.762],
 "pima": [71.803, 72.732, 71.803, 70.929, 72.186, 72.350],
 "new_thyroid": [93.137, 95.490, 94.118, 94.902, 96.078, 93.725],
 "isolet": [96.232, 96.283, 96.162, 95.912, 96.121, 96.040],
 "optical_digits": [98.170, 98.235, 98.257, 98.344, 98.355, 98.169],
 "clean1": [91.316, 91.966, 92.393, 92.456, 92.222, 93.846],
 "banknote": [99.879, 99.913, 99.942, 99.939, 99.884, 99.884]}
PAPER_SD = {
 "breast_cancer_diagnostic": [2.442, 2.673, 2.953, 2.185, 3.062, 2.293],
 "cancer": [3.993, 2.658, 3.100, 3.789, 2.999, 2.526],
 "haberman": [8.898, 10.353, 9.424, 8.785, 10.741, 10.054],
 "liver": [6.477, 9.052, 6.098, 8.347, 9.237, 8.337],
 "pima": [6.658, 5.933, 5.460, 5.131, 6.468, 5.967],
 "new_thyroid": [5.280, 5.409, 5.683, 4.488, 4.882, 6.609],
 "isolet": [0.464, 0.872, 0.495, 0.654, 0.738, 0.752],
 "optical_digits": [0.790, 0.703, 0.696, 0.701, 0.711, 0.822],
 "clean1": [4.359, 5.489, 5.063, 3.946, 4.160, 3.077],
 "banknote": [0.309, 0.261, 0.217, 0.227, 0.296, 0.371]}
DS_NAME = {"breast_cancer_diagnostic": "Breast Cancer (D)", "cancer": "Cancer", "haberman": "Haberman", "liver": "Liver",
           "pima": "Pima", "new_thyroid": "New-Thyroid", "isolet": "ISOLET", "optical_digits": "Optical Digits",
           "clean1": "Clean1", "banknote": "Banknote"}
S_NAME = {"self_paced": "Self-Paced", "sp_ddcl_density": "SP DDCL-Density", "sp_ddcl_point": "SP DDCL-Point"}


def welch(m1, s1, m2, s2, n=30):
    se = np.sqrt(s1 ** 2 / n + s2 ** 2 / n)
    if se == 0:
        return np.nan
    t = (m1 - m2) / se
    df = (s1 ** 2 / n + s2 ** 2 / n) ** 2 / ((s1 ** 2 / n) ** 2 / (n - 1) + (s2 ** 2 / n) ** 2 / (n - 1))
    return 2 * stats.t.sf(abs(t), df)


def holm(p):
    p = np.asarray(p, float); m = len(p); idx = np.argsort(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(idx):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def load(d, ds, strat):
    out = {}
    for f in Path(d).glob(f"{ds}_{strat}_s*/metrics.json"):
        m = json.loads(f.read_text()); out[m["seed"]] = (100 * m["test_accuracy"], m.get("total_optimizer_steps"))
    return out


def both_dir(ds):
    if ds == "optical_digits":
        return PROJ / "outputs/gap_analysis/spl_author_intended/optical_digits_default"
    return OUT / "both" / f"{ds}_default"


def paired(a, b, rng):
    ks = sorted(set(a) & set(b)); x = np.array([a[k][0] - b[k][0] for k in ks])
    if not np.any(x != 0):
        return 0.0, 0.0, 0.0, 1.0
    bs = rng.choice(x, (5000, len(x))).mean(1)
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), stats.wilcoxon(x).pvalue


def main():
    rng = np.random.default_rng(0); rows = []
    for ds in DS_NAME:
        for s in S_NAME:
            i = ORDER.index(s); pm, ps = PAPER_MEAN[ds][i], PAPER_SD[ds][i]
            cur, new = load(PROJ / "outputs/single_model", ds, s), load(both_dir(ds), ds, s)
            if len(new) == 0:
                continue
            ac = np.array([v[0] for v in cur.values()]); an = np.array([v[0] for v in new.values()])
            d, lo, hi, pw = paired(new, cur, rng)
            rows.append(dict(ds=ds, strat=s, paper=pm, paper_sd=ps, n_cur=len(ac), cur=ac.mean(), cur_sd=ac.std(),
                             d_cur=ac.mean() - pm, p_cur=welch(ac.mean(), ac.std(), pm, ps),
                             n_new=len(an), new=an.mean(), new_sd=an.std(), d_new=an.mean() - pm,
                             p_new=welch(an.mean(), an.std(), pm, ps), paired_d=d, paired_lo=lo, paired_hi=hi, paired_p=pw,
                             steps_cur=np.mean([v[1] for v in cur.values()]), steps_new=np.mean([v[1] for v in new.values()])))
    for key in ("cur", "new"):
        ps_ = [r[f"p_{key}"] if not np.isnan(r[f"p_{key}"]) else 1.0 for r in rows]
        for r, h in zip(rows, holm(ps_)):
            r[f"holm_{key}"] = h
    f = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
    star = lambda p: " *" if p < 0.05 else ""
    md = ["# SPL: hiện tại so với 'đổi cả 2' (warm-up + cách huấn luyện của tác giả), so với paper\n",
          "Δ = nhóm − paper (điểm %). p = Welch hai phía từ (TB, σ tổng thể, n = 30) của hai bên, cùng quy ước doc 19. "
          "\\* = p < 0,05 trước hiệu chỉnh. **Holm** = p sau hiệu chỉnh Holm trên 30 ô SPL của mỗi biến thể. "
          "Cột cuối: hiệu ghép cặp 'cả 2' − hiện tại trên cùng seed, KTC bootstrap 95%, p Wilcoxon. Bước = số lần cập nhật trọng số TB.\n",
          "| Tập | Chiến lược | Paper | Hiện tại | Δ | p | Holm | Đổi cả 2 | Δ | p | Holm | Cả 2 − hiện tại [KTC], p | Bước: hiện tại → cả 2 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        hb = lambda h: f"**{f(h)}**" if h < 0.05 else f(h)
        md.append(f"| {DS_NAME[r['ds']]} | {S_NAME[r['strat']]} | {r['paper']:.2f} | {r['cur']:.2f} ± {r['cur_sd']:.2f} | "
                  f"{r['d_cur']:+.2f} | {f(r['p_cur'])}{star(r['p_cur'])} | {hb(r['holm_cur'])} | "
                  f"{r['new']:.2f} ± {r['new_sd']:.2f} | {r['d_new']:+.2f} | {f(r['p_new'])}{star(r['p_new'])} | {hb(r['holm_new'])} | "
                  f"{r['paired_d']:+.2f} [{r['paired_lo']:+.2f}, {r['paired_hi']:+.2f}], p={f(r['paired_p'])} | "
                  f"{r['steps_cur']:.0f} → {r['steps_new']:.0f} |")
    n = len(rows)
    sig = lambda k, t: sum(1 for r in rows if (r[k] < t if not np.isnan(r[k]) else False))
    md += ["", f"**Tổng kết ({n} ô SPL):** p thô < 0,05: hiện tại {sig('p_cur', .05)}, cả 2 {sig('p_new', .05)}. "
               f"Sau Holm < 0,05: hiện tại {sig('holm_cur', .05)}, cả 2 {sig('holm_new', .05)}. "
               f"|Δ| trung bình: hiện tại {np.mean([abs(r['d_cur']) for r in rows]):.2f}, cả 2 {np.mean([abs(r['d_new']) for r in rows]):.2f}. "
               f"Ô mà p tăng khi đổi cả 2: {sum(1 for r in rows if r['p_new'] > r['p_cur'])}/{n}."]
    (OUT / "all_datasets_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with open(OUT / "all_datasets_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("\n".join(md))


if __name__ == "__main__":
    main()
