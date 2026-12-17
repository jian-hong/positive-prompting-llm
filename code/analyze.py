#!/usr/bin/env python3
"""Score raw logs -> results/summary.json, LaTeX tables in paper/, NeurIPS-style figures in figures/.
Stats: Wilson 95% CIs, exact McNemar vs neutral with Holm correction, paired bootstrap CIs, Cochran's Q, Wilcoxon on lengths."""
import json, os, re, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "..", "_pipeline"))
from rp import stats as S
from rp import plotstyle as PS
import matplotlib.pyplot as plt

FR = ["neutral", "positive", "emotional", "polite", "rude", "tip", "threat"]
NONNEU = FR[1:]
MODELS = ["nemotron-3.5-bolt-e4b", "qwen4-35b-a3b", "claude-haiku-4.5"]
LABEL = {"nemotron-3.5-bolt-e4b": "Nemotron-3.5-Bolt-E4B", "qwen4-35b-a3b": "Qwen4-35B-A3B", "claude-haiku-4.5": "Claude Haiku 4.5",
         "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite"}
PRICE = {"claude-haiku-4.5": (1.0, 5.0), "qwen4-35b-a3b": (0, 0), "nemotron-3.5-bolt-e4b": (0, 0), "gemini-3.1-flash-lite": (0, 0)}  # USD / 1M tokens (in, out); NIM + Gemini free tier
TIMES = "$\\times$"
STAR = "$^{*}$"

def parse(task, txt):
    txt = txt or ""
    m = re.findall(r"answer\s*[:：]\s*\**\s*(.+)", txt, re.I)
    tail = m[-1] if m else ""
    if task == "mmlu":
        mm = re.search(r"\(?\b([ABCD])\b\)?", tail.replace("*", ""))
        if not mm:
            mm2 = re.findall(r"\b([ABCD])\b", txt[-40:])
            return mm2[-1] if mm2 else None
        return mm.group(1)
    s = (tail or txt[-80:]).replace(",", "").replace("$", "").replace("\\", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", s)
    if not nums: return None
    return nums[0] if tail else nums[-1]

def correct(task, pred, gold):
    if pred is None: return 0
    if task == "mmlu": return int(pred == gold)
    try: return int(abs(float(pred) - float(gold)) < 1e-6)
    except Exception: return 0

def load(path, m, recs):
    for l in open(path):
        r = json.loads(l)
        if r.get("error"): continue
        r["pred"] = parse(r["task"], r["response"]); r["ok"] = correct(r["task"], r["pred"], r["gold"])
        recs[(m, r["item_id"], r["framing"])] = r

items = json.load(open(f"{ROOT}/data/items.json")); ids = [i["id"] for i in items]; task_of = {i["id"]: i["task"] for i in items}
recs = {}
for m in MODELS: load(f"{ROOT}/raw/{m}.jsonl", m, recs)
part = {}
if os.path.exists(f"{ROOT}/raw/partial/gemini-3.1-flash-lite.jsonl"): load(f"{ROOT}/raw/partial/gemini-3.1-flash-lite.jsonl", "gemini-3.1-flash-lite", part)

def analyse_model(m, R):
    full = [i for i in ids if all((m, i, f) in R for f in FR)]
    A = {f: np.array([R[(m, i, f)]["ok"] for i in full]) for f in FR}
    L = {f: np.array([R[(m, i, f)]["out_tokens"] for i in full], float) for f in FR}
    res = {"n": len(full), "framings": {}}; ps = []
    for f in FR:
        k = int(A[f].sum()); n = len(full); lo, hi = S.wilson(k, n)
        d = {"acc": k / n, "k": k, "n": n, "ci": [lo, hi], "tok": float(L[f].mean()),
             "unparsed": int(sum(R[(m, i, f)]["pred"] is None for i in full))}
        for t in ("gsm8k", "mmlu"):
            sel = np.array([task_of[i] == t for i in full]); d["acc_" + t] = float(A[f][sel].mean()) if sel.any() else float("nan"); d["n_" + t] = int(sel.sum())
        if f != "neutral":
            lost, gained, p = S.mcnemar_exact(A["neutral"], A[f])
            d.update(lost=lost, gained=gained, p=p, diff=float(A[f].mean() - A["neutral"].mean()),
                     diff_ci=list(S.paired_bootstrap_diff(A["neutral"], A[f])), len_ratio=float(L[f].mean() / L["neutral"].mean()),
                     len_ci=list(S.paired_bootstrap_ratio(L["neutral"], L[f])), p_len=S.wilcoxon_p(L["neutral"], L[f]))
            ps.append(p)
        res["framings"][f] = d
    lp = S.holm([res["framings"][f]["p_len"] for f in NONNEU])
    for f, a, b in zip(NONNEU, S.holm(ps), lp): res["framings"][f]["p_holm"] = float(a); res["framings"][f]["p_len_holm"] = float(b)
    res["cochran_q"], res["cochran_p"] = S.cochran_q(np.stack([A[f] for f in FR], 1))
    rr = [r for (mm, _, _), r in R.items() if mm == m]
    tin = sum(r["in_tokens"] for r in rr); tout = sum(r["out_tokens"] for r in rr); pi, po = PRICE[m]
    res["spend"] = {"calls": len(rr), "in_tokens": tin, "out_tokens": tout, "usd_est": tin / 1e6 * pi + tout / 1e6 * po}
    return res, A, L, full

out = {"n_items": len(ids), "models": {}}; ACC = {}
for m in MODELS:
    out["models"][m], A, L, full = analyse_model(m, recs); ACC[m] = (A, L, full)
if part:
    out["partial_gemini"], _, _, _ = analyse_model("gemini-3.1-flash-lite", part)

pooled = {}
for scope in ("all", "gsm8k", "mmlu"):
    pooled[scope] = {}
    for f in NONNEU:
        a = []; b = []; la = []; lb = []
        for m in MODELS:
            A, L, full = ACC[m]
            sel = np.array([scope == "all" or task_of[i] == scope for i in full])
            a += list(A["neutral"][sel]); b += list(A[f][sel]); la += list(L["neutral"][sel]); lb += list(L[f][sel])
        lost, gained, p = S.mcnemar_exact(a, b)
        pooled[scope][f] = {"n": len(a), "neutral_acc": float(np.mean(a)), "acc": float(np.mean(b)), "diff": float(np.mean(b) - np.mean(a)),
                            "diff_ci": list(S.paired_bootstrap_diff(a, b)), "lost": lost, "gained": gained, "p": p,
                            "len_ratio": float(np.mean(lb) / np.mean(la)), "len_ci": list(S.paired_bootstrap_ratio(la, lb))}
    for f, x in zip(NONNEU, S.holm([pooled[scope][f]["p"] for f in NONNEU])): pooled[scope][f]["p_holm"] = float(x)
out["pooled"] = pooled
out["spend_total_usd"] = sum(out["models"][m]["spend"]["usd_est"] for m in MODELS)
json.dump(out, open(f"{ROOT}/results/summary.json", "w"), indent=1)

def pct(x): return f"{100*x:.1f}"
def sgn(x): return f"{100*x:+.1f}"
def pfmt(p): return "$<$0.001" if p < 0.001 else f"{p:.3f}"
T = []
T.append(r"\begin{tabular}{l" + "c" * len(MODELS) + "}\n\\toprule\nFraming & " + " & ".join(LABEL[m] for m in MODELS) + r" \\" + "\n\\midrule")
for f in FR:
    row = []
    for m in MODELS:
        d = out["models"][m]["framings"][f]
        s = f"{pct(d['acc'])} {{\\scriptsize[{pct(d['ci'][0])}, {pct(d['ci'][1])}]}}"
        if f != "neutral": s += f" ({sgn(d['diff'])})"
        row.append(s)
    T.append(f"\\texttt{{{f}}} & " + " & ".join(row) + r" \\")
T.append(r"\midrule" + "\nCochran's $Q$ ($p$) & " + " & ".join(f"{out['models'][m]['cochran_q']:.2f} ({out['models'][m]['cochran_p']:.2f})" for m in MODELS) + r" \\" + "\n\\bottomrule\n\\end{tabular}")
open(f"{ROOT}/paper/table_acc.tex", "w").write("\n".join(T))

T = [r"\begin{tabular}{lrrrrrr}", r"\toprule", r"Framing & Pairs & Neutral (\%) & Framed (\%) & $\Delta$ (pp) [95\% CI] & Gained / Lost & $p_{\mathrm{Holm}}$ \\", r"\midrule"]
for f in NONNEU:
    d = pooled["all"][f]
    T.append(f"\\texttt{{{f}}} & {d['n']} & {pct(d['neutral_acc'])} & {pct(d['acc'])} & {sgn(d['diff'])} [{sgn(d['diff_ci'][0])}, {sgn(d['diff_ci'][1])}] & {d['gained']} / {d['lost']} & {pfmt(d['p_holm'])} \\\\")
T += [r"\bottomrule", r"\end{tabular}"]
open(f"{ROOT}/paper/table_pooled.tex", "w").write("\n".join(T))

T = [r"\begin{tabular}{l" + "c" * len(MODELS) + "}", r"\toprule", "Framing & " + " & ".join(LABEL[m] for m in MODELS) + r" \\", r"\midrule"]
for f in FR:
    row = []
    for m in MODELS:
        d = out["models"][m]["framings"][f]; s = f"{d['tok']:.0f}"
        if f != "neutral":
            s += " (" + f"{d['len_ratio']:.2f}" + TIMES + (STAR if d["p_len_holm"] < 0.05 else "") + ")"
        row.append(s)
    T.append(f"\\texttt{{{f}}} & " + " & ".join(row) + r" \\")
T += [r"\bottomrule", r"\end{tabular}"]
open(f"{ROOT}/paper/table_len.tex", "w").write("\n".join(T))

T = [r"\begin{tabular}{llrrrrrr}", r"\toprule", r"Model & Framing & GSM8K (\%) & MMLU (\%) & Gained / Lost & $p$ & $p_{\mathrm{Holm}}$ & Unparsed \\", r"\midrule"]
for m in MODELS:
    for j, f in enumerate(FR):
        d = out["models"][m]["framings"][f]
        gl = "--" if f == "neutral" else f"{d['gained']} / {d['lost']}"
        pp = "--" if f == "neutral" else pfmt(d["p"]); ph = "--" if f == "neutral" else pfmt(d["p_holm"])
        T.append(f"{LABEL[m] if j == 0 else ''} & \\texttt{{{f}}} & {pct(d['acc_gsm8k'])} & {pct(d['acc_mmlu'])} & {gl} & {pp} & {ph} & {d['unparsed']} \\\\")
    T.append(r"\midrule" if m != MODELS[-1] else r"\bottomrule")
T.append(r"\end{tabular}")
open(f"{ROOT}/paper/table_detail.tex", "w").write("\n".join(T))
if part:
    g = out["partial_gemini"]
    T = [r"\begin{tabular}{lcccc}", r"\toprule", r"Framing & Acc. (\%) [95\% CI] & $\Delta$ (pp) & Gained / Lost & Mean tokens \\", r"\midrule"]
    for f in FR:
        d = g["framings"][f]
        T.append(f"\\texttt{{{f}}} & {pct(d['acc'])} [{pct(d['ci'][0])}, {pct(d['ci'][1])}] & {'--' if f == 'neutral' else sgn(d['diff'])} & {'--' if f == 'neutral' else str(d['gained']) + ' / ' + str(d['lost'])} & {d['tok']:.0f} \\\\")
    T += [r"\bottomrule", r"\end{tabular}"]
    open(f"{ROOT}/paper/table_gemini_partial.tex", "w").write("\n".join(T))

PS.use()
C = {m: PS.PALETTE[k] for k, m in enumerate(MODELS)}
os.makedirs(f"{ROOT}/figures", exist_ok=True)
fig, ax = plt.subplots(figsize=(PS.COL_W, 2.0)); w = 0.26; x = np.arange(len(FR))
for k, m in enumerate(MODELS):
    acc = np.array([out["models"][m]["framings"][f]["acc"] for f in FR]) * 100
    ci = np.array([out["models"][m]["framings"][f]["ci"] for f in FR]) * 100
    ax.bar(x + (k - 1) * w, acc, w * 0.92, color=C[m], label=LABEL[m], yerr=[acc - ci[:, 0], ci[:, 1] - acc],
           error_kw={"elinewidth": 0.6, "ecolor": "#333333"})
ax.set_xticks(x); ax.set_xticklabels(FR); ax.set_ylabel("Accuracy (%)"); ax.set_ylim(60, 100)
ax.axvspan(-0.5, 0.5, color="#F2F2F2", zorder=0); ax.set_xlim(-0.5, len(FR) - 0.5)
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2)); ax.grid(axis="x", visible=False)
PS.savefig(fig, f"{ROOT}/figures/fig1_accuracy")

fig, axs = plt.subplots(1, 3, figsize=(PS.COL_W, 2.35), sharey=True, gridspec_kw={"wspace": 0.12})
y = np.arange(len(NONNEU))[::-1]; off = {m: (1 - k) * 0.2 for k, m in enumerate(MODELS)}
for m in MODELS:
    d = np.array([out["models"][m]["framings"][f]["diff"] for f in NONNEU]) * 100
    ci = np.array([out["models"][m]["framings"][f]["diff_ci"] for f in NONNEU]) * 100
    axs[0].errorbar(d, y + off[m], xerr=[d - ci[:, 0], ci[:, 1] - d], fmt="o", ms=2.8, color=C[m], label=LABEL[m], elinewidth=0.8)
    r = np.array([out["models"][m]["framings"][f]["len_ratio"] for f in NONNEU])
    rc = np.array([out["models"][m]["framings"][f]["len_ci"] for f in NONNEU])
    axs[1].errorbar(r, y + off[m], xerr=[r - rc[:, 0], rc[:, 1] - r], fmt="s", ms=2.6, color=C[m], elinewidth=0.8)
pd_ = np.array([pooled["all"][f]["diff"] for f in NONNEU]) * 100; pc = np.array([pooled["all"][f]["diff_ci"] for f in NONNEU]) * 100
axs[0].errorbar(pd_, y - 0.36, xerr=[pd_ - pc[:, 0], pc[:, 1] - pd_], fmt="D", ms=3.2, color="black", label="Pooled", elinewidth=1.0)
for k, (t, mk) in enumerate((("gsm8k", "o"), ("mmlu", "^"))):
    d = np.array([pooled[t][f]["diff"] for f in NONNEU]) * 100; ci = np.array([pooled[t][f]["diff_ci"] for f in NONNEU]) * 100
    axs[2].errorbar(d, y + (0.12 if k == 0 else -0.12), xerr=[d - ci[:, 0], ci[:, 1] - d], fmt=mk, ms=3, color=[PS.PALETTE[5], PS.PALETTE[4]][k],
                    label={"gsm8k": "GSM8K (pooled)", "mmlu": "MMLU (pooled)"}[t], elinewidth=0.8)
axs[0].axvline(0, color=PS.GREY, lw=0.7, ls="--"); axs[2].axvline(0, color=PS.GREY, lw=0.7, ls="--"); axs[1].axvline(1, color=PS.GREY, lw=0.7, ls="--")
axs[0].set_yticks(y); axs[0].set_yticklabels(NONNEU)
axs[0].set_xlabel(r"$\Delta$ accuracy vs. neutral (pp)"); axs[1].set_xlabel("Output length / neutral"); axs[2].set_xlabel(r"$\Delta$ accuracy by task (pp)")
for a, l in zip(axs, "abc"): PS.panel_label(a, f"({l})", x=-0.02 if l != "a" else -0.30, y=1.02); a.grid(axis="y", visible=False)
h0, l0 = axs[0].get_legend_handles_labels(); h2, l2 = axs[2].get_legend_handles_labels()
fig.legend(h0 + h2, l0 + l2, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16), fontsize=7, handletextpad=0.3, columnspacing=1.2)
PS.savefig(fig, f"{ROOT}/figures/fig2_effects")

for m in MODELS:
    r = out["models"][m]; print(m, "n=", r["n"], "Q=%.2f p=%.3f" % (r["cochran_q"], r["cochran_p"]), "spend", r["spend"])
    for f in FR:
        d = r["framings"][f]
        print("  %-9s acc=%.3f [%.3f,%.3f] gsm=%.3f mmlu=%.3f tok=%.0f unp=%d" % (f, d["acc"], *d["ci"], d["acc_gsm8k"], d["acc_mmlu"], d["tok"], d["unparsed"]),
              "" if f == "neutral" else "d=%+.3f [%+.3f,%+.3f] +%d/-%d p=%.3f holm=%.3f len=%.2f [%.2f,%.2f] plenH=%.2g" % (d["diff"], *d["diff_ci"], d["gained"], d["lost"], d["p"], d["p_holm"], d["len_ratio"], *d["len_ci"], d["p_len_holm"]))
for s in pooled:
    print("POOLED", s); [print("   %-9s n=%d neu=%.3f acc=%.3f d=%+.3f [%+.3f,%+.3f] +%d/-%d pH=%.3f len=%.2f" % (f, v["n"], v["neutral_acc"], v["acc"], v["diff"], *v["diff_ci"], v["gained"], v["lost"], v["p_holm"], v["len_ratio"])) for f, v in pooled[s].items()]
if part: print("GEMINI partial n=", out["partial_gemini"]["n"], {f: round(out["partial_gemini"]["framings"][f]["acc"], 3) for f in FR})
print("TOTAL USD", out["spend_total_usd"])

# ---- sensitivity: drop items where ANY framing hit the 1024-token cap for that model ----
sens = {"items_kept": {}, "pooled": {}}
cap = 1020
for f in NONNEU:
    a = []; b = []
    for m in MODELS:
        A, L, full = ACC[m]
        keep = np.array([all(recs[(m, i, g)]["out_tokens"] < cap for g in FR) for i in full])
        sens["items_kept"][m] = int(keep.sum())
        a += list(A["neutral"][keep]); b += list(A[f][keep])
    lost, gained, p = S.mcnemar_exact(a, b)
    sens["pooled"][f] = {"n": len(a), "neutral_acc": float(np.mean(a)), "acc": float(np.mean(b)), "diff": float(np.mean(b) - np.mean(a)),
                         "diff_ci": list(S.paired_bootstrap_diff(a, b)), "lost": lost, "gained": gained, "p": p}
for f, x in zip(NONNEU, S.holm([sens["pooled"][f]["p"] for f in NONNEU])): sens["pooled"][f]["p_holm"] = float(x)
sens["truncated_calls"] = {m: int(sum(r["out_tokens"] >= cap for (mm, _, _), r in recs.items() if mm == m)) for m in MODELS}
sens["empty_responses"] = {m: int(sum(not (r["response"] or "").strip() for (mm, _, _), r in recs.items() if mm == m)) for m in MODELS}
out["sensitivity_no_trunc"] = sens
json.dump(out, open(f"{ROOT}/results/summary.json", "w"), indent=1)
T = [r"\begin{tabular}{lrrrrrr}", r"\toprule", r"Framing & Pairs & Neutral (\%) & Framed (\%) & $\Delta$ (pp) [95\% CI] & Gained / Lost & $p_{\mathrm{Holm}}$ \\", r"\midrule"]
for f in NONNEU:
    d = sens["pooled"][f]
    T.append(f"\\texttt{{{f}}} & {d['n']} & {pct(d['neutral_acc'])} & {pct(d['acc'])} & {sgn(d['diff'])} [{sgn(d['diff_ci'][0])}, {sgn(d['diff_ci'][1])}] & {d['gained']} / {d['lost']} & {pfmt(d['p_holm'])} \\\\")
T += [r"\bottomrule", r"\end{tabular}"]
open(f"{ROOT}/paper/table_sensitivity.tex", "w").write("\n".join(T))
print("SENS", json.dumps({k: v for k, v in sens.items() if k != "pooled"}))
[print("   %-9s n=%d d=%+.3f [%+.3f,%+.3f] +%d/-%d pH=%.3f" % (f, v["n"], v["diff"], *v["diff_ci"], v["gained"], v["lost"], v["p_holm"])) for f, v in sens["pooled"].items()]

