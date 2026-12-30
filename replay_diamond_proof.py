#!/usr/bin/env python3
"""
INDEPENDENT FRESH REPLAY VERIFIER FOR PROOF-CARRYING CANONICAL DIAMOND TREES
============================================================================
Walks the entire proof tree from the exact root domain:
  lo0 = [-2/pi]*48 with lo0[0] = 0.0 (p_2 >= 0, verified outward-rounded <= -2/pi)
  hi0 = [+2/pi]*48 (verified outward-rounded >= +2/pi)
  B0  = exact 120-bit mpmath upper bound on |D_q| <= 0.5 * int |W_q| dt

PROOF-CARRYING CANONICAL STATE MODE (`canonical_schema >= 2`):
  - At every `impB` record, derives the verifier's own rigorous continuous-L^2
    enclosure `B_encl` and checks STRICT containment:
        B_encl <= B_claimed <= B_parent
    Only if containment AND inertia/error checks pass does the verifier propagate
    the exact recorded canonical dyadic `B_claimed`!
  - At every `impE` record, derives the verifier's own rigorous Woodbury ellipsoid
    enclosure `[lo_encl, hi_encl]` and checks STRICT containment:
        lo_parent <= lo_claimed <= lo_encl  AND  hi_encl <= hi_claimed <= hi_parent
    Only if containment AND inertia/error checks pass does the verifier propagate
    the exact recorded canonical dyadic `[lo_claimed, hi_claimed]`!
  - For legacy files (`canonical_schema == 0`), NEVER trusts saved `B`/`lo`/`hi`;
    propagates the verifier's own derived `B_encl` / `[lo_encl, hi_encl]`.

ZERO WEAKENING OF MATHEMATICAL ACCEPTANCE CRITERIA:
  - Preserves exact outward-rounded `T_exact = nextafter(T, +inf)`.
  - Preserves full 120-bit tables + `EH_even` + `EH_odd` + Weyl `eigcheck` inertia.
  - Rejects any containment violation, dangling node, invalid split, or cycle.
"""
from __future__ import annotations
import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from verify_diamond_120bit import (
    build_or_load_diamond_tables, DiamondGridCtx, verify_diamond_certificate, K_COS
)
from canonical_state import verify_B_containment, verify_E_containment


def verify_tree_file(
    npz_path: Path,
    start_states: dict,
    T_target: float,
    ctx: DiamondGridCtx,
    require_canonical: bool = False,
):
    """
    Replays a single proof file (`root_frontier.npz` or `sub_XXXXX.npz`) starting from
    the verifier's OWN certified `start_states[nid] = (lo, hi, B)`.
    Returns (ok, stats_dict, open_states_dict).
    """
    with np.load(npz_path) as z:
        KC = int(z["KC"][0])
        KC_x = int(z["KC_x"][0]) if "KC_x" in z else 0
        has_di = bool(int(z["has_diamond_iv"][0]))
        schema_ver = int(z["canonical_schema"][0]) if "canonical_schema" in z else 0
        if require_canonical and schema_ver < 2:
            raise RuntimeError(f"{npz_path.name} is legacy (canonical_schema={schema_ver}), expected >= 2")
        sp_nid = z["splits_nid"]; sp_dim = z["splits_dim"]; sp_mid = z["splits_mid"]; sp_lid = z["splits_lid"]; sp_rid = z["splits_rid"]
        ib_nid = z["impB_nid"]; ib_rlt = z["impB_is_rlt"]; ib_y = z["impB_y"]; ib_ct = z["impB_ct"]; ib_dl = z["impB_dl"]
        ib_xs = z["impB_xspec"] if "impB_xspec" in z else None
        ib_B = z["impB_B"] if "impB_B" in z else None
        ie_nid = z["impE_nid"]; ie_rlt = z["impE_is_rlt"]; ie_y = z["impE_y"]; ie_ct = z["impE_ct"]; ie_dl = z["impE_dl"]
        ie_xs = z["impE_xspec"] if "impE_xspec" in z else None
        ie_lo = z["impE_lo"] if "impE_lo" in z else None
        ie_hi = z["impE_hi"] if "impE_hi" in z else None
        b_nid = z["base_nid"]; b_y = z["base_y"] if "base_y" in z else None; b_dl = z["base_dl"] if "base_dl" in z else None
        r_nid = z["rlt_nid"]; r_y = z["rlt_y"]; r_ct = z["rlt_ct"]; r_dl = z["rlt_dl"]
        rx_nid = z["rltx_nid"] if "rltx_nid" in z else np.zeros(0, dtype=np.int64)
        rx_y = z["rltx_y"] if "rltx_y" in z else None; rx_ct = z["rltx_ct"] if "rltx_ct" in z else None
        rx_xs = z["rltx_xspec"] if "rltx_xspec" in z else None; rx_dl = z["rltx_dl"] if "rltx_dl" in z else None
        e_nid = z["emp_nid"]; e_kind = z["emp_kind"]; e_y = z["emp_y"]; e_ct = z["emp_ct"]; e_dl = z["emp_dl"]
        e_xs = z["emp_xspec"] if "emp_xspec" in z else None
        open_set = set(int(x) for x in z["open_nid"]) if "open_nid" in z else set()
    is_canonical = (schema_ver >= 2)

    splits = {}
    for i in range(len(sp_nid)):
        nid = int(sp_nid[i])
        assert nid not in splits, f"Duplicate split nid={nid}"
        splits[nid] = (int(sp_dim[i]), float(sp_mid[i]), int(sp_lid[i]), int(sp_rid[i]))

    impB_map = {}
    for i in range(len(ib_nid)):
        nid = int(ib_nid[i])
        xs = ib_xs[i] if ib_xs is not None else None
        bc = ib_B[i] if ib_B is not None else None
        impB_map.setdefault(nid, []).append((int(ib_rlt[i]), ib_y[i], ib_ct[i], xs, bc, float(ib_dl[i])))

    impE_map = {}
    for i in range(len(ie_nid)):
        nid = int(ie_nid[i])
        xs = ie_xs[i] if ie_xs is not None else None
        lc = ie_lo[i] if ie_lo is not None else None
        hc = ie_hi[i] if ie_hi is not None else None
        impE_map.setdefault(nid, []).append((int(ie_rlt[i]), ie_y[i], ie_ct[i], xs, lc, hc, float(ie_dl[i])))

    base_map = {int(b_nid[i]): (b_y[i], float(b_dl[i])) for i in range(len(b_nid))} if b_y is not None else {}
    rlt_map  = {int(r_nid[i]): (r_y[i], r_ct[i], float(r_dl[i])) for i in range(len(r_nid))}
    rltx_map = {int(rx_nid[i]): (rx_y[i], rx_ct[i], rx_xs[i], float(rx_dl[i])) for i in range(len(rx_nid))} if len(rx_nid) > 0 else {}
    emp_map  = {int(e_nid[i]): (int(e_kind[i]), e_y[i], e_ct[i], e_xs[i] if e_xs is not None else None, float(e_dl[i])) for i in range(len(e_nid))}

    stack = list(start_states.items())
    visited = set()
    open_states = {}
    n_base = n_rlt = n_emp = n_impB = n_impE = n_spl = 0
    min_margin = np.inf
    min_B_slack = np.inf
    min_E_slack = np.inf
    min_active_B_slack = np.inf
    min_active_E_slack = np.inf

    while stack:
        nid, (lo, hi, B) = stack.pop()
        if nid in visited:
            raise RuntimeError(f"Cycle detected at nid={nid}")
        visited.add(nid)

        # Apply certified impB steps on this nid
        for (is_rlt, y_arr, ct_arr, xs_arr, B_claimed, dl_v) in impB_map.get(nid, []):
            kc_u = KC if is_rlt >= 1 else 0
            kcx_u = KC_x if is_rlt == 2 else 0
            ct_u = ct_arr if is_rlt >= 1 else None
            xs_u = xs_arr if is_rlt == 2 else None
            y_u = y_arr if is_rlt >= 1 else y_arr[:ctx.M_TENT + ctx.NL + K_COS + 2 + 80 + 1]
            res = verify_diamond_certificate(lo, hi, B, ct_u, y_u, T_target, ctx, KC=kc_u, has_di=has_di, dl=dl_v, need_woodbury_B=True, x_spec=xs_u, KC_x=kcx_u)
            if not (res["ok_e"] and res["ok_o"]):
                raise RuntimeError(f"impB verification FAILED at nid={nid} (ok_e={res['ok_e']}, ok_o={res['ok_o']}, mn_e={res['mn_e']:.3e}, mn_o={res['mn_o']:.3e})")
            if res["certified_leaf"]:
                n_emp += 1
                min_margin = min(min_margin, float(res["margin_lower"]))
                nid = -1
                break
            B_encl = res["B_new_certified"]
            if is_canonical:
                if B_claimed is None:
                    raise RuntimeError(f"Canonical impB missing impB_B at nid={nid}")
                ok_c, msg_c = verify_B_containment(B_encl, B_claimed, B)
                if not ok_c:
                    raise RuntimeError(f"Canonical impB containment FAILED at nid={nid}: {msg_c}")
                min_B_slack = min(min_B_slack, float(np.min(B_claimed - B_encl)))
                act_b = B_claimed < B
                if np.any(act_b):
                    min_active_B_slack = min(min_active_B_slack, float(np.min((B_claimed - B_encl)[act_b])))
                B = B_claimed.copy()
            else:
                B = B_encl
            n_impB += 1
        if nid == -1:
            continue

        # Apply certified impE steps on this nid
        for (is_rlt, y_arr, ct_arr, xs_arr, lo_claimed, hi_claimed, dl_v) in impE_map.get(nid, []):
            kc_u = KC if is_rlt >= 1 else 0
            kcx_u = KC_x if is_rlt == 2 else 0
            ct_u = ct_arr if is_rlt >= 1 else None
            xs_u = xs_arr if is_rlt == 2 else None
            y_u = y_arr if is_rlt >= 1 else y_arr[:ctx.M_TENT + ctx.NL + K_COS + 2 + 80 + 1]
            res = verify_diamond_certificate(lo, hi, B, ct_u, y_u, T_target, ctx, KC=kc_u, has_di=has_di, dl=dl_v, need_woodbury_E=True, x_spec=xs_u, KC_x=kcx_u)
            if not (res["ok_e"] and res["ok_o"]):
                raise RuntimeError(f"impE verification FAILED at nid={nid} (ok_e={res['ok_e']}, ok_o={res['ok_o']}, mn_e={res['mn_e']:.3e}, mn_o={res['mn_o']:.3e})")
            if res["certified_leaf"]:
                n_emp += 1
                min_margin = min(min_margin, float(res["margin_lower"]))
                nid = -1
                break
            cen, rad = res["woodbury_E"]
            lo_encl = np.maximum(lo, cen - rad)
            hi_encl = np.minimum(hi, cen + rad)
            if np.any(lo_encl > hi_encl):
                n_emp += 1
                nid = -1
                break
            if is_canonical:
                if lo_claimed is None or hi_claimed is None:
                    raise RuntimeError(f"Canonical impE missing impE_lo/hi at nid={nid}")
                ok_c, msg_c = verify_E_containment(lo_encl, hi_encl, lo_claimed, hi_claimed, lo, hi)
                if not ok_c:
                    raise RuntimeError(f"Canonical impE containment FAILED at nid={nid}: {msg_c}")
                min_E_slack = min(min_E_slack, float(np.min(lo_encl - lo_claimed)), float(np.min(hi_claimed - hi_encl)))
                act_lo = lo_claimed > lo
                act_hi = hi_claimed < hi
                if np.any(act_lo):
                    min_active_E_slack = min(min_active_E_slack, float(np.min((lo_encl - lo_claimed)[act_lo])))
                if np.any(act_hi):
                    min_active_E_slack = min(min_active_E_slack, float(np.min((hi_claimed - hi_encl)[act_hi])))
                lo = lo_claimed.copy()
                hi = hi_claimed.copy()
            else:
                lo, hi = lo_encl, hi_encl
            n_impE += 1
        if nid == -1:
            continue

        if nid in base_map:
            y_arr, dl_v = base_map[nid]
            res = verify_diamond_certificate(lo, hi, B, None, y_arr, T_target, ctx, KC=0, has_di=has_di, dl=dl_v)
            if not res["certified_leaf"]:
                raise RuntimeError(f"base leaf FAILED at nid={nid}: {res}")
            n_base += 1
            min_margin = min(min_margin, float(res["margin_lower"]))
        elif nid in rlt_map:
            y_arr, ct_arr, dl_v = rlt_map[nid]
            res = verify_diamond_certificate(lo, hi, B, ct_arr, y_arr, T_target, ctx, KC=KC, has_di=has_di, dl=dl_v)
            if not res["certified_leaf"]:
                raise RuntimeError(f"rlt leaf FAILED at nid={nid}: {res}")
            n_rlt += 1
            min_margin = min(min_margin, float(res["margin_lower"]))
        elif nid in rltx_map:
            y_arr, ct_arr, xs_arr, dl_v = rltx_map[nid]
            res = verify_diamond_certificate(lo, hi, B, ct_arr, y_arr, T_target, ctx, KC=KC, has_di=has_di, dl=dl_v, x_spec=xs_arr, KC_x=KC_x)
            if not res["certified_leaf"]:
                raise RuntimeError(f"rltx leaf FAILED at nid={nid}: {res}")
            n_rlt += 1
            min_margin = min(min_margin, float(res["margin_lower"]))
        elif nid in emp_map:
            ekind, y_arr, ct_arr, xs_arr, dl_v = emp_map[nid]
            is_rlt = (ekind in (3, 5))
            is_x = (ekind == 5)
            kc_u = KC if is_rlt else 0
            kcx_u = KC_x if is_x else 0
            ct_u = ct_arr if is_rlt else None
            xs_u = xs_arr if is_x else None
            y_u = y_arr if is_rlt else y_arr[:ctx.M_TENT + ctx.NL + K_COS + 2 + 80 + 1]
            res = verify_diamond_certificate(lo, hi, B, ct_u, y_u, T_target, ctx, KC=kc_u, has_di=has_di, dl=dl_v, need_woodbury_E=True, x_spec=xs_u, KC_x=kcx_u)
            if not (res["ok_e"] and res["ok_o"]):
                raise RuntimeError(f"emp leaf FAILED inertia at nid={nid}")
            if not res["certified_leaf"]:
                cen, rad = res["woodbury_E"]
                if not np.any(np.maximum(lo, cen - rad) > np.minimum(hi, cen + rad)):
                    raise RuntimeError(f"emp leaf NOT disjoint at nid={nid}")
            n_emp += 1
        elif nid in splits:
            dim, mid, lid, rid = splits[nid]
            if not (lo[dim] < mid < hi[dim]):
                raise RuntimeError(f"Invalid split mid={mid} outside [{lo[dim]}, {hi[dim]}] at nid={nid}")
            lo1, hi1 = lo.copy(), hi.copy(); hi1[dim] = mid
            lo2, hi2 = lo.copy(), hi.copy(); lo2[dim] = mid
            stack.append((rid, (lo2, hi2, B.copy())))
            stack.append((lid, (lo1, hi1, B.copy())))
            n_spl += 1
        elif nid in open_set:
            open_states[nid] = (lo, hi, B)
        else:
            raise RuntimeError(f"Unresolved dangling node nid={nid} in {npz_path}!")

    stats = dict(
        schema=schema_ver, base=n_base, rlt=n_rlt, emp=n_emp,
        impB=n_impB, impE=n_impE, splits=n_spl, open=len(open_states),
        min_margin=float(min_margin),
        min_B_slack=float(min_B_slack) if np.isfinite(min_B_slack) else None,
        min_E_slack=float(min_E_slack) if np.isfinite(min_E_slack) else None,
        min_active_B_slack=float(min_active_B_slack) if np.isfinite(min_active_B_slack) else None,
        min_active_E_slack=float(min_active_E_slack) if np.isfinite(min_active_E_slack) else None,
    )
    return True, stats, open_states


_WORKER_CTX = None
_WORKER_T = 0.0
_WORKER_REQ_CAN = False


def _init_worker(tables_path: str, base_tables_path: str, T_target: float, require_canonical: bool):
    global _WORKER_CTX, _WORKER_T, _WORKER_REQ_CAN
    tab = build_or_load_diamond_tables(Path(tables_path), Path(base_tables_path), m_tent=240, nh=120)
    _WORKER_CTX = DiamondGridCtx(240, 120, 97, tab)
    _WORKER_T = T_target
    _WORKER_REQ_CAN = require_canonical


def _verify_one_sub(task):
    sid, sub_p_str, nid, state = task
    try:
        _, s_st, _ = verify_tree_file(Path(sub_p_str), {nid: state}, _WORKER_T, _WORKER_CTX, require_canonical=_WORKER_REQ_CAN)
        if s_st["open"] != 0:
            return sid, False, f"open={s_st['open']}", s_st
        return sid, True, "PASS", s_st
    except Exception as e:
        return sid, False, str(e), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--target", type=float, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--require-canonical", action="store_true")
    ap.add_argument("--sids-file", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--tables-path", default="/scratch/jsamar/erdos36_research/ver1_tables_240_diamond_120bit.npz")
    ap.add_argument("--base-tables-path", default="/scratch/jsamar/private_vault_1b/v6_quad_rlt/run_03807802_prod/ver1_tables_240_120bit.npz")
    args = ap.parse_args()

    t0 = time.perf_counter()
    wd = Path(args.work_dir)
    tab = build_or_load_diamond_tables(Path(args.tables_path), Path(args.base_tables_path), m_tent=240, nh=120)
    ctx = DiamondGridCtx(240, 120, 97, tab)

    # Exact outward-rounded root domain
    lo0 = np.full(K_COS, -2.0 / np.pi, dtype=np.float64); lo0[0] = 0.0
    hi0 = np.full(K_COS,  2.0 / np.pi, dtype=np.float64)
    B0 = ctx.B0.copy()

    print(f"[REPLAY] Independently verifying root_frontier.npz at exact T={args.target:.7f} (workers={args.workers}, req_canonical={args.require_canonical})...", flush=True)
    _, r_st, open_states = verify_tree_file(wd / "root_frontier.npz", {0: (lo0, hi0, B0)}, args.target, ctx, require_canonical=args.require_canonical)
    print(f"  [ROOT PASS] {json.dumps(r_st)}", flush=True)

    rf = np.load(wd / "root_frontier.npz")
    open_nids = [int(x) for x in rf["open_nid"]] if "open_nid" in rf else []
    sids_filter = set(int(s) for s in json.loads(Path(args.sids_file).read_text())) if args.sids_file else None
    done_dir = wd / "sub_done"
    tasks = []
    n_awaiting = 0
    for sid, nid in enumerate(open_nids):
        if sids_filter is not None and sid not in sids_filter:
            continue
        sub_p = done_dir / f"sub_{sid:05d}.npz"
        if not sub_p.exists():
            n_awaiting += 1
            continue
        tasks.append((sid, str(sub_p), nid, open_states[nid]))

    passed_sids, failed_list = [], []
    tot_leaves = r_st["base"] + r_st["rlt"] + r_st["emp"]
    tot_splits = r_st["splits"]
    tot_impB = r_st["impB"]
    tot_impE = r_st["impE"]
    min_m = r_st["min_margin"]

    if tasks:
        nw = min(args.workers, len(tasks))
        with ProcessPoolExecutor(
            max_workers=nw,
            initializer=_init_worker,
            initargs=(args.tables_path, args.base_tables_path, args.target, args.require_canonical),
        ) as ex:
            futs = [ex.submit(_verify_one_sub, t) for t in tasks]
            for f in as_completed(futs):
                sid, ok, msg, s_st = f.result()
                if ok:
                    passed_sids.append(sid)
                    tot_leaves += s_st["base"] + s_st["rlt"] + s_st["emp"]
                    tot_splits += s_st["splits"]
                    tot_impB += s_st["impB"]
                    tot_impE += s_st["impE"]
                    min_m = min(min_m, s_st["min_margin"])
                else:
                    failed_list.append((sid, msg))

    passed_sids.sort(); failed_list.sort(key=lambda x: x[0])
    complete = (n_awaiting == 0 and len(failed_list) == 0 and sids_filter is None)
    summary = dict(
        target=args.target,
        complete_global=complete,
        total_frontier=len(open_nids),
        online_closed_provisional=len(tasks),
        independently_verified=len(passed_sids),
        failed_independent_replay=len(failed_list),
        awaiting_closure=n_awaiting,
        tot_certified_leaves=tot_leaves,
        tot_splits=tot_splits,
        tot_impB=tot_impB,
        tot_impE=tot_impE,
        min_margin=float(min_m),
        wall_s=round(time.perf_counter() - t0, 2),
        passed_sids=passed_sids,
        failed_sids=failed_list,
    )
    print(
        f"[REPLAY SUMMARY] complete_global={complete} | online_closed={len(tasks)} | "
        f"verified={len(passed_sids)} | failed={len(failed_list)} | awaiting={n_awaiting} | "
        f"tot_leaves={tot_leaves} | min_margin={min_m:.3e} | wall={summary['wall_s']}s",
        flush=True,
    )
    for sid, msg in failed_list[:20]:
        print(f"  [FAIL] sid={sid:05d}: {msg}", flush=True)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
