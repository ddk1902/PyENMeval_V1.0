import json
j = json.load(open("c:/Users/gomez/PyENMeval_V1.0/.audit_jsonl/_c17_compare.json"))
for ds in ("H","C15"):
    for tag in ("B","E"):
        c = j["datasets"][ds]["cases"][tag]
        hyp = c["hypotheses"]
        print("=== %s %s (R lmax=%r)" % (ds, tag, c["R_reference"]["lambda_max_observed"]))
        print("  H_FREE_detail:", json.dumps(hyp.get("H_FREE_detail"), indent=2))
        if "H_FREE_GLMNET_detail" in hyp:
            print("  H_FREE_GLMNET_detail:", json.dumps(hyp["H_FREE_GLMNET_detail"], indent=2))
        print("  H_FREE rel=%r  H_NULL_ALL rel=%r" % (
            hyp.get("H_FREE_rel_diff"), hyp.get("H_NULL_ALL_rel_diff")))
        print("  verdicts:", hyp.get("verdicts"))
