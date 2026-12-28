"""Independent, blinded research-direction annotation protocol."""
RUBRIC_VERSION='task011-v1'

def validate_private_output(out, root):
    """Inside the repository, permit generated sensitive files only in ignored trees."""
    out=out.resolve();root=root.resolve()
    if out==root or root in out.parents:
        allowed=[(root/'outputs').resolve(),(root/'data/evaluation').resolve()]
        if not any(out==p or p in out.parents for p in allowed):
            raise ValueError('Repository output must be inside ignored outputs/ or data/evaluation/')

GUIDELINES='''# Independent relevance-judgment protocol (task011-v1)

Question: Given the documented profile and stated research goals, how relevant is each proposed research direction? Judge research-direction relevance only; do not judge novelty, supervisor approval, funding, publication verification, guaranteed feasibility, or thesis suitability.

Use consenting, pseudonymous profiles with sufficient information; approximately 12–20 is a future planning target, not a completed recruitment. Constructed scenarios must be identified separately from real participants. Leave unanswered fields missing. Do not infer a person's skills or preferences. OAG interest annotations are not researcher–direction judgments.

Read the profile and the unchanged direction title, description, methods and prerequisites. Candidate presentation order is randomized per profile with the packet's recorded seed. Do not show annotators model names, rankings, scores, explanations or model comparisons. Annotators should work independently; use at least two where feasible. Enter a pseudonymous annotator ID, rubric version, and one grade with unable_to_judge=false, or leave relevance blank and mark unable_to_judge=true. A blank entry means not yet judged, never grade 0. Comments are optional; avoid identifying information.

Retain the raw individual judgments. Unanimous grades may be used as final; a sole observed judgment is allowed but explicitly marked single-annotator. Any disagreement or inability to judge remains unresolved unless a separate human adjudicator supplies a final grade, ID and rationale in the separate adjudication file. Do not silently average grades. Exclude any profile with an unresolved pair from quality metrics and report coverage.

All 11 fixed catalogue items must be judged for each included profile. Evaluate complete full rankings against the same profile, direction set and resolved judgments for each model. Compute graded NDCG@3/@5 and Precision/Recall@3/@5 with relevance >=2 positive; per-profile then macro-average. The existing metric returns 0 for NDCG when ideal gain is zero, and 0 for recall when no directions are positive. Such profiles are retained and flagged in interpretation. Do not use OAG input interests as independent ground truth or tune hybrid weights on the final evaluation cohort. With small cohorts, avoid generalization and statistical-significance claims.

Maintain raw records and resolution provenance separately. Keep participant profiles, judgments and outputs local and private. An attestation records the operator's claim of consent and independent blinded human annotation; software cannot verify those claims. Do not collect unnecessary identifying data.
'''
RUBRIC='''# Relevance rubric (task011-v1)

| Grade | Label | Meaning |
|---|---|---|
| 0 | Not relevant | Does not meaningfully match the documented profile and stated goals. |
| 1 | Weakly relevant | Some connection exists, but peripheral to the profile's main interests. |
| 2 | Relevant | A plausible research option given available background, interests and goals. |
| 3 | Highly relevant | Strong alignment with the documented profile and stated goals. |

Unable to judge: insufficient information to assign a grade. Leave relevance blank and record `unable_to_judge=true`; it is not grade 0. Blank rows are uncompleted judgments.
'''
