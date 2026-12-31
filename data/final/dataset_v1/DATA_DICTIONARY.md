# Dataset v1 data dictionary

UTF-8 CSV, one header row; empty fields indicate missing/not applicable. JSON columns contain JSON strings. IDs and source text are unchanged. Lists below enumerate every actual column.

## direction_publications.csv

All Task 004 unverified candidate edges, original source metadata, lexical machine assessment and identity flags.

Columns: `direction_id`, `openalex_id`, `association_method`, `evidence_basis`, `evidence_note`, `discovery_query`, `relationship_status`, `human_review_status`, `doi`, `title`, `year`, `abstract`, `source_dataset`, `source_record_path`, `source_record_role`, `retrieved_at_utc`, `metadata_status`, `machine_evidence_status`, `evidence_type`, `machine_reason`, `evidence_excerpt`, `evidence_field`, `matched_text_json`, `screening_rule_version`, `identity_review_required`, `identity_clusters_json`.

## pending_match_review.csv

Original unresolved OAG/OpenAlex sample matches; these are not accepted author links.

Columns: `sample_id`, `oag_author`, `oag_paper_title`, `openalex_work_id`, `openalex_title`, `title_similarity`, `author_similarity`, `decision`, `api_status`, `provenance`.

## publication_identity_review.csv

Task 004 suspected identity clusters and missing-metadata records; no automatic merging.

Columns: `openalex_id`, `title`, `doi`, `year`, `identity_clusters_json`, `issue_types_json`, `identity_status`, `source_record_path`, `human_review_status`.

## publications.csv

One row per exact OpenAlex ID; title/DOI/year/abstract are source values. Source JSON fields preserve full input rows; identity fields mirror the Task 004 review queue.

Columns: `openalex_id`, `title`, `doi`, `year`, `abstract`, `source_datasets_json`, `identity_review_required`, `identity_clusters_json`, `normalized_source_json`, `catalogue_source_json`.

## research_directions.csv

Proposed scopes and candidate JSON descriptors; human status remains unreviewed.

Columns: `direction_id`, `title`, `description`, `inclusion_criteria`, `exclusion_criteria`, `research_area_tags_json`, `methods_json`, `prerequisite_skills_json`, `proposal_status`, `evidence_status`, `origin_note`, `human_review_status`, `catalogue_version`, `origin_type`.

## research_interests.csv

Researcher-level OAG interest annotations; never direction suitability labels.

Columns: `scholar_id`, `interest_label_original`, `interest_label_normalized`, `annotation_source`, `original_annotation_type`, `is_future_thesis_suitability_judgment`, `source_file`, `source_row`.

## researcher_publications.csv

Sampled automatic OAG/OpenAlex author-work edges, including original title and match scores.

Columns: `scholar_id`, `source_paper_title`, `source_paper_key`, `openalex_id`, `match_status`, `title_similarity`, `author_similarity`, `source_file`, `source_row`, `provenance_note`.

## researchers.csv

Source-scoped OAG names and stable scholar IDs; no ORCID or cross-provider identity inferred.

Columns: `scholar_id`, `source_author_name`, `source_dataset`, `dataset_split`.

## Publication JSON fields

`source_datasets_json` lists input layers containing the work. `normalized_source_json` and `catalogue_source_json` are exact field/value mappings from the respective source CSV row; an empty cell means the work was absent from that layer. Source metadata, roles, and timestamps are inside those mappings. `identity_review_required` and `identity_clusters_json` come from the existing Task 004 identity queue.

## Status and lineage

`machine_evidence_status` is `direct_candidate`, `background_candidate`, `off_topic` or `insufficient_evidence`; none is a human judgment. `identity_review_required` may coexist with any topical status. `match_status=accepted_automatic` is not human verified. `human_review_status=unreviewed` is inherited. `source_file`, `source_row`, `source_record_path`, `retrieved_at_utc` and the manifest trace records to original inputs.
