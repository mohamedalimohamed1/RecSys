"""Retain candidate evidence and authorship edges without elevating review status."""
def direction_evidence(tables):
 return tables['direction_publications.csv'].sort_values(['direction_id','openalex_id'],kind='stable').reset_index(drop=True).copy()

def default_supporting_evidence(evidence):
 """Select only direct candidates with no outstanding identity flag, unverified."""
 selected=evidence[(evidence['machine_evidence_status']=='direct_candidate') & (evidence['identity_review_required']=='false') & (evidence['human_review_status']=='unreviewed')].copy()
 selected['support_selection_status']='machine_screened_unverified'
 return selected.sort_values(['direction_id','openalex_id'],kind='stable').reset_index(drop=True)

def researcher_publications(tables):
 return tables['researcher_publications.csv'].sort_values(['scholar_id','openalex_id'],kind='stable').reset_index(drop=True).copy()
