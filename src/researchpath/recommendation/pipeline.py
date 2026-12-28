"""Source-aware recommendation workflows; no relevance judgments are inferred."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from researchpath.data import profile_text, split_tags
from .dataset_adapter import load_model_views, sha256
from .evidence import default_supporting_evidence
from .models.tfidf import TFIDFRanker
from .models.semantic import SemanticRanker
from .models.hybrid import HybridRanker


def load_inputs(directory):
    directory = Path(directory)
    profiles, directions = load_model_views(directory)
    manifest = json.loads((directory / 'model_data_manifest.json').read_text(encoding='utf-8-sig'))
    name = 'direction_evidence.csv'
    if name not in manifest['output_sha256'] or sha256(directory / name) != manifest['output_sha256'][name]:
        raise ValueError(f'{name}: model-view hash mismatch')
    evidence = pd.read_csv(directory / name, dtype=str, keep_default_na=False)
    if evidence.duplicated(['direction_id', 'openalex_id']).any() or not set(evidence.direction_id) <= set(directions.direction_id):
        raise ValueError('Evidence has duplicate or orphan direction links')
    return profiles, directions, evidence, manifest


class _SharedPipeline:
    def _initialize(self, ranker, evidence):
        self.ranker = ranker
        self.directions = self.ranker.directions.set_index('direction_id', drop=False)
        self.positions = {key: i for i, key in enumerate(self.ranker.directions.direction_id)}
        self.evidence = default_supporting_evidence(evidence)

    def _validate(self, profile, top_k):
        if not 1 <= top_k <= len(self.directions):
            raise ValueError(f'top-k must be between 1 and {len(self.directions)}')
        p = pd.Series(profile).fillna('')
        return p, profile_text(p)

    def _row(self, profile_id, rank, item):
        direction = self.directions.loc[item.direction_id]
        links = self.evidence[self.evidence.direction_id == item.direction_id]
        publications = [{key: row[key] for key in ('title','openalex_id','doi','year','machine_evidence_status','identity_review_required','human_review_status','support_selection_status')} for row in links.to_dict('records')]
        return {'profile_id': profile_id, 'rank': rank, 'direction_id': item.direction_id,
                'title': direction['title'], 'description': direction['description'], 'score': item.score,
                'methods': direction['methods'], 'skills': direction['skills'],
                'supporting_publications': publications,
                'publication_evidence_status': 'machine_screened_unverified' if publications else 'unavailable'}


class TFIDFPipeline(_SharedPipeline):
    def __init__(self, directions, evidence):
        self._initialize(TFIDFRanker(directions), evidence)

    def recommend(self, profile, top_k=5):
        p, text = self._validate(profile, top_k)
        if not self.ranker.vectorizer.build_analyzer()(text):
            return {'profile_id': str(p['profile_id']), 'status': 'insufficient_text', 'recommendations': []}
        query = self.ranker.vectorizer.transform([text])
        ranked = self.ranker.rank(p, k=top_k)
        status = 'ok' if ranked[0].score > 0 else 'no_lexical_match'
        terms = self.ranker.vectorizer.get_feature_names_out()
        rows = []
        for rank, item in enumerate(ranked, 1):
            contributions = self.ranker.matrix[self.positions[item.direction_id]].multiply(query).tocoo()
            overlaps = sorted(((str(terms[i]), float(value)) for i, value in zip(contributions.col, contributions.data) if value > 0), key=lambda x: (-x[1], x[0]))
            row = self._row(str(p['profile_id']), rank, item)
            row['contributing_terms'] = [{'term': term, 'contribution': value} for term, value in overlaps]
            rows.append(row)
        return {'profile_id': str(p['profile_id']), 'status': status, 'recommendations': rows}


class SemanticPipeline(_SharedPipeline):
    def __init__(self, directions, evidence):
        self._initialize(SemanticRanker(directions), evidence)

    def recommend(self, profile, top_k=5):
        p, text = self._validate(profile, top_k)
        if not re.search(r'\w', text, flags=re.UNICODE):
            return {'profile_id':str(p['profile_id']), 'model':'semantic', 'status':'insufficient_text', 'recommendations':[]}
        ranked = self.ranker.rank(p, k=top_k)
        if not all(np.isfinite(item.score) for item in ranked):
            raise ValueError('Semantic model returned non-finite similarities')
        rows=[]
        for rank,item in enumerate(ranked,1):
            row=self._row(str(p['profile_id']),rank,item)
            row.update(model='semantic', status='ranked')
            row['explanation']='Ranked by cosine similarity between normalized text embeddings; this does not establish relevance or thesis suitability and is not a word-level attribution.'
            rows.append(row)
        return {'profile_id':str(p['profile_id']), 'model':'semantic', 'status':'ranked', 'recommendations':rows}


class HybridPipeline(_SharedPipeline):
    def __init__(self, directions, evidence):
        self._initialize(HybridRanker(directions), evidence)

    def recommend(self, profile, top_k=5):
        p, text = self._validate(profile, top_k)
        if not re.search(r'\w', text, flags=re.UNICODE):
            return {'profile_id':str(p['profile_id']),'model':'hybrid','status':'insufficient_text','recommendations':[]}
        ranked=self.ranker.rank(p,k=top_k)
        rows=[]
        for rank,item in enumerate(ranked,1):
            if not all(np.isfinite(v) for v in (item.score,item.semantic_score,item.skill_overlap,item.interest_overlap)):
                raise ValueError('Hybrid model returned non-finite scores')
            direction=self.directions.loc[item.direction_id]
            profile_skills=split_tags(p['skills']); profile_interests=split_tags(p['interests'])
            direction_skills=split_tags(direction['skills']); direction_topics=split_tags(direction['topics'])
            skill_matches=sorted(profile_skills & direction_skills); interest_matches=sorted(profile_interests & direction_topics)
            skill_status='profile_unavailable' if not profile_skills else ('direction_tags_unavailable' if not direction_skills else ('overlap' if skill_matches else 'no_exact_overlap'))
            interest_status='profile_unavailable' if not profile_interests else ('direction_tags_unavailable' if not direction_topics else ('overlap' if interest_matches else 'no_exact_overlap'))
            weights=self.ranker.weights
            contributions={'semantic':weights[0]*item.semantic_score,'skills':weights[1]*item.skill_overlap,'interests':weights[2]*item.interest_overlap}
            if not np.isclose(sum(contributions.values()),item.score,rtol=1e-9,atol=1e-12):raise ValueError('Hybrid component contributions do not sum to score')
            skill_explanation=('Skill matching could not be assessed because the profile has no documented skills.' if skill_status=='profile_unavailable' else
                               'Direction prerequisite tags are unavailable.' if skill_status=='direction_tags_unavailable' else
                               'Exact skill matches: '+', '.join(skill_matches) if skill_matches else 'No exact skill tag overlap found.')
            interest_explanation=('Interest matching could not be assessed because the profile has no documented interests.' if interest_status=='profile_unavailable' else
                                  'Direction topic tags are unavailable.' if interest_status=='direction_tags_unavailable' else
                                  'Exact interest matches: '+', '.join(interest_matches) if interest_matches else 'No exact interest tag overlap found.')
            row=self._row(str(p['profile_id']),rank,item)
            row.update(model='hybrid',status='ranked',semantic_score=item.semantic_score,skill_overlap=item.skill_overlap,interest_overlap=item.interest_overlap,
                       skill_status=skill_status,interest_status=interest_status,matched_skills=skill_matches,matched_interests=interest_matches,
                       weighted_contributions=contributions,weights={'semantic':weights[0],'skills':weights[1],'interests':weights[2]},
                       explanation='Semantic component compares text embeddings; it is not a word-level attribution or suitability judgment. '+skill_explanation+' '+interest_explanation)
            rows.append(row)
        return {'profile_id':str(p['profile_id']),'model':'hybrid','status':'ranked','recommendations':rows}


def create_pipeline(model, directions, evidence):
    if model == 'tfidf': return TFIDFPipeline(directions,evidence)
    if model == 'semantic': return SemanticPipeline(directions,evidence)
    if model == 'hybrid': return HybridPipeline(directions,evidence)
    raise ValueError(f'Unknown model: {model}')
