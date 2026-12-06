import copy
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from researchpath.normalization import INPUTS, normalize, read_inputs

# Synthetic unit fixtures only; never written to research outputs.
def fixture():
    work = dict.fromkeys(INPUTS['unified_publications.csv'], '')
    work.update(record_role='oag_publication_enriched', oag_author='Zoë 李', oag_paper_title='A "quoted" title', oag_interest_labels_json='["Réseaux"]', openalex_id='https://openalex.org/W1', doi='doi:1', title='Shared title', year='', abstract='Résumé', has_abstract='True', authors_json='["Zoë 李"]', topics_json='[]', automated_match_status='accepted', human_validated_direction='False', thesis_suitability_ground_truth='False')
    candidate = copy.deepcopy(work)
    candidate.update(record_role='openalex_unlinked_literature_candidate', oag_author='', oag_paper_title='', oag_interest_labels_json='', openalex_id='https://openalex.org/W2', doi='doi:2', automated_match_status='not_applicable')
    interest = dict(oag_author='Zoë 李', interest_label='Réseaux', annotation_source='OAG-Bench', original_annotation_type='research_interest', is_future_thesis_suitability_judgment='False')
    review = dict.fromkeys(INPUTS['pending_match_review.csv'], '')
    review.update(sample_id='synthetic', decision='review', oag_author='Other')
    return {'unified_publications.csv': [work, candidate], 'oag_researcher_interests.csv': [interest], 'pending_match_review.csv': [review]}

class NormalizationTests(unittest.TestCase):
    def test_unicode_missing_year_and_same_title_different_doi(self):
        result, report = normalize(fixture())
        self.assertEqual(len(result['publications.csv']), 2)
        self.assertEqual(len(result['scholar_publications.csv']), 1)
        self.assertEqual(result['scholars.csv'][0]['source_author_name'], 'Zoë 李')
        self.assertEqual(result['scholar_interests.csv'][0]['interest_label_original'], 'Réseaux')
        self.assertEqual(result['publications.csv'][0]['publication_year'], '')
        self.assertEqual(len(report['duplicate_title_groups'][0]), 2)
        self.assertNotIn('scholar_id', result['publications.csv'][1])
        self.assertEqual(result['pending_match_review.csv'][0]['decision'], 'review')

    def test_malformed_and_non_array_json(self):
        for value in ('{bad', '{}'):
            data = fixture()
            data['unified_publications.csv'][0]['authors_json'] = value
            with self.assertRaises(ValueError): normalize(data)

    def test_duplicate_and_blank_id_rejected(self):
        for value in ('', 'https://openalex.org/W1'):
            data = fixture()
            data['unified_publications.csv'][1]['openalex_id'] = value
            with self.assertRaises(ValueError): normalize(data)

    def test_missing_column_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            for name, fields in INPUTS.items():
                with (p / name).open('w', encoding='utf-8', newline='') as f:
                    csv.writer(f).writerow(fields[1:] if name == 'unified_publications.csv' else fields)
            with self.assertRaisesRegex(ValueError, 'missing columns.*record_role'):
                read_inputs(p)

    def test_reject_interest_mismatch_and_false_links(self):
        for change in ('interest', 'candidate', 'accepted', 'review'):
            data = fixture()
            if change == 'interest': data['oag_researcher_interests.csv'][0]['interest_label'] = 'different'
            if change == 'candidate': data['unified_publications.csv'][1]['oag_author'] = 'Zoë 李'
            if change == 'accepted': data['unified_publications.csv'][0]['automated_match_status'] = 'review'
            if change == 'review': data['pending_match_review.csv'][0]['decision'] = 'accepted'
            with self.assertRaises(ValueError): normalize(data)

    def test_abstract_mismatch_reported(self):
        data = fixture()
        data['unified_publications.csv'][0]['has_abstract'] = 'False'
        _, report = normalize(data)
        self.assertEqual(report['abstract_flag_mismatch_work_ids'], ['https://openalex.org/W1'])

if __name__ == '__main__': unittest.main()
