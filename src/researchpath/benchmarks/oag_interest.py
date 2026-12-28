"""Offline construction and validation of the partial-label OAG benchmark."""
import csv
import hashlib
import json
import platform
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from researchpath.benchmarks.oag_audit import normalized, load_training_text

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / 'data/collected/raw_data'
PILOT = ROOT / 'data/final/dataset_v1/researchers.csv'
AUDIT = ROOT / 'outputs/task013_oag_feasibility_v5/audit_manifest.json'
FROZEN = ROOT / 'data/final/dataset_v1/dataset_manifest.json'
FROZEN_HASH = 'e3b5a819d1ea0412b7f04965902e79d2310a20553471018906a496a65a3c2570'
SOURCE_FILES = ('t_author_interest.json', 't_author_paper.json', 'p_author_paper_final.json', 'training.txt', 'labels.txt')
FIELDS = ['profile_id', 'background', 'interests', 'skills', 'previous_projects', 'preferences']
MARKER = ' █ '


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def stable(text): return hashlib.sha256(text.encode('utf-8')).hexdigest()


def norm(text): return ' '.join(unicodedata.normalize('NFKC', text).split())


def unique_pairs(pairs):
    out = {}
    for k, v in pairs:
        if k in out: raise ValueError('Duplicate JSON key: ' + k)
        out[k] = v
    return out


def load_mapping(path):
    with Path(path).open(encoding='utf-8-sig') as f: obj = json.load(f, object_pairs_hook=unique_pairs)
    if not isinstance(obj, dict): raise ValueError('Mapping must be a JSON object')
    for key, values in obj.items():
        if not isinstance(key, str) or not key.strip() or not isinstance(values, list) or any(not isinstance(x, str) for x in values):
            raise ValueError('Invalid name-key mapping')
    return obj


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with Path(path).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n'); writer.writeheader(); writer.writerows(rows)


def write_json(path, obj): Path(path).write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + '\n', encoding='utf-8')


def candidates(labels):
    found = {}
    for label in labels:
        key = norm(label).casefold()
        if not key or key in found: raise ValueError('Empty or duplicate normalized interest label: ' + label)
        found[key] = label
    return [{'interest_id': 'interest:' + stable(k), 'source_label': found[k], 'normalized_label': k,
             'source_vocabulary_version': 'local_oag_labels_txt', 'source_provenance': 'data/collected/raw_data/labels.txt'} for k in sorted(found)]


def mask_pattern(labels):
    words = sorted((norm(x) for x in labels), key=lambda x: (-len(x), x.casefold(), x))
    return re.compile(r'(?<!\w)(?:' + '|'.join(re.escape(x).replace(r'\ ', r'\s+') for x in words) + r')(?!\w)', re.IGNORECASE)


def mask(text, pattern):
    terms = []
    def sub(m): terms.append(m.group()); return MARKER
    return pattern.sub(sub, text), terms


def splits(keys, pilot, seed):
    eligible = sorted(set(keys) - set(pilot), key=lambda k: (stable(str(seed) + '\0' + k), k))
    a, b = int(len(eligible)*.7), int(len(eligible)*.15)
    return {k: 'train' if i < a else 'validation' if i < a+b else 'heldout' for i, k in enumerate(eligible)}


def check_sources(raw):
    raw = Path(raw).resolve(); audit = json.loads(AUDIT.read_text(encoding='utf-8'))
    hashes = {}
    for name in SOURCE_FILES:
        p = raw / name; actual = digest(p); expected = audit['source_inventory_sha256']['data/collected/raw_data/' + name]
        if actual != expected: raise ValueError('Source differs from Task 013: ' + name)
        hashes[name] = actual
    if digest(FROZEN) != FROZEN_HASH: raise ValueError('Frozen dataset manifest mismatch')
    if digest(PILOT) != audit['source_inventory_sha256']['data/final/dataset_v1/researchers.csv']: raise ValueError('Pilot source mismatch')
    return hashes


def build(raw, out, seed=14014):
    raw, out = Path(raw), Path(out)
    if out.exists(): raise FileExistsError('Output already exists; select a fresh directory')
    source_hashes = check_sources(raw)
    labels = [x.strip() for x in (raw/'labels.txt').read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    cats = candidates(labels); pattern = mask_pattern(labels)
    papers = load_mapping(raw/'t_author_paper.json'); test = load_mapping(raw/'p_author_paper_final.json')
    pilot = {x['source_author_name'] for x in read_csv(PILOT)}
    if len(pilot) != 84 or not pilot <= papers.keys(): raise ValueError('Pilot keys differ from expected source cohort')
    # Eligibility and features are derived without reading interest annotations.
    assignment = splits(papers, pilot, seed)
    ids = {k: 'oag-internal:' + stable(k) for k in assignment}
    sets = {s: set() for s in ('train','validation','heldout')}
    for key, part in assignment.items(): sets[part].update(normalized(t) for t in papers[key] if normalized(t))
    external = {normalized(t) for rows in test.values() for t in rows if normalized(t)}
    overlap = []
    for a,b in [('train','validation'),('train','heldout'),('validation','heldout')]:
        common = sets[a] & sets[b]
        overlap.append({'pair':a+'__'+b, 'stage':'before', 'shared_title_strings':len(common),
            'left_affected_keys':sum(any(normalized(t) in common for t in papers[k]) for k in assignment if assignment[k]==a),
            'right_affected_keys':sum(any(normalized(t) in common for t in papers[k]) for k in assignment if assignment[k]==b)})
    all_source = {normalized(t) for ts in papers.values() for t in ts if normalized(t)}
    shared = all_source & external
    overlap.append({'pair':'source_labeled__source_unlabeled_test','stage':'source','shared_title_strings':len(shared),
        'left_affected_keys':sum(any(normalized(t) in shared for t in ts) for ts in papers.values()),
        'right_affected_keys':sum(any(normalized(t) in shared for t in ts) for ts in test.values())})
    original, masked, meta, assignments, excluded, title_rows = [], [], [], [], [], []
    term_counts = Counter(); retained_sets = {s:set() for s in sets}; selected_sets = {s:set() for s in sets}
    for k in sorted(pilot): excluded.append({'source_key':k,'reason':'previously_inspected_pilot','assigned_split':''})
    for key in sorted(assignment):
        part = assignment[key]; pid = ids[key]; raw_titles = papers[key]
        indexed = sorted(enumerate(raw_titles), key=lambda p:(norm(p[1]).casefold(), norm(p[1]), p[0]))
        seen = set(); available = []; dupe = missing = removed = 0
        for pos, title in indexed:
            n = norm(title); nk = normalized(title); reason = ''
            if not nk: missing += 1; reason = 'empty_or_no_word_characters'
            elif nk in seen: dupe += 1; reason = 'within_key_duplicate'
            else:
                seen.add(nk)
                if (part == 'validation' and nk in sets['train']) or (part == 'heldout' and (nk in sets['train'] or nk in sets['validation'])):
                    removed += 1; reason = 'cross_split_title_overlap'
                else: available.append((pos,title,n,nk)); retained_sets[part].add(nk)
            title_rows.append({'profile_id':pid,'source_title_position':pos,'original_title':title,'normalized_title':n,'overlap_key':nk,'exclusion_reason':reason})
        chosen = []; length = 0
        for item in available:
            added = len(item[2]) + (3 if chosen else 0)
            if len(chosen) >= 30 or length + added > 10000: break
            chosen.append(item); length += added
        text = ' | '.join(item[2] for item in chosen)
        strict, terms = mask(text, pattern)
        term_counts.update(norm(x).casefold() for x in terms)
        if pattern.search(strict): raise ValueError('Mask leaves a vocabulary match')
        usable = bool(re.search(r'\w', strict)) and bool(text)
        if not usable:
            excluded.append({'source_key':key,'reason':'empty_or_fully_masked_profile','assigned_split':part})
        else:
            selected_sets[part].update(item[3] for item in chosen)
            common = {'profile_id':pid, 'interests':'', 'skills':'', 'previous_projects':'', 'preferences':''}
            original.append({**common, 'background':text}); masked.append({**common, 'background':strict})
            assignments.append({'profile_id':pid,'source_key':key,'source_namespace':'local_oag_training_name_key','split':part})
        meta.append({'profile_id':pid,'split':part,'usable':str(usable).lower(),'source_title_count':len(raw_titles),'missing_title_count':missing,
            'within_key_duplicate_count':dupe,'cross_split_removed_count':removed,'eligible_title_count':len(available),'selected_title_count':len(chosen),
            'selection_truncated':str(len(chosen)<len(available)).lower(),'original_characters':len(text),'masked_characters':len(strict),
            'original_tokens':len(re.findall(r'\w+', text)),'retained_tokens':len(re.findall(r'\w+', strict)),
            'masked_occurrences':len(terms),'titles_affected':sum(bool(pattern.search(item[2])) for item in chosen)})
    for a,b in [('train','validation'),('train','heldout'),('validation','heldout')]:
        if retained_sets[a] & retained_sets[b] or selected_sets[a] & selected_sets[b]: raise ValueError('Cross-split title contamination')
        overlap.append({'pair':a+'__'+b,'stage':'after','shared_title_strings':0,'left_affected_keys':0,'right_affected_keys':0})
    # Reference labels are read only after all split and profile inputs have been fixed.
    annotations = load_mapping(raw/'t_author_interest.json'); training = load_training_text(raw/'training.txt')
    if annotations != training or set(annotations) != set(papers): raise ValueError('Source annotations, training blocks and paper keys differ')
    lookup = {x['source_label']:x['interest_id'] for x in cats}; positives = []; freqs = Counter()
    for row in assignments:
        key = row['source_key']; values = annotations[key]
        if len(values) != 3 or len(set(values)) != 3 or any(x not in lookup for x in values): raise ValueError('Invalid observed annotations: '+key)
        for index, label in enumerate(values):
            positives.append({'profile_id':row['profile_id'],'interest_id':lookup[label],'source_label':label,'source_position':index,'annotation_status':'source_observed','other_labels_status':'unjudged'})
            freqs[(lookup[label],row['split'])] += 1
    out.mkdir(parents=True)
    tables = {'candidate_interests.csv':(cats,['interest_id','source_label','normalized_label','source_vocabulary_version','source_provenance']),
        'split_assignments.csv':(assignments,['profile_id','source_key','source_namespace','split']),
        'profiles_original_titles.csv':(original,FIELDS),'profiles_masked.csv':(masked,FIELDS),
        'profile_metadata.csv':(meta,list(meta[0])), 'source_label_positives.csv':(positives,['profile_id','interest_id','source_label','source_position','annotation_status','other_labels_status']),
        'publication_titles.csv':(title_rows,['profile_id','source_title_position','original_title','normalized_title','overlap_key','exclusion_reason']),
        'publication_overlap_report.csv':(overlap,['pair','stage','shared_title_strings','left_affected_keys','right_affected_keys']),
        'excluded_records.csv':(excluded,['source_key','reason','assigned_split']),
        'label_frequencies.csv':([{'interest_id':c['interest_id'],'source_label':c['source_label'],**{p:freqs[(c['interest_id'],p)] for p in sets}} for c in cats],['interest_id','source_label','train','validation','heldout']),
        'masked_term_counts.csv':([{'matched_text_normalized':k,'occurrences':v} for k,v in sorted(term_counts.items())],['matched_text_normalized','occurrences'])}
    for name,(rows,fields) in tables.items(): write_csv(out/name,rows,fields)
    manifest = {'schema_version':'oag_interest_v1','seed':seed,'source_dir':'data/collected/raw_data', 'source_sha256':source_hashes,
        'frozen_manifest_sha256':FROZEN_HASH,'pilot_researchers_sha256':digest(PILOT),'task013_manifest_sha256':digest(AUDIT),
        'candidate_count':len(cats),'pilot_policy':'exclude_entirely','split_policy':'sha256(seed + NUL + source key), sorted; floor 70%, floor 15%, remainder',
        'split_counts':dict(sorted(Counter(x['split'] for x in assignments).items())), 'source_key_count':len(papers),'test_side_unlabeled_key_count':len(test),
        'positive_count':len(positives),'quarantined_count':sum(x['reason']=='empty_or_fully_masked_profile' for x in excluded),
        'title_overlap_policy':'validation removes train; heldout removes original train and validation; NFKC casefold punctuation-insensitive',
        'mask_policy':'fixed full vocabulary; NFKC whitespace; case-insensitive longest literal phrase with Unicode word boundaries; label independent',
        'title_selection_policy':'NFKC whitespace; sort by casefold title, title, position; deduplicate; first 30 and 10000 characters, complete titles',
        'annotations':'observed positive only; unmentioned candidates unjudged', 'python_version':platform.python_version(),
        'output_sha256':{name:digest(out/name) for name in sorted(tables)}}
    write_json(out/'manifest.json',manifest)
    validate(out, raw)
    return manifest


def validate(out, raw=RAW):
    out = Path(out); m = json.loads((out/'manifest.json').read_text(encoding='utf-8')); source = check_sources(raw)
    if source != m['source_sha256'] or digest(PILOT)!=m['pilot_researchers_sha256']: raise ValueError('Source changed')
    for name,h in m['output_sha256'].items():
        if digest(out/name)!=h: raise ValueError('Output hash mismatch: '+name)
    cats = read_csv(out/'candidate_interests.csv'); assignments = read_csv(out/'split_assignments.csv'); positives = read_csv(out/'source_label_positives.csv')
    masked = read_csv(out/'profiles_masked.csv'); originals = read_csv(out/'profiles_original_titles.csv'); titles = read_csv(out/'publication_titles.csv')
    if len(cats)!=m['candidate_count'] or cats!=candidates([x['source_label'] for x in cats]): raise ValueError('Candidate integrity error')
    ids = {x['profile_id'] for x in assignments}; keys = {x['source_key'] for x in assignments}
    pilot = {x['source_author_name'] for x in read_csv(PILOT)}
    if len(ids)!=len(assignments) or len(keys)!=len(assignments) or keys & pilot: raise ValueError('Duplicate key or pilot contamination')
    if any(x['profile_id']!='oag-internal:'+stable(x['source_key']) or x['split'] not in ('train','validation','heldout') for x in assignments): raise ValueError('Invalid split')
    if Counter(x['split'] for x in assignments)!=Counter(m['split_counts']): raise ValueError('Split counts mismatch')
    if {x['profile_id'] for x in masked}!=ids or {x['profile_id'] for x in originals}!=ids or len(masked)!=len(ids) or len(originals)!=len(ids): raise ValueError('Profile partition mismatch')
    pattern = mask_pattern([x['source_label'] for x in cats]); orig_by_id = {x['profile_id']:x for x in originals}
    for row in masked:
        if any(row[x] for x in FIELDS[2:]) or mask(orig_by_id[row['profile_id']]['background'],pattern)[0]!=row['background'] or pattern.search(row['background']): raise ValueError('Invalid masked profile')
    for row in originals:
        if any(row[x] for x in FIELDS[2:]): raise ValueError('Label or unsupported feature in input')
    cand = {x['interest_id']:x['source_label'] for x in cats}; counts = Counter(x['profile_id'] for x in positives)
    if set(counts)!=ids or any(v!=3 for v in counts.values()) or any(x['interest_id'] not in cand or cand[x['interest_id']]!=x['source_label'] or x['annotation_status']!='source_observed' or x['other_labels_status']!='unjudged' for x in positives): raise ValueError('Invalid partial annotations')
    if len({(x['profile_id'],x['interest_id']) for x in positives})!=len(positives): raise ValueError('Duplicate observed positive')
    groups = {p:set() for p in ('train','validation','heldout')}; split_by_id = {x['profile_id']:x['split'] for x in assignments}
    for t in titles:
        if t['profile_id'] in split_by_id and not t['exclusion_reason']: groups[split_by_id[t['profile_id']]].add(t['overlap_key'])
    if groups['train'] & groups['validation'] or groups['train'] & groups['heldout'] or groups['validation'] & groups['heldout']: raise ValueError('Cross-split title contamination')
    source_papers = load_mapping(Path(raw)/'t_author_paper.json')
    source_labels = load_mapping(Path(raw)/'t_author_interest.json')
    test_keys = load_mapping(Path(raw)/'p_author_paper_final.json')
    if keys & test_keys.keys(): raise ValueError('Unlabeled test key included as labeled')
    vocabulary = [x.strip() for x in (Path(raw)/'labels.txt').read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    if cats != candidates(vocabulary): raise ValueError('Candidate vocabulary differs from source')
    expected_split = splits(source_papers, pilot, m['seed'])
    if any(expected_split.get(x['source_key']) != x['split'] for x in assignments): raise ValueError('Split differs from deterministic policy')
    by_id = {x['profile_id']:x['source_key'] for x in assignments}
    for row in positives:
        key = by_id[row['profile_id']]; pos = int(row['source_position'])
        if pos not in (0,1,2) or source_labels[key][pos] != row['source_label']: raise ValueError('Annotation differs from source')
    if len({(r['profile_id'], r['source_position']) for r in positives}) != len(positives): raise ValueError('Duplicate annotation position')
    titles_by_id = defaultdict(list)
    title_counts = Counter()
    for row in titles:
        if row['profile_id'] in by_id:
            title_counts[row['profile_id']] += 1
            k = by_id[row['profile_id']]; i = int(row['source_title_position'])
            if i < 0 or i >= len(source_papers[k]) or source_papers[k][i] != row['original_title'] or norm(row['original_title']) != row['normalized_title'] or normalized(row['original_title']) != row['overlap_key']:
                raise ValueError('Title differs from source')
            if not row['exclusion_reason']: titles_by_id[row['profile_id']].append(row['normalized_title'])
    for pid in ids:
        if title_counts[pid] != len(source_papers[by_id[pid]]): raise ValueError('Incomplete title provenance')
        selected=[]; size=0
        for title in titles_by_id[pid]:
            added=len(title)+(3 if selected else 0)
            if len(selected)>=30 or size+added>10000: break
            selected.append(title); size+=added
        if ' | '.join(selected)!=orig_by_id[pid]['background']: raise ValueError('Profile differs from source title selection')
    return m
