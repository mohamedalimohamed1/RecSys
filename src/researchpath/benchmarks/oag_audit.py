"""Conservative, non-judgmental OAG interest and catalogue audit helpers."""
import json
import re
import unicodedata
from collections import Counter,defaultdict
from pathlib import Path

RAW_FILES=('t_author_interest.json','t_author_paper.json','p_author_paper_final.json','training.txt','task2_test_final.txt','labels.txt','papers.txt','scholar_final.txt')
CATEGORIES={'direct_topical_correspondence','broader_or_narrower','ambiguous','no_demonstrated_correspondence','unavailable_evidence'}
STOP={'and','the','for','with','using','based','from','into','data','systems','system','method','methods','research','study','analysis','approach','network','learning'}

def discover_raw(directory):
    directory=Path(directory);missing=[x for x in RAW_FILES if not (directory/x).is_file()]
    if missing:raise FileNotFoundError('Missing OAG source files: '+', '.join(missing))
    return [directory/x for x in RAW_FILES]

def normalized(value):
    return ' '.join(re.sub(r'[^\w]+',' ',unicodedata.normalize('NFKC',value).casefold()).split())

def load_mapping(path):
    with Path(path).open(encoding='utf-8-sig') as f:value=json.load(f)
    if not isinstance(value,dict):raise ValueError(f'{path}: expected object')
    for key,items in value.items():
        if not isinstance(key,str) or not key.strip() or not isinstance(items,list) or any(not isinstance(x,str) or not x.strip() for x in items):raise ValueError(f'{path}: invalid key or string array')
    return value

def load_training_text(path):
    text=Path(path).read_text(encoding='utf-8-sig');result={}
    for block in re.split(r'\n\s*\n',text.strip()):
        lines=block.splitlines()
        if len(lines)!=2:raise ValueError('training text must contain name/label blocks')
        key=lines[0].strip();labels=[x.strip() for x in lines[1].split(',')]
        if not key or key in result or not labels or any(not x for x in labels):raise ValueError('invalid or duplicate training record')
        result[key]=labels
    return result

def summarize_annotations(mapping):
    if not isinstance(mapping,dict):raise ValueError('expected name-to-label mapping')
    frequency=Counter();raw_frequency=Counter();edges=0;duplicate_edges=0;labels_per=[];label_scholars=defaultdict(set)
    for scholar,labels in mapping.items():
        if not isinstance(scholar,str) or not scholar.strip() or not isinstance(labels,list) or any(not isinstance(x,str) or not x.strip() for x in labels):raise ValueError('invalid scholar or label list')
        edges+=len(labels);raw_frequency.update(labels);unique=set(labels);duplicate_edges+=len(labels)-len(unique);labels_per.append(len(unique))
        for label in unique:frequency[label]+=1;label_scholars[label].add(scholar)
    return {'scholars':len(mapping),'annotation_rows':edges,'distinct_scholar_label_pairs':sum(frequency.values()),'duplicate_pairs':duplicate_edges,'frequency':frequency,'raw_frequency':raw_frequency,'labels_per_scholar':labels_per,'label_scholars':label_scholars}

def mapping_candidate(label,direction):
    title=direction.get('title','');tags=direction.get('research_area_tags_json','')
    if not label or not title or not tags:return ('unavailable_evidence','Label, title or topic tags are unavailable.')
    try:topics=json.loads(tags)
    except (TypeError,ValueError) as exc:raise ValueError('Malformed direction topics JSON') from exc
    if not isinstance(topics,list) or any(not isinstance(x,str) for x in topics):raise ValueError('Direction topics must be a string array')
    norm=normalized(label);title_norm=normalized(title)
    if norm==title_norm:return ('direct_topical_correspondence','Normalized interest exactly equals the direction title; proposed topical correspondence only.')
    if norm in {normalized(t) for t in topics}:
        return ('broader_or_narrower','Interest exactly matches a catalogue topic tag; the full direction includes additional scope.')
    left={x for x in norm.split() if len(x)>=4 and x not in STOP};right={x for x in title_norm.split() if len(x)>=4 and x not in STOP}
    overlap=sorted(left&right)
    if overlap:return ('ambiguous','Shared title token(s): '+', '.join(overlap)+'; lexical overlap does not establish scope or relevance.')
    return ('no_demonstrated_correspondence','No correspondence demonstrated by the limited exact-tag/title-token rules; not a negative relevance judgment.')

def validate_category(value):
    if value not in CATEGORIES:raise ValueError('Unknown mapping category')
    return value

def coverage(mapping_rows,label_scholars,direction_ids):
    seen=set();result={}
    for did in direction_ids:
        rows=[r for r in mapping_rows if r['direction_id']==did]
        counts=Counter();scholars=defaultdict(set)
        for row in rows:
            pair=(row['interest_label_original'],did)
            if pair in seen:raise ValueError('duplicate label-direction candidate')
            seen.add(pair);cat=validate_category(row['mapping_category']);counts[cat]+=1;scholars[cat].update(label_scholars.get(row['interest_label_original'],set()))
        result[did]={'labels':counts,'scholars':scholars}
    return result
