import re
from pathlib import Path

import pandas as pd

REPOS = {'validation': 'PaulineLi/QuantiPhy-validation', 'test': 'PaulineLi/QuantiPhy'}
VIDEO_EXTS = ('.mp4', '.avi', '.mov', '.webm', '.mkv')


def normalize(path):
    df = pd.read_csv(path, dtype={'video_id': str})
    if 'id' not in df:
        for col in ['question_id', 'index', 'Unnamed: 0']:
            if col in df:
                df = df.rename(columns={col: 'id'})
                break
    if 'id' not in df:
        raise ValueError('CSV must carry official question identifiers (id, question_id, index, or Unnamed: 0)')
    if 'prior' not in df and 'ground_truth_prior' in df:
        df = df.rename(columns={'ground_truth_prior': 'prior'})
    if 'answer' not in df and 'ground_truth_posterior' in df:
        df = df.rename(columns={'ground_truth_posterior': 'answer'})
    need = {'id','video_id','question','prior','video_type','inference_type'}
    if need - set(df):
        raise ValueError(f'Missing CSV columns: {need-set(df)}')
    df['id'] = df.id.astype(str)
    if df.id.duplicated().any():
        raise ValueError('Duplicate question IDs')
    if df[['video_id','question','prior']].isna().any().any():
        raise ValueError('Missing question, video or physical prior')
    df['video_id'] = df.video_id.str.strip()
    if df.video_id.eq('').any():
        raise ValueError('Empty video ID')
    df['category'] = df.inference_type.astype(str).str[0] + df.video_type.astype(str).str[1]
    # Extra diagnostic taxonomy. Official category remains authoritative.
    df['dimension']=df.video_type.astype(str).str[1]+'D'
    df['prior_kind']=df.video_type.astype(str).str[0].map({'S':'size','V':'velocity','A':'acceleration'}).fillna('unknown')
    def target_kind(r):
        if str(r.inference_type)[-1]=='S':
            return 'size_or_static'
        q=str(r.question).lower()
        if re.search(r'acceleration|gravity|deceleration',q):
            return 'acceleration'
        if re.search(r'velocity|speed',q):
            return 'velocity'
        return 'other_dynamic'
    df['target_kind']=df.apply(target_kind,axis=1)
    return df


def smoke_sample(df, limit=16, seed=42):
    groups = [g.sample(frac=1, random_state=seed) for _,g in df.groupby(['category','inference_type'], dropna=False)]
    chosen = []
    for i in range(max(map(len,groups))):
        for g in groups:
            if i < len(g):
                chosen.append(g.iloc[i].id)
                if len(chosen) >= limit:
                    return df.set_index('id').loc[chosen].reset_index()
    return df.set_index('id').loc[chosen].reset_index()


def video_index(files):
    """Map canonical IDs to original paths, following CAW/IIIXR/JX resolution.

    The official validation snapshot stores ' captured_0041x.mp4' (leading
    space). Strip only the lookup key, never the actual Hub/download path.
    Reject ambiguous canonical names instead of silently picking a video.
    """
    paths = {}
    for f in files:
        p = Path(Path(f).name.strip())
        if p.suffix.lower() not in VIDEO_EXTS:
            continue
        key = p.stem.strip()
        if key in paths and paths[key] != f:
            raise ValueError(f'Ambiguous video basename: {key!r}: {paths[key]!s}, {f!s}')
        paths[key] = f
    return paths


def resolve_videos(root):
    return video_index(p for p in Path(root).rglob('*') if p.is_file())


def fetch(split, dest, limit=None, seed=42, csv_name=None, metadata=None):
    from huggingface_hub import HfApi, hf_hub_download
    repo = REPOS[split]
    files = HfApi().list_repo_files(repo, repo_type='dataset')
    dest = Path(dest)
    candidates = [f for f in files if f.endswith('.csv') and 'submission' not in f.lower()]
    if csv_name is None:
        expected = ['validation_dataset.csv','quantiphy_validation.csv'] if split=='validation' else ['test_dataset.csv','quantiphy_test.csv','quantiphy.csv']
        csv_name = next((f for e in expected for f in candidates if Path(f).name.lower()==e), None)
        if csv_name is None and len(candidates)==1:
            csv_name = candidates[0]
    if metadata is None and csv_name not in candidates:
        raise ValueError(f'Set csv_name explicitly; candidates={candidates}')
    download = lambda f: hf_hub_download(repo, f, repo_type='dataset', local_dir=dest)
    df = normalize(metadata or download(csv_name))
    selected = smoke_sample(df, limit, seed) if limit else df
    video_files = video_index(files)
    missing = set(selected.video_id)-set(video_files)
    if missing:
        raise ValueError(f'No matching video files: {sorted(missing)[:20]}')
    for vid in selected.video_id.unique():
        download(video_files[vid])
    out = dest / ('smoke.csv' if limit else 'full.csv')
    selected.to_csv(out,index=False)
    return out
