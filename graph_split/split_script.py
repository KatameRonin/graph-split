import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import copy
import sys
import random
import collections as _collections
from collections.abc import Collection as _Collection
import functools as _functools
import hashlib as _hashlib
import json as _json
import math as _math
import operator as _operator

def remove_dups(df, graph_type='undirected'):
    """Keep the first row for each edge in a DataFrame.

    The DataFrame must contain `source` and `target`. The optional
    `edge_type` column is part of the key when removing exact duplicates
    in place. With `graph_type='undirected'`, a second pass keeps the
    first row for each unordered endpoint pair across all edge types.
    With `graph_type='directed'`, the endpoint order is part of the key.

    Return the deduplicated DataFrame with its original row labels.
    The undirected pass also adds `sorted_col1` and `sorted_col2` to the
    input DataFrame. Those columns are removed from the returned frame.
    """

    if 'edge_type' in df.columns:
        df.drop_duplicates(subset=['source', 'target', 'edge_type'], keep='first', inplace=True)
    else:
        df.drop_duplicates(subset=['source', 'target'], keep='first', inplace=True)

    if graph_type == 'undirected':
        df['sorted_col1'] = np.minimum(df['source'], df['target'])
        df['sorted_col2'] = np.maximum(df['source'], df['target'])

        # Drop duplicates based on the sorted columns
        df = df.drop_duplicates(subset=['sorted_col1', 'sorted_col2']).drop(
            columns=['sorted_col1', 'sorted_col2'])
    return df


def split_list(d_list, n_folds, seed):
    """Shuffle a list in place and divide it into `n_folds` groups.

    `d_list` is a list of items such as nodes, edges, or edge types.
    `n_folds` is a positive integer. `seed` initializes a local random
    generator. Use an integer for repeatability or `None` for a fresh seed.

    Return a dictionary from zero-based fold numbers to lists of items.
    Each fold gets `len(d_list) // n_folds` items, with any remainder
    assigned to the last fold. If there are fewer items than folds,
    all items go into the last fold.
    """
    #split in n_folds
    random.Random(seed).shuffle(d_list)

    split_size= int(len(d_list) / n_folds)
    folds= {i: d_list[split_size * i: split_size * (i + 1)] for i in range(n_folds-1)}
    folds[n_folds-1] = d_list[split_size*(n_folds-1):]

    return folds

def verify_split(df, train_idx, test_idx, split_type):
    """Check for overlap between the training and test sets.

    `df` is a DataFrame with `source` and `target` columns and an optional
    `edge_type` column. `train_idx` and `test_idx` are lists of integer
    positions for `df.iloc`. With `split_type='random'`, the keys are
    ordered endpoint pairs or typed triples when `edge_type` is present.
    The other split types check ordered pairs (`edge`), nodes in either
    endpoint column (`node`), or values in the required `edge_type`
    column (`edge_type`). An unrecognized split type skips the overlap
    check.

    Return `None`. Raise `AssertionError` if the selected keys overlap.
    """
    train_df = df.iloc[train_idx]
    test_df = df.iloc[test_idx]

    if split_type=='random':
        if 'edge_type' in df.columns:
            test_triplets = set(zip(test_df['source'],test_df['target'],test_df['edge_type']))
            train_triplets = set(zip(train_df['source'],train_df['target'],train_df['edge_type']))
            n_common = len(test_triplets.intersection(train_triplets))

        else:
            test_edges = set(zip(test_df['source'], test_df['target']))
            train_edges = set(zip(train_df['source'], train_df['target']))
            n_common = len(test_edges.intersection(train_edges))
        assert n_common == 0, print(f'error in {split_type} split')


    if split_type=='edge':
        test_edges = set(zip(test_df['source'],test_df['target']))
        train_edges = set(zip(train_df['source'],train_df['target']))
        n_common = len(test_edges.intersection(train_edges))
        assert n_common == 0, print(f'error in {split_type} based split')


    if split_type=='node':
        test_nodes = set(test_df['source']).union(set(test_df['target']))
        train_nodes = set(train_df['source']).union(set(train_df['target']))
        n_common = len(test_nodes.intersection(train_nodes))
        assert n_common == 0, print(f'error in {split_type} based split')


    if split_type=='edge_type':
        test_edge_type = set(test_df['edge_type'])
        train_edge_type = set(train_df['edge_type'])
        n_common = len(test_edge_type.intersection(train_edge_type))
        assert n_common == 0, print(f'error in {split_type} based split')


def split_random_train_test(df, test_frac, seed=None):
    """Create a random holdout from edge keys in a DataFrame.

    `df` has `source` and `target` columns. If it also has `edge_type`,
    sample unique (source, target, edge type) triples. Otherwise, sample
    from the list of ordered pairs, where repeated pairs can occur more
    than once. `test_frac` is the fraction of entries to sample from
    that list or from the unique triples. All rows matching a selected
    pair or triple go into test, so the fraction of test rows can differ.
    `seed` is an integer, a NumPy RandomState, or `None`.

    Return `(train_idx, test_idx)`, two lists of integer row positions
    for `df.iloc`. The function writes to `df["ID"]` and drops that
    column on return, even if it existed beforehand.
    """
    df['ID'] = list(range(len(df)))
    if 'edge_type' in df.columns:
        edges = list(set(zip(df['source'], df['target'], df['edge_type'])))
    else:
        edges = list(zip(df['source'], df['target']))
    # as I used set() to get unique edges, we will lose the initial order of edges. Hence, we need to sort the edges. Otherwise the same edges can appear in different
    # order in different runs, thus using random_state=int(e.g., 42) will not ensure the reproducible split each time on the same dataset.
    edges.sort()
    #split edges into train and test set
    train_edges, test_edges = train_test_split(edges, test_size=test_frac, random_state=seed)
    if 'edge_type' in df.columns:
        test_idx = list(df[df[['source','target','edge_type']].apply(tuple, axis=1).isin(test_edges)]['ID'])
    else:
        test_idx = list(df[df[['source','target']].apply(tuple, axis=1).isin(test_edges)]['ID'])

    # train_idx = list(df['ID'].drop(test_idx))
    train_idx = list(df['ID'][~df['ID'].isin(test_idx)])
    df.drop(columns='ID', inplace=True)

    return train_idx, test_idx

def split_edge_train_test(df, test_frac, seed=None):
    """Create a holdout grouped by ordered endpoint pair.

    `df` is a DataFrame with `source` and `target` columns.
    `test_frac` is the fraction of unique pairs assigned to test.
    `seed` is an integer, a NumPy RandomState, or `None`.
    Rows sharing a pair stay together across all edge types.

    Return `(train_idx, test_idx)`, two lists of integer row positions
    for `df.iloc`. The function writes to `df["ID"]` and drops that
    column on return, even if it existed beforehand.
    """

    df['ID'] = list(range(len(df)))

    edges = list(set(zip(df['source'], df['target'])))  #make sure that edges are unique.
    # as I used set() to get unique edges, we will lose the initial order of edges. Hence, we need to sort the edges. Otherwise the same edges can appear in different
    # order in different runs, thus using random_state=int(e.g., 42) will not ensure the reproducible split each time on the same dataset.
    edges.sort()
    #split edges into train and test set
    train_edges, test_edges = train_test_split(edges, test_size=test_frac, random_state=seed)

    test_idx = list(df[df[['source','target']].apply(tuple, axis=1).isin(test_edges)]['ID'])
    # train_idx = list(df['ID'].drop(test_idx))
    train_idx = list(df['ID'][~df['ID'].isin(test_idx)])
    df.drop(columns='ID', inplace=True)

    return train_idx, test_idx



def split_node_train_test(df, test_frac, seed=None):
    """Create a holdout with disjoint sets of training and test nodes.

    `df` is a DataFrame with `source` and `target` columns. Nodes from
    both columns form one pool. `test_frac` is the fraction of unique
    nodes assigned to test. `seed` is an integer, a NumPy RandomState,
    or `None`. Each partition includes edges with both endpoints in its
    node set. Edges that cross the two sets are omitted.

    Return `(train_idx, test_idx)`, two nonempty lists of integer row
    positions for `df.iloc`. The function writes to `df["ID"]` and drops
    that column on return, even if it existed beforehand. If either
    partition is empty, an integer seed causes `SystemExit`. Other
    seeds allow retries before the function exits.
    """
    df['ID'] = list(range(len(df)))

    nodes = list(set(df['source']).union(set(df['target'])))
    # as I used set() to get unique nodes, we will lose the initial order of nodes. Hence, we need to sort the nodes. Otherwise the same nodes can appear in different
    # order in different runs, thus using random_state=int(e.g., 42) will not ensure the reproducible split each time on the same dataset.
    nodes.sort()

    count=0
    while True:
        count+=1

        # split nodes into train and test set
        train_nodes, test_nodes = train_test_split(nodes, test_size=test_frac, random_state=seed)

        #both source and target has to be in test_nodes for a triplet or edge to be considered in test dataset.
        test_idx = list(df[(df['source'].isin(test_nodes)) & (df['target'].isin(test_nodes))]['ID'])

        train_idx = list(df[(df['source'].isin(train_nodes)) & (df['target'].isin(train_nodes))]['ID'])

        if (len(test_idx)>0) and (len(train_idx)>0): #make sure that we don't get empty test or train dataset
            break

        if isinstance(seed, (int)):
            print('Failed to split nodes such that train and test dataset are not empty. Try using random_state=None or np.random.RandomState or a different integer value than the current one ')
            sys.exit(1)

        if count>1000:
            print('Failed to split nodes such that train and test dataset are not empty. Tried 1000 times ')
            sys.exit(1)

    df.drop(columns='ID', inplace=True)
    return train_idx, test_idx




def split_edge_type_train_test(df, test_frac, seed=None):
    """Create a holdout grouped by edge type.

    `df` is an edge DataFrame with an `edge_type` column. `test_frac`
    is the fraction of unique edge types assigned to test. `seed` is an
    integer, a NumPy RandomState, or `None`. All rows with a selected type
    go into test, and the remaining rows go into training.

    Return `(train_idx, test_idx)`, two lists of integer row positions
    for `df.iloc`. The function writes to `df["ID"]` and drops that
    column on return, even if it existed beforehand.
    """
    df['ID'] = list(range(len(df)))

    edge_types = list(df['edge_type'].unique())
    edge_types.sort()


    # split nodes into train and test set
    train_edge_types, test_edge_types = train_test_split(edge_types, test_size=test_frac, random_state=seed)

    # both source and target has to be in test_nodes for a triplet or edge to be considered in test dataset.
    test_idx = list(df[(df['edge_type'].isin(test_edge_types))]['ID'])
    # train_idx = list(df['ID'].drop(test_idx))
    train_idx = list(df['ID'][~df['ID'].isin(test_idx)])

    df.drop(columns='ID', inplace=True)
    return train_idx, test_idx



def split_random_cv(df, n_folds, seed=None):
    """Create cross-validation folds from unique edge keys.

    `df` is a DataFrame with `source` and `target` columns and an optional
    `edge_type` column. Shuffle unique ordered pairs or, when edge types
    are present, unique (source, target, edge type) triples. Divide the keys
    into `n_folds` groups. `seed` is an integer or `None`.

    Return `(train_idx, val_idx)`, two dictionaries mapping zero-based
    fold numbers to lists of integer row positions for `df.iloc`. Each
    fold validates on rows with its keys and trains on the remaining rows.
    The function writes to `df["ID"]` and drops that column on return,
    even if it existed beforehand.
    """
    df['ID'] = list(range(len(df)))
    if 'edge_type' in df.columns:
        edges = list(set(zip(df['source'], df['target'], df['edge_type'])))  # list of tuples
    else:
        edges = list(set(zip(df['source'], df['target'])))  # list of tuples
    edges.sort()

    # prepare train and val split
    edge_folds = split_list(edges, n_folds, seed=seed)

    if 'edge_type' in df.columns:
        df_split = {i: df[df[['source', 'target','edge_type']].apply(tuple, axis=1).isin(edge_folds[i])] for i in range(n_folds)}
    else:
        df_split = {i: df[df[['source', 'target']].apply(tuple, axis=1).isin(edge_folds[i])] for i in range(n_folds)}

    train_idx = {}
    val_idx = {}
    for i in range(n_folds):
        val_idx[i] = list(df_split[i]['ID'])
        # train_idx[i] = list(df['ID'].drop(val_idx[i]))
        train_idx[i] = list(df['ID'][~df['ID'].isin(val_idx[i])])

    df.drop(columns='ID', inplace=True)

    return train_idx, val_idx


def split_edge_cv(df, n_folds, seed=None):
    """Create cross-validation folds grouped by ordered endpoint pair.

    `df` is a DataFrame with `source` and `target` columns. Divide its
    unique pairs into `n_folds` groups after shuffling them with the local
    generator initialized by `seed` (an integer or `None`). Rows with the
    same pair stay together across all edge types.

    Return `(train_idx, val_idx)`, two dictionaries mapping zero-based
    fold numbers to lists of integer row positions for `df.iloc`. Each
    fold validates on rows with its pairs and trains on the remaining rows.
    The function writes to `df["ID"]` and drops that column on return,
    even if it existed beforehand.
    """
    df['ID'] = list(range(len(df)))

    edges = list(set(zip(df['source'], df['target'])))  # list of tuples
    edges.sort()

    #prepare train and val split
    edge_folds = split_list(edges, n_folds, seed=seed)

    df_split = {i: df[df[['source','target']].apply(tuple, axis=1).isin(edge_folds[i])] for i in range(n_folds)}

    train_idx = {}
    val_idx = {}
    for i in range(n_folds):
        val_idx[i] = list(df_split[i]['ID'])
        # train_idx[i] = list(df['ID'].drop(val_idx[i]))
        train_idx[i] = list(df['ID'][~df['ID'].isin(val_idx[i])])

    df.drop(columns='ID', inplace=True)

    return train_idx, val_idx



def split_node_cv(df, n_folds, seed=None):
    """Create cross-validation folds grouped by node.

    `df` is a DataFrame with `source` and `target` columns. Pool the
    unique nodes from both columns and divide them into `n_folds` groups
    after shuffling with `seed` (an integer or `None`).

    Return `(train_idx, val_idx)`, two dictionaries mapping zero-based
    fold numbers to lists of integer row positions for `df.iloc`. For
    each fold, validation edges have both endpoints in the fold and
    training edges have both outside it. Edges with one endpoint in the
    fold are omitted from that split. Either list may be empty.
    The function writes to `df["ID"]` and drops that column on return,
    even if it existed beforehand.
    """

    df['ID'] = list(range(len(df)))

    nodes = list(set(df['source']).union(set(df['target']))) # list of tuples
    nodes.sort()

    # now create 5 folds from the remaining drug and use each fold as val and the rest as train
    node_folds = split_list(nodes, n_folds, seed)

    df_split = {i: df[(df['source'].isin(node_folds[i])) & (df['target'].isin(node_folds[i]))]  for i in range(n_folds)}

    train_idx = {}
    val_idx = {}
    for i in range(n_folds):
        val_idx[i] = list(df_split[i]['ID'])
        train_df = df[~(df['source'].isin(node_folds[i]) | df['target'].isin(node_folds[i]))]
        train_idx[i] = list(train_df['ID'])

    df.drop(columns='ID', inplace=True)

    return train_idx, val_idx




def split_edge_type_cv(df, n_folds, seed=None):
    """Create cross-validation folds grouped by edge type.

    `df` is an edge DataFrame with an `edge_type` column. Divide its
    unique edge types into `n_folds` groups after shuffling them with the
    local generator initialized by `seed` (an integer or `None`).

    Return `(train_idx, val_idx)`, two dictionaries mapping zero-based
    fold numbers to lists of integer row positions for `df.iloc`. Each
    fold validates on rows with its edge types and trains on the remaining
    rows. The function writes to `df["ID"]` and drops that column on
    return, even if it existed beforehand.
    """
    df['ID'] = list(range(len(df)))

    edge_types = list(df['edge_type'].unique())# list of strings
    edge_types.sort()

    # now create 5 folds from the remaining drug and use each fold as val and the rest as train
    edge_type_folds = split_list(edge_types, n_folds, seed)

    df_split = {i: df[df['edge_type'].isin(edge_type_folds[i])]  for i in range(n_folds)}

    train_idx = {}
    val_idx = {}
    for i in range(n_folds):
        val_idx[i] = list(df_split[i]['ID'])
        # train_idx[i] = list(df['ID'].drop(val_idx[i]))
        train_idx[i] = list(df['ID'][~df['ID'].isin(val_idx[i])])

    df.drop(columns='ID', inplace=True)

    return train_idx, val_idx

def split_train_test(df, split_type, test_frac, seed=None):
    """Create and verify a single train/test split of a graph.

    `df` is a DataFrame with `source` and `target` columns. Pass
    deduplicated edges and include `edge_type` for a type-based split.
    `split_type` selects the grouping key. Use `random` for edge keys
    that include the type when present, `edge` for ordered endpoint pairs,
    `node` for nodes in either endpoint column, or `edge_type` for types.
    `test_frac` is the fraction of grouping units assigned to test.
    `seed` is an integer, a NumPy RandomState, or `None`.

    Return `(train_idx, test_idx)`, two lists of integer row positions for
    `df.iloc`. Node splits omit edges that cross the partitions. The
    splitter writes to `df["ID"]` and drops that column on return, even
    if it existed beforehand. Verification raises `AssertionError` if
    the relevant keys overlap.
    """
    split_type_2_function_map = {'random': split_random_train_test ,'node': split_node_train_test, 'edge': split_edge_train_test, 'edge_type': split_edge_type_train_test}
    train_idx, test_idx = split_type_2_function_map[split_type](df, test_frac, seed=seed)
    verify_split(df, train_idx, test_idx, split_type)
    return train_idx, test_idx

def split_cv(df, split_type, n_folds, seed=None):
    """Create and verify cross-validation folds for a graph.

    `df` is a DataFrame with `source` and `target` columns. Pass
    deduplicated edges and include `edge_type` for a type-based split.
    Use `split_type='random'` to group by edge keys that include the type
    when present, `'edge'` for ordered pairs, `'node'` for nodes in either
    endpoint column, or `'edge_type'` for types. `n_folds` is the number
    of folds, and `seed` is an integer or `None`.

    Return `(train_idx, val_idx)`, two dictionaries mapping zero-based
    fold numbers to lists of integer row positions for `df.iloc`.
    For node folds, edges with one endpoint in the held-out node set are
    omitted from that fold. Folds can be empty. The splitter writes to
    `df["ID"]` and drops that column on return, even if it existed
    beforehand. Verification raises `AssertionError` if keys overlap
    between training and validation in any fold.
    """
    split_type_2_function_map = {'random': split_random_cv ,'node': split_node_cv, 'edge': split_edge_cv, 'edge_type': split_edge_type_cv}
    train_idx, test_idx = split_type_2_function_map[split_type](df, n_folds, seed=seed)

    for i in range(n_folds):
        verify_split(df, train_idx[i], test_idx[i], split_type)
    return train_idx, test_idx

def generate_negative_samples(df, graph_type='directed', anchor='source', seed=None):
    """Sample missing directed edges by holding each source fixed.

    `df` is a DataFrame of positive edges with exactly two columns,
    `source` and `target`. The supported settings are
    `graph_type='directed'` and `anchor='source'`. `seed` initializes
    a local random generator for each source. Use an integer for
    repeatability or `None` for a fresh seed.

    For each source, sample targets without replacement from all observed
    targets after excluding its existing partners. The requested count is
    the number of input rows for that source, capped at the number of
    eligible targets.

    Return a DataFrame with `source` and `target` columns containing the
    sampled edges. Extra input columns or unsupported graph and anchor
    settings raise `SystemExit`.
    """

    #works for directed, anchor based graph without edgetype.
    if df.shape[1]>2:
        exit('Error: Not implemented for extra information on edges except for source and target. ')

    all_sampled_sources = []
    all_sampled_targets = []

    if (graph_type=='directed') and (anchor=='source'):
        init_sample_space = set(df['target'].unique())

        source_wise_targets = df.groupby('source').agg(target_list= ('target', lambda x:set(x)), count = ('target', 'size')).reset_index()
        source_wise_targets['target_list'] = source_wise_targets['target_list'].apply(lambda x: sorted(init_sample_space.difference(x)))

        for i, row in source_wise_targets.iterrows():
            sample_count = min(row['count'], len(row['target_list']))
            all_sampled_targets.extend(list(random.Random(seed).sample(row['target_list'],sample_count)))
            all_sampled_sources.extend([row['source']]*sample_count)
        negative_df = pd.DataFrame({'source': all_sampled_sources, 'target': all_sampled_targets})

        return negative_df
    else:
        exit('Error: current code only works for graph_type= directed, anchor=source. ')


_PARTITIONS = ("train", "validation", "test")


def _record_pairs(records, source_key, target_key):
    """Return one ordered endpoint pair per record, in input order.

    `records` is a nonempty list of dictionaries. `source_key` and
    `target_key` are the field names for the two endpoints. Raise
    `ValueError` if a record is invalid or an endpoint is missing,
    blank, or a value other than a string.
    """
    if not isinstance(records, list) or not records:
        raise ValueError("records must be a nonempty list of dictionaries")
    pairs = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"record {index}: expected a dictionary")
        pair = (record.get(source_key), record.get(target_key))
        for field, value in zip((source_key, target_key), pair):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"record {index}: {field} must be a nonempty string")
        pairs.append(pair)
    return pairs


def split_units(units, fractions=(0.8, 0.1, 0.1), seed=42):
    """Split sorted unique units into train, validation, and test lists.

    Reserve test first, then validation from the remaining units. Use the
    same seed at both stages and raise if any partition would be empty.
    Units must be hashable and sortable.
    """
    try:
        fractions = tuple(float(value) for value in fractions)
    except (TypeError, ValueError) as error:
        raise ValueError("fractions must contain three positive numbers summing to one") from error
    if (
        len(fractions) != 3
        or any(not 0 < value < 1 for value in fractions)
        or not _math.isclose(sum(fractions), 1.0, rel_tol=0, abs_tol=1e-12)
    ):
        raise ValueError("fractions must contain three positive numbers summing to one")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    units = sorted(set(units))
    train_fraction, validation_fraction, test_fraction = fractions
    try:
        remaining, test = train_test_split(units, test_size=test_fraction, random_state=seed)
        train, validation = train_test_split(
            remaining, test_size=validation_fraction / (train_fraction + validation_fraction),
            random_state=seed,
        )
    except ValueError as error:
        raise ValueError(
            f"insufficient input: {len(units)} unique splitting units cannot "
            f"produce nonempty train/validation/test with {fractions}"
        ) from error
    return dict(zip(_PARTITIONS, (train, validation, test)))


def split_records(
    records, *, group_by="pair", source_key="source", target_key="target",
    fractions=(0.8, 0.1, 0.1), seed=42,
):
    """Split a list of record dictionaries into train, validation, and test.

    Each record is a JSON-compatible dictionary with nonempty string
    endpoints under `source_key` and `target_key`. The train/test and
    cross-validation split functions take pandas DataFrames.

    `group_by` is `"pair"`, `"source"`, or `"target"`. Each unique key
    on the selected side, or each unique ordered pair, goes into exactly
    one partition. All rows for a pair stay together, including duplicates.
    `fractions` contains three positive numbers summing to one, in train,
    validation, test order. The fractions apply to unique pairs or
    unique endpoint IDs on the selected side. The two holdout sizes
    round up, with test split off first and validation sampled from
    the remainder. The same integer `seed` in `[0, 2**32)` is used
    at both stages.

    Return a dictionary with `train`, `validation`, and `test` keys and
    lists of original row positions. Rows are ordered by endpoint pair.
    Rows for the same pair are sorted by their JSON representation with
    keys sorted. Raise `ValueError` if the inputs cannot produce three
    nonempty partitions.
    """
    pairs = _record_pairs(records, source_key, target_key)
    if group_by not in ("pair", "source", "target"):
        raise ValueError("group_by must be pair, source, or target")
    positions_by_pair = _collections.defaultdict(list)
    for position, pair in enumerate(pairs):
        positions_by_pair[pair].append(position)
    endpoint_index = 1 if group_by == "target" else 0
    group_by_pair = {
        pair: pair if group_by == "pair" else pair[endpoint_index]
        for pair in positions_by_pair
    }
    partitions = split_units(group_by_pair.values(), fractions, seed)
    partition_by_group = {
        group: name for name, groups in partitions.items()
        for group in groups
    }
    indices = {name: [] for name in _PARTITIONS}
    for pair, positions in sorted(positions_by_pair.items()):
        if len(positions) > 1:
            positions.sort(key=lambda index: _json.dumps(records[index], sort_keys=True))
        indices[partition_by_group[group_by_pair[pair]]].extend(positions)
    _verify_record_split(pairs, indices, group_by)
    return indices


def verify_record_split(
    records, indices, *, group_by="pair", source_key="source", target_key="target",
):
    """Verify three-way coverage and group isolation for record dictionaries.

    Supply the same record list, endpoint field names, and grouping mode
    as for `split_records`, and a mapping from `train`, `validation`,
    and `test` to lists of zero-based positions. Every position must
    appear exactly once, and ordered pairs must stay together. With
    `group_by="source"` or `"target"`, the selected endpoint must also
    stay within one partition.

    Return a dictionary with `nonempty_partitions`, `complete_assignment`,
    and `pair_disjointness` all set to `True`. The
    `selected_side_disjointness` value is `True` for source or target
    grouping and `None` for pair grouping. Raise `ValueError` if a
    partition is empty or a coverage or isolation check fails.
    """
    pairs = _record_pairs(records, source_key, target_key)
    if group_by not in ("pair", "source", "target"):
        raise ValueError("group_by must be pair, source, or target")
    return _verify_record_split(pairs, indices, group_by)


def _verify_record_split(pairs, indices, group_by):
    """Check partition coverage and grouping for an ordered list of pairs.

    `pairs` contains one endpoint tuple per original row. `indices`
    maps partition names to lists of original row positions. `group_by`
    is the validated grouping mode (`pair`, `source`, or `target`).

    Return the validation flags documented by `verify_record_split`.
    Raise `ValueError` if a check fails.
    """
    if set(indices) != set(_PARTITIONS) or any(not indices[name] for name in _PARTITIONS):
        raise ValueError("expected nonempty train, validation and test index lists")
    flat = [index for name in _PARTITIONS for index in indices[name]]
    if (
        any(isinstance(index, bool) or not isinstance(index, int) for index in flat)
        or _collections.Counter(flat) != _collections.Counter(range(len(pairs)))
    ):
        raise ValueError("each original record position must be assigned exactly once")

    pair_owner, endpoint_owner = {}, {}
    endpoint_index = 1 if group_by == "target" else 0
    for name in _PARTITIONS:
        for index in indices[name]:
            pair = pairs[index]
            if pair_owner.setdefault(pair, name) != name:
                raise ValueError("resolved pair occurs in multiple partitions")
            if group_by != "pair" and endpoint_owner.setdefault(pair[endpoint_index], name) != name:
                raise ValueError("selected-side endpoint occurs in multiple partitions")
    return {
        "nonempty_partitions": True,
        "complete_assignment": True,
        "pair_disjointness": True,
        "selected_side_disjointness": True if group_by != "pair" else None,
    }


# Negative sampling for partitioned records, adapted from vhxbench.


class SamplingError(ValueError):
    """Report a candidate shortage, assignment failure, or resource limit."""

    def __init__(self, kind, partition, source, requested, available, **details):
        """Store the failure kind, affected quota, and any additional diagnostics."""
        self.diagnostics = dict(
            kind=kind, partition=partition, source=source,
            requested_count=requested, available_candidate_count=available, **details,
        )
        super().__init__(_json.dumps(self.diagnostics, sort_keys=True))


def sampling_seed(seed, name):
    """Return the stable seed for a partition or a named source-level draw."""
    digest = _hashlib.sha256(f"{seed}:{name}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _sampling_context(partitions, known_positive_records, group_by, source_key, target_key):
    """Validate the positive record partition and group distinct targets by source."""
    if set(partitions) != set(_PARTITIONS):
        raise ValueError("expected train, validation and test partitions")
    records = [row for name in _PARTITIONS for row in partitions[name]]
    known = set(_record_pairs(known_positive_records, source_key, target_key))
    pairs = _record_pairs(records, source_key, target_key)
    for row in [*known_positive_records, *records]:
        if "label" in row and (type(row["label"]) is not int or row["label"] != 1):
            raise ValueError("positive inputs may only have absent labels or integer label 1")

    def record_counts(rows):
        """Count full record contents so repeated evidence must match exactly."""
        return _collections.Counter(
            _hashlib.sha256(_json.dumps(row, sort_keys=True).encode()).digest()
            for row in rows
        )

    if set(pairs) != known or record_counts(records) != record_counts(known_positive_records):
        raise ValueError("split records must exactly partition the complete positive dataset")
    indices = {}
    offset = 0
    for name in _PARTITIONS:
        size = len(partitions[name])
        indices[name] = list(range(offset, offset + size))
        offset += size
    if group_by not in ("pair", "source", "target"):
        raise ValueError("group_by must be pair, source, or target")
    _verify_record_split(pairs, indices, group_by)

    groups = {}
    for name in _PARTITIONS:
        sources = _collections.defaultdict(list)
        for source, target in sorted({pairs[i] for i in indices[name]}):
            sources[source].append(target)
        groups[name] = dict(sources)
    return known, groups


def _sampling_parameters(
    ratio, seed=42, degree_tolerance=0, max_candidate_edges=2_000_000,
    max_search_steps=10_000_000,
):
    """Validate sampling quotas, degree tolerance, seed, and resource limits."""
    for name, value in (
        ("negatives_per_positive", ratio), ("max_candidate_edges", max_candidate_edges),
        ("max_search_steps", max_search_steps),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if (
        isinstance(degree_tolerance, bool) or not isinstance(degree_tolerance, (int, float))
        or not _math.isfinite(degree_tolerance) or degree_tolerance < 0
    ):
        raise ValueError("degree_tolerance must be finite and nonnegative")


def _candidate_pools(known, groups, allowed_targets):
    """Build frozen per-partition source pools from local targets and exclusions."""
    known_targets = _collections.defaultdict(set)
    for source, target in known:
        known_targets[source].add(target)
    if allowed_targets is not None and not callable(allowed_targets):
        if set(allowed_targets) != set(groups) or any(
            set(allowed_targets[name]) != set(groups[name]) for name in groups
        ):
            raise ValueError("allowed_targets must cover every source in every partition")
        for sources in allowed_targets.values():
            for eligible in sources.values():
                if not isinstance(eligible, _Collection) or isinstance(eligible, (str, bytes)):
                    raise ValueError("eligible target IDs must be provided as collections")

    targets = {
        name: {target for originals in sources.values() for target in originals}
        for name, sources in groups.items()
    }

    @_functools.lru_cache(maxsize=len(_PARTITIONS))
    def candidates(name, source):
        """Return a frozen candidate set for the requested partition and source."""
        eligible = targets[name] - known_targets[source]
        if allowed_targets is not None:
            targets_for_source = (allowed_targets(name, source) if callable(allowed_targets)
                                  else allowed_targets[name][source])
            eligible.intersection_update(targets_for_source)
        return frozenset(eligible)

    return candidates


def subset_capacities(pools, *, count=len):
    """Return candidate-union capacities for every nonempty partition subset.

    Pools are sets, or another representation supporting union via `|`.
    For bit masks, supply a count function that counts the populated bits.
    Subsets follow the input mapping's order.
    """
    names = list(pools)
    capacities = []
    for mask in range(1, 1 << len(names)):
        subset = [name for index, name in enumerate(names) if mask & (1 << index)]
        union = _functools.reduce(_operator.or_, (pools[name] for name in subset))
        capacities.append((subset, count(union)))
    return capacities


def _sampling_availability(groups, pools, ratio):
    """Report local quotas and exact joint capacity for shared source pools."""
    violations = []
    partitions = {}
    for name, sources in groups.items():
        partitions[name] = {
            source: dict(required=ratio * len(targets), available=len(pools(name, source)))
            for source, targets in sources.items()
        }
    for source in sorted(set().union(*(set(sources) for sources in groups.values()))):
        active = {name: pools(name, source) for name in _PARTITIONS if source in groups[name]}
        for names, available in subset_capacities(active):
            required = sum(partitions[name][source]["required"] for name in names)
            if available < required:
                violations.append(dict(source=source, partitions=names, required=required,
                                       available=available, shortfall=required - available))
    return dict(partitions=partitions, joint=dict(feasible=not violations, violations=violations))


def _draw_partition(name, sources, pools, ratio, seed, assigned):
    """Draw one partition's fixed-source negatives using frozen candidate pools."""
    negatives = []
    for source, targets in sources.items():
        candidates = sorted(target for target in pools(name, source)
                            if (source, target) not in assigned)
        required = ratio * len(targets)
        if len(candidates) < required:
            raise SamplingError("insufficient_candidates", name, source, required, len(candidates))
        negatives.extend(
            (source, target) for target in random.Random(seed).sample(candidates, required)
        )
    return negatives


def sample_random_pairs(positive_pairs, known_positive_pairs, *, negatives_per_positive=1,
                        seed=42, excluded_pairs=(), allowed_targets=None, partition="provided_records"):
    """Sample one partition of ordered endpoint pairs without replacement.

    Inputs are collections of hashable `(source, target)` tuples. The known
    positives must include the partition pairs. Quotas count distinct positive
    pairs, and candidate targets must occur in this partition. Supply previous
    negative pairs via `excluded_pairs` and optionally limit candidates with
    `allowed_targets(source)`, a callable returning eligible target IDs.
    Return sampled endpoint tuples; raise SamplingError on a shortage.
    """
    _sampling_parameters(negatives_per_positive, seed)
    pairs, known = set(positive_pairs), set(known_positive_pairs)
    if not pairs or not pairs <= known:
        raise ValueError("partition positives must be included in complete known positives")
    sources = _collections.defaultdict(list)
    for source, target in sorted(pairs):
        sources[source].append(target)
    def restrictions(name, source):
        return allowed_targets(source)

    pools = _candidate_pools(known, {partition: sources},
                             restrictions if allowed_targets is not None else None)
    return _draw_partition(partition, sources, pools, negatives_per_positive, seed, set(excluded_pairs))


def _sample_shared_pools(groups, pools, ratio, seed):
    """Draw fixed-source negatives in partition order and report joint capacity."""
    availability = _sampling_availability(groups, pools, ratio)
    result, assigned = {}, set()
    for name, sources in groups.items():
        partition_seed = sampling_seed(seed, name) % 2**32
        try:
            negatives = _draw_partition(name, sources, pools, ratio, partition_seed, assigned)
        except SamplingError as shortage:
            info = shortage.diagnostics
            feasible = availability["joint"]["feasible"]
            kind = "sequential_assignment_failure" if feasible else "insufficient_candidates"
            error = SamplingError(kind, name, info["source"], info["requested_count"],
                                  info["available_candidate_count"], joint_mathematically_feasible=feasible)
            error.availability = availability
            raise error from shortage
        result[name] = negatives
        assigned.update(negatives)
    return result, {"availability": availability}


def _sample_degree_matched(groups, pools, ratio, tolerance, seed, max_edges, max_steps):
    """Match each positive target to distinct negative targets of similar degree."""
    negatives, origins, assigned = {}, {}, set()
    for name, sources in groups.items():
        rng = random.Random(sampling_seed(seed, name))
        degrees = _collections.Counter(target for targets in sources.values() for target in targets)
        partition_origins = {}
        try:
            for source, targets in sources.items():
                available = sorted(target for target in pools(name, source)
                                   if (source, target) not in assigned)
                candidates, edge_count = {}, 0
                for target in targets:
                    eligible = [other for other in available
                                if abs(degrees[other] - degrees[target]) / degrees[target] <= tolerance]
                    if len(eligible) < ratio:
                        raise SamplingError("insufficient_candidates", name, source, ratio, len(eligible),
                                            origin=(source, target), degree_tolerance=tolerance)
                    edge_count += len(eligible)
                    if edge_count + len(targets) * ratio > max_edges:
                        raise SamplingError("resource_limit", name, source, len(targets) * ratio,
                                            len(eligible), origin=(source, target), limit=max_edges)
                    candidates[target] = eligible
                matching = _match_degree_slots(candidates, ratio, rng, partition=name,
                                              source=source, tolerance=tolerance, max_steps=max_steps)
                for original, replacement in matching:
                    pair = (source, replacement)
                    partition_origins[pair] = (source, original)
                    assigned.add(pair)
        except SamplingError as error:
            error.diagnostics["sampling_progress"] = {
                "completed_partition_counts": {key: len(rows) for key, rows in negatives.items()},
                "aborted_partition": name,
                "discarded_partition_records": len(partition_origins),
            }
            error.args = (_json.dumps(error.diagnostics, sort_keys=True),)
            raise
        negatives[name] = sorted(partition_origins)
        origins[name] = partition_origins
    return negatives, {"origins": origins}


def _verify_sampled_pairs(groups, pools, negatives, ratio, origins=None, retained=None, tolerance=None):
    """Check endpoint pools, uniqueness, quotas, and any per-origin degree constraint."""
    seen = set()
    for name, sources in groups.items():
        expected = _collections.Counter()
        for source, targets in sources.items():
            for target in targets:
                edge = (source, target)
                if retained is None or edge in retained[name]:
                    expected[edge if origins is not None else source] += ratio
        if retained is not None:
            positive_pairs = {(source, target) for source, targets in sources.items() for target in targets}
            if set(retained[name]) - positive_pairs:
                raise ValueError(f"{name}: retained groups include unknown positive pairs")
        if origins is not None and set(origins[name]) != set(negatives[name]):
            raise ValueError(f"{name}: origins must cover every negative pair")
        degrees = _collections.Counter(target for targets in sources.values() for target in targets)
        actual = _collections.Counter()
        for pair in negatives[name]:
            source, target = pair
            if pair in seen or source not in sources or target not in pools(name, source):
                raise ValueError(f"{name}: duplicate or ineligible negative pair")
            seen.add(pair)
            if origins is None:
                actual[source] += 1
                continue
            original = origins[name][pair]
            if original[0] != source or original not in expected:
                raise ValueError(f"{name}: invalid negative origin")
            if tolerance is not None:
                original_degree = degrees[original[1]]
                if abs(degrees[target] - original_degree) / original_degree > tolerance:
                    raise ValueError(f"{name}: negative target degree is outside tolerance")
            actual[original] += 1
        if actual != expected:
            raise ValueError(f"{name}: negative quotas do not match the positive groups")


def sample_partitions(
    partitions, known_positive_records, *, method="degree-matched",
    group_by="pair", source_key="source", target_key="target",
    negatives_per_positive=1, seed=42, degree_tolerance=.1,
    infeasible_policy="strict", max_candidate_edges=2_000_000,
    max_search_steps=10_000_000,
):
    """Sample partition-local negatives by random draw or degree matching.

    `partitions` maps train, validation, and test to lists of record
    dictionaries. Those lists must exactly partition `known_positive_records`,
    including repeated records. Endpoint fields and `group_by` follow
    `split_records`. The original sampler takes a two-column DataFrame.
    An input label, when present, must be integer 1.

    Keep each source fixed, exclude all known positives, and give each
    unique positive `negatives_per_positive` negatives without reusing a
    negative pair across partitions. `method="degree-matched"` compares
    target degrees within each partition using a relative `degree_tolerance`.
    Set `infeasible_policy="drop"` to allow dropping whole degree-matched
    positive groups. The integer seed controls deterministic draws. The
    resource limits bound candidate storage and work for degree matching.

    Return `(negatives, diagnostics)`. Negatives map partition names to
    lists of `(source, target)` tuples. Diagnostics include availability
    for random sampling, origins for degree matching, and retained groups
    and drop details when filtering. The `origins` field maps partition
    names to dictionaries mapping each negative pair to its positive
    origin. The `retained` field maps partitions to sets of positive
    pairs. Raise `SamplingError` on an unmet strict quota or a resource
    limit.
    """
    if method not in ("random", "degree-matched"):
        raise ValueError("method must be random or degree-matched")
    if infeasible_policy not in ("strict", "drop"):
        raise ValueError("infeasible_policy must be strict or drop")
    if infeasible_policy == "drop" and method != "degree-matched":
        raise ValueError("drop policy requires degree-matched sampling")
    ratio = negatives_per_positive
    tolerance = degree_tolerance if method == "degree-matched" else 0
    if method == "random":
        _sampling_parameters(ratio, seed)
    else:
        _sampling_parameters(ratio, seed, tolerance, max_candidate_edges, max_search_steps)
    known, groups = _sampling_context(
        partitions, known_positive_records, group_by, source_key, target_key
    )
    pools = _candidate_pools(known, groups, None)
    if method == "random":
        negatives, diagnostics = _sample_shared_pools(groups, pools, ratio, seed)
    elif infeasible_policy == "drop":
        negatives, diagnostics = _sample_filtered_degree(
            groups, pools, ratio, tolerance, seed, max_candidate_edges, max_search_steps
        )
    else:
        negatives, diagnostics = _sample_degree_matched(
            groups, pools, ratio, tolerance, seed, max_candidate_edges, max_search_steps
        )
    _verify_sampled_pairs(groups, pools, negatives, ratio, diagnostics.get("origins"),
                          diagnostics.get("retained"), tolerance if method == "degree-matched" else None)
    return negatives, diagnostics


def sample_dissimilarity_partitions(
    partitions, known_positive_records, allowed_targets, *, group_by="pair",
    source_key="source", target_key="target", negatives_per_positive=1, seed=42,
    infeasible_policy="strict", max_candidate_edges=2_000_000,
    max_search_steps=100_000_000,
):
    """Sample negatives using eligibility supplied by a similarity-evidence caller.

    Supply the same record lists and endpoint fields as for `sample_partitions`.
    `allowed_targets` maps each partition to a dictionary from every positive
    source in that partition to a collection of its eligible target IDs,
    such as a set. A callable taking a partition and source may supply
    eligible targets on demand. The caller interprets similarity evidence and supplies
    the resulting eligibility. Candidates must also occur in the local
    target pool and cannot be any known positive.

    The integer seed controls draws. The ratio counts unique positive pairs.
    Strict mode processes partitions in order and fails on a shortage. Drop
    mode considers whole positive groups across all partitions of each source
    and uses the original eligibility pools after dropping. Its candidate
    and search limits abort the run if exceeded.

    Return `(negatives, diagnostics)`, with partitioned lists of endpoint
    tuples. Strict diagnostics give joint availability. Drop diagnostics
    include retained groups, origins, and drop details in the same format
    as `sample_partitions`. Raise `SamplingError` for an unmet strict quota
    or a resource limit.
    """
    if allowed_targets is None:
        raise ValueError("dissimilarity sampling requires allowed_targets")
    if infeasible_policy not in ("strict", "drop"):
        raise ValueError("infeasible_policy must be strict or drop")
    ratio = negatives_per_positive
    if infeasible_policy == "strict":
        _sampling_parameters(ratio, seed)
    else:
        _sampling_parameters(ratio, seed, 0, max_candidate_edges, max_search_steps)
    known, groups = _sampling_context(
        partitions, known_positive_records, group_by, source_key, target_key
    )
    pools = _candidate_pools(known, groups, allowed_targets)
    if infeasible_policy == "strict":
        negatives, diagnostics = _sample_shared_pools(groups, pools, ratio, seed)
    else:
        negatives, diagnostics = _sample_filtered_shared(
            groups, pools, ratio, seed, max_candidate_edges, max_search_steps
        )
    _verify_sampled_pairs(groups, pools, negatives, ratio, diagnostics.get("origins"),
                          diagnostics.get("retained"))
    return negatives, diagnostics


def _augment_slot(root, candidates, owners, assignments, work_left, *, shared=False):
    """Try to assign one slot by breadth-first search.

    Slots are pairs of an origin and a slot number. The candidate mapping
    maps origins to ordered target lists. Owners and assignments are the
    current matching, updated only if the search finds a free target.
    With `shared=True`, the search visits each candidate list object
    at most once.

    Return `(witness, work)`, where a failed exhaustive search reports
    its visited slots and targets. A successful assignment has no
    witness. If `work` exceeds `work_left`, the search stopped at the
    budget before determining whether an assignment exists.
    """
    queue = _collections.deque([root])
    visited_slots, visited_targets, visited_lists = {root}, set(), set()
    previous = {}
    work = 0
    free = None
    while queue and free is None:
        slot = queue.popleft()
        eligible = candidates[slot[0]]
        if shared:
            if id(eligible) in visited_lists:
                continue
            visited_lists.add(id(eligible))
        for target in eligible:
            work += 1
            if work > work_left:
                return None, work
            if target in visited_targets:
                continue
            visited_targets.add(target)
            previous[target] = slot
            if target not in owners:
                free = target
                break
            owner = owners[target]
            if owner not in visited_slots:
                visited_slots.add(owner)
                queue.append(owner)

    if free is None:
        return (visited_slots, visited_targets), work
    while free is not None:
        slot = previous[free]
        old = assignments.get(slot)
        owners[free] = slot
        assignments[slot] = free
        free = old
    return None, work


def _match_degree_slots(candidates, ratio, rng, *, partition, source, tolerance, max_steps):
    """Assign `ratio` distinct replacement targets to each positive target.

    `candidates` maps original targets to ordered candidate lists.
    `rng` is a Random instance. The partition, source and degree
    tolerance identify the search in diagnostics. `max_steps` caps
    candidate visits. Return sorted (original, replacement) pairs.
    Raise `SamplingError` on an infeasible match or a search limit.
    """
    slots = [(target, index) for target in sorted(candidates) for index in range(ratio)]
    rng.shuffle(slots)
    ordered = {}
    for target in sorted(candidates):
        ordered[target] = list(candidates[target])
        rng.shuffle(ordered[target])

    owners, assignments = {}, {}
    remaining = max_steps
    for slot in slots:
        failure, work = _augment_slot(slot, ordered, owners, assignments, remaining)
        remaining -= work
        if remaining < 0:
            raise SamplingError("search_limit", partition, source, ratio, len(candidates[slot[0]]),
                                origin=(source, slot[0]), degree_tolerance=tolerance, limit=max_steps)
        if failure is not None:
            visited, targets = failure
            origins = sorted({origin for origin, _ in visited})
            raise SamplingError("insufficient_candidates", partition, source, ratio * len(origins),
                                len(targets), origin=(source, slot[0]), degree_tolerance=tolerance,
                                deficient_origins=[(source, origin) for origin in origins])
    return sorted((origin, target) for (origin, _), target in assignments.items())


def _retain_degree_groups(order, candidates, ratio, *, source, tolerance, max_steps):
    """Assign complete positive groups to distinct targets in the given order.

    `order` lists (partition, original target) groups. `candidates`
    maps each group to an ordered list of eligible targets. Commit
    all `ratio` slots for a group or roll back the tentative assignment.
    The source and tolerance identify failures, and `max_steps` caps
    candidate visits.

    Return the retained groups, dropped-group diagnostics, a mapping
    from (group, slot) to target, and the work performed. Exceeding
    the work budget raises `SamplingError`.
    """
    owners, assignments = {}, {}
    retained, dropped = [], []
    remaining = max_steps
    for order_index, origin in enumerate(order):
        name, target = origin
        available = len(candidates[origin])
        details = dict(partition=name, source=source, target=target, order_index=order_index,
                       available_candidates=available, requested=ratio)
        if available < ratio:
            dropped.append(dict(details, reason="individual_candidate_shortage"))
            continue

        old_owners, old_assignments = owners.copy(), assignments.copy()
        for index in range(ratio):
            failure, work = _augment_slot((origin, index), candidates, owners, assignments,
                                          remaining, shared=True)
            remaining -= work
            if remaining < 0:
                raise SamplingError("search_limit", name, source, ratio, available,
                                    origin=(source, target), degree_tolerance=tolerance, limit=max_steps)
            if failure is not None:
                visited, targets = failure
                dropped.append(dict(
                    details, reason="combined_assignment_constraint", witness_slots=len(visited),
                    witness_candidate_union=len(targets),
                    witness_origins=sorted({item for item, _ in visited}),
                ))
                owners, assignments = old_owners, old_assignments
                break
        else:
            retained.append(origin)
    return retained, dropped, assignments, max_steps - remaining


def _assign_shared_pool_slots(pools, demand, rng, *, source, max_steps):
    """Fill feasible partition quotas, reassigning targets when needed.

    `pools` maps partitions to sets of eligible targets. `demand` maps
    the same partitions to their nonnegative quotas. Supply a Random
    instance, source ID for diagnostics, and a work budget.

    Return a partition-to-assigned-target-set mapping and the work
    performed. Raise `SamplingError` if the search exceeds its budget.
    """
    names = sorted(pools)
    decks = {name: sorted(pools[name]) for name in names}
    for name in names:
        rng.shuffle(decks[name])
    cursor = dict.fromkeys(names, 0)
    assigned = {name: set() for name in names}
    owners = {}
    requests = [name for name in names for _ in range(demand[name])]
    rng.shuffle(requests)
    steps = 0
    for root in requests:
        queue = _collections.deque([root])
        visited, previous = {root}, {}
        found = None
        while queue and found is None:
            name = queue.popleft()
            while cursor[name] < len(decks[name]):
                target = decks[name][cursor[name]]
                cursor[name] += 1
                steps += 1
                if steps > max_steps:
                    raise SamplingError("search_limit", root, source, demand[root], len(pools[root]),
                                        limit=max_steps)
                if target not in owners:
                    found = name, target
                    break
            if found is not None:
                break
            neighbors = [other for other in names if other not in visited]
            rng.shuffle(neighbors)
            for other in neighbors:
                steps += min(len(pools[name]), len(assigned[other]))
                if steps > max_steps:
                    raise SamplingError("search_limit", root, source, demand[root], len(pools[root]),
                                        limit=max_steps)
                shared = pools[name] & assigned[other]
                if shared:
                    target = rng.choice(sorted(shared))
                    visited.add(other)
                    previous[other] = name, target
                    queue.append(other)
        if found is None:
            raise RuntimeError("feasible joint quota could not be assigned")
        name, target = found
        while True:
            assigned[name].add(target)
            owners[target] = name
            if name == root:
                break
            parent, stolen = previous[name]
            assigned[name].remove(stolen)
            name, target = parent, stolen

    if any(len(assigned[name]) != demand[name] for name in names) or len(owners) != len(requests):
        raise RuntimeError("joint assignment did not satisfy all quotas uniquely")
    return assigned, steps


def _groups_by_source(groups):
    """List each source's partition and positive target groups."""
    by_source = _collections.defaultdict(list)
    for name, sources in groups.items():
        for source, targets in sources.items():
            by_source[source].extend((name, target) for target in targets)
    return by_source


def _sample_filtered_degree(groups, pools, ratio, tolerance, seed, max_edges, max_steps):
    """Retain degree-matched positive groups that fit a joint assignment."""
    degrees = {
        name: _collections.Counter(target for targets in sources.values() for target in targets)
        for name, sources in groups.items()
    }
    degree_pools = {
        name: {
            degree: {target for target, other_degree in values.items()
                     if abs(other_degree - degree) / degree <= tolerance}
            for degree in set(values.values())
        }
        for name, values in degrees.items()
    }
    kept = {name: set() for name in _PARTITIONS}
    origins = {name: {} for name in _PARTITIONS}
    dropped = {name: [] for name in _PARTITIONS}
    order_indices, anchors = {}, {}
    for source, source_groups in sorted(_groups_by_source(groups).items()):
        rng = random.Random(sampling_seed(seed, "drop:" + source))
        order = sorted(source_groups)
        rng.shuffle(order)
        order_indices[source] = {group: index for index, group in enumerate(order)}
        candidates, neighborhoods, size = {}, {}, 0
        for name, target in order:
            degree = degrees[name][target]
            key = name, degree
            if key not in neighborhoods:
                eligible = sorted(pools(name, source) & degree_pools[name][degree])
                rng.shuffle(eligible)
                neighborhoods[key] = eligible
            eligible = neighborhoods[key]
            candidates[name, target] = eligible
            size += len(eligible) + ratio
            if size > max_edges:
                raise SamplingError("resource_limit", name, source, ratio, len(eligible),
                                    origin=(source, target), limit=max_edges)
        retained, rejected, matching, steps = _retain_degree_groups(
            order, candidates, ratio, source=source, tolerance=tolerance, max_steps=max_steps
        )
        anchors[source] = dict(original_groups=len(order), retained_groups=len(retained),
                               dropped_groups=len(rejected), logical_edges_plus_slots=size,
                               search_steps=steps, seed=sampling_seed(seed, "drop:" + source))
        for drop in rejected:
            dropped[drop["partition"]].append(drop)
        for name, target in retained:
            kept[name].add((source, target))
        for ((name, target), _), replacement in matching.items():
            origins[name][source, replacement] = (source, target)
    return {name: sorted(origins[name]) for name in _PARTITIONS}, dict(
        retained=kept, origins=origins, dropped=dropped, order_indices=order_indices, anchors=anchors,
    )


def _sample_filtered_shared(groups, pools, ratio, seed, max_edges, max_steps):
    """Retain and assign whole groups across shared similarity-eligible pools."""
    kept = {name: set() for name in _PARTITIONS}
    origins = {name: {} for name in _PARTITIONS}
    dropped = {name: [] for name in _PARTITIONS}
    order_indices, anchors = {}, {}
    for source, source_groups in sorted(_groups_by_source(groups).items()):
        # Seed namespace is retained for compatibility with vhxbench draws.
        rng = random.Random(sampling_seed(seed, "dissimilarity-drop:" + source))
        order = sorted(source_groups)
        rng.shuffle(order)
        order_indices[source] = {group: index for index, group in enumerate(order)}
        active = {name: pools(name, source) for name in _PARTITIONS if source in groups[name]}
        capacities = subset_capacities(active)
        demand = dict.fromkeys(active, 0)
        retained = {name: [] for name in active}
        for index, (name, target) in enumerate(order):
            details = dict(partition=name, source=source, target=target, order_index=index,
                           requested=ratio, available_candidates=len(active[name]))
            if len(active[name]) < ratio:
                dropped[name].append(dict(details, reason="individual_candidate_shortage"))
                continue
            demand[name] += ratio
            violations = []
            for names, capacity in capacities:
                required = sum(demand[other] for other in names)
                if capacity < required:
                    violations.append((names, capacity, required))
            if violations:
                names, capacity, required = min(violations, key=lambda row: row[1] - row[2])
                dropped[name].append(dict(
                    details, reason="combined_assignment_constraint", witness_partitions=names,
                    witness_required_slots=required, witness_candidate_union=capacity,
                    tentative_retained_group_counts={key: count // ratio for key, count in demand.items()},
                ))
                demand[name] -= ratio
                continue
            retained[name].append(target)
            kept[name].add((source, target))

        pool_size = sum(map(len, active.values()))
        if pool_size + sum(demand.values()) > max_edges:
            raise SamplingError("resource_limit", next(iter(active)), source, sum(demand.values()),
                                pool_size, limit=max_edges)
        allocated, steps = _assign_shared_pool_slots(active, demand, rng, source=source, max_steps=max_steps)
        retained_counts = {name: len(targets) for name, targets in retained.items()}
        total_retained = sum(retained_counts.values())
        anchors[source] = dict(original_groups=len(order), retained_groups=total_retained,
                               dropped_groups=len(order) - total_retained, retained_by_partition=retained_counts,
                               shared_candidates_plus_slots=pool_size + sum(demand.values()), assignment_work=steps)
        for name, targets in retained.items():
            replacements = sorted(allocated[name])
            rng.shuffle(replacements)
            for index, target in enumerate(targets):
                for replacement in replacements[index * ratio : (index + 1) * ratio]:
                    origins[name][source, replacement] = (source, target)
    return {name: sorted(origins[name]) for name in _PARTITIONS}, dict(
        retained=kept, origins=origins, dropped=dropped, order_indices=order_indices, anchors=anchors,
    )
