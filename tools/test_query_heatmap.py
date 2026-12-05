"""Quick CPU-only regression checks for query scoring and semantic maps."""

import numpy as np
import pytest
import torch

from modules.inference import GeoSearchInference
from tools.plot_query_heatmap import hexagon_values, plot_query_heatmap


class _FakeProcessor:
    def tokenizer(self, queries, **kwargs):
        return {'input_ids': [[1, 2, 3] for _ in queries]}

    def __call__(self, *, text, **kwargs):
        return {'input_ids': torch.ones((len(text), 3), dtype=torch.long),
                'attention_mask': torch.ones((len(text), 3), dtype=torch.long)}


class _FakeModel:
    def encode_text(self, inputs):
        return torch.tensor([[1.0, 0.5, -0.3]]).repeat(len(inputs['input_ids']), 1)


@pytest.mark.parametrize('aggregation', ['mean', 'max'])
@pytest.mark.parametrize('context_mix', [0.0, 0.4, 1.0])
@pytest.mark.parametrize('subset', [False, True])
def test_all_scores_match_topk_and_selected_coordinates(aggregation, context_mix, subset):
    rng = np.random.default_rng(17)
    index = torch.tensor(rng.normal(size=(9, 6, 3)), dtype=torch.float16)
    raw = torch.tensor(rng.normal(size=(9, 6, 3)), dtype=torch.float16)
    search = object.__new__(GeoSearchInference)
    search.index = {'embeddings': index, 'raw_embeddings': raw}
    search.records = [{'image_id': str(i), 'latitude': float(i + 1),
                       'longitude': float(-30 + i)} for i in range(len(index))]
    search.gallery_indices = [1, 4, 7] if subset else range(len(index))
    search.gallery_count = len(search.gallery_indices)
    search.reference_chunk_size = 2
    search.text_batch_size = 4
    search.text_limit = 20
    search.processor = _FakeProcessor()
    search.model = _FakeModel()
    search.torch = torch
    search.device = 'cpu'
    search.aggregation = aggregation
    search.context_mix = context_mix
    search.semantic_view_mode = 'all'
    search.semantic_token_mix = None

    full = search.score_locations('forest', top_k=2)
    top = search.retrieve('forest', top_k=2)
    assert full['matches'] == top
    assert full['scores'].shape == (search.gallery_count,)
    assert full['coordinates'].shape == (search.gallery_count, 2)
    assert np.isfinite(full['scores']).all()
    for pos, index_id in enumerate(search.gallery_indices):
        assert np.array_equal(full['coordinates'][pos], [-30 + index_id, index_id + 1])

    query = torch.nn.functional.normalize(_FakeModel().encode_text({'input_ids': [0]}), dim=-1)
    expected = []
    for i in search.gallery_indices:
        score = search._text_retrieval_scores(query, index[i:i + 1].float()).item()
        raw_score = search._text_similarity(query, raw[i:i + 1].float()).item()
        expected.append(context_mix * score + (1 - context_mix) * raw_score)
    assert np.allclose(full['scores'], expected, atol=1e-6)
    assert [row['image_id'] for row in full['matches']] == [
        str(search.gallery_indices[i]) for i in np.argsort(expected)[::-1][:2]]


def test_hexagon_uses_all_points_and_normalizes_density():
    # 100 panoramas and 10 panoramas in two widely separated occupied cells.
    coords = np.array([[60., 50.]] * 100 + [[-60., -50.]] * 10)
    scores = np.array([0.9] * 100 + [0.1] * 10)
    offsets, counts, affinity, stats = hexagon_values(
        coords, scores, grid=40, prior_count=0, smoothing=0)
    assert stats['panoramas'] == 110
    assert counts.sum() == 110
    assert sorted(counts.tolist()) == [10, 100]
    assert affinity[np.argmax(offsets[:, 0])] > affinity[np.argmin(offsets[:, 0])]


def test_prior_shrinks_sparse_hexagons():
    coords = np.array([[50., 20.]] + [[-50., -20.]] * 10)
    scores = np.array([2.] + [0.] * 10)
    offsets, counts, unshrunk, _ = hexagon_values(coords, scores, 30, 0, 0)
    _, _, shrunk, _ = hexagon_values(coords, scores, 30, 3, 0)
    sparse = int(np.argmin(counts))
    assert np.isclose(shrunk[sparse], unshrunk[sparse] / 4)


def test_plot_exports_and_invalid_inputs(tmp_path):
    points = np.array([[-10, 10], [-10, 10], [50, 40], [1800, 20]])
    scores = np.array([2., 3., 0., 5.])
    _, counts, values, stats = hexagon_values(points, scores, 40)
    assert stats['excluded'] == 1
    assert counts.sum() == 3
    assert np.isfinite(values).all()
    fig, paths = plot_query_heatmap(points, scores, 'forest on hills',
                                     grid=40, land_path=None, output_dir=tmp_path,
                                     top_matches=[{'longitude': 50., 'latitude': 40.}])
    assert {path.suffix for path in paths} == {'.svg', '.png'}
    assert all(path.stat().st_size > 0 for path in paths)
    import matplotlib.pyplot as plt
    plt.close(fig)
    with pytest.raises(ValueError, match='Non-finite'):
        hexagon_values(points, np.array([1., 2., np.nan, 4.]), 40)
    with pytest.raises(ValueError, match='coordinates'):
        hexagon_values(points.T, scores, 40)
