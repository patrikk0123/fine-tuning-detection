from fine_tuning_detection.origin_tracer import LayerAggregation, build_result


def test_inspects_only_the_layers_with_the_sharpest_drop() -> None:
    layer_ranks = {index: 99 for index in range(10)}
    layer_ranks[7] = 16
    layer_peaks = {index: 0.1 for index in range(10)}
    layer_peaks[7] = 9.0

    result = build_result(layer_ranks, layer_peaks, top_layer_fraction=0.1)

    assert result.top_layers == [(7, 16)]
    assert result.estimated_rank == 16


def test_median_outvotes_a_single_wrong_layer() -> None:
    layer_ranks = {0: 32, 1: 32, 2: 2, 3: 32}
    layer_peaks = {0: 5.0, 1: 4.0, 2: 3.0, 3: 0.1}

    result = build_result(layer_ranks, layer_peaks, top_layer_fraction=0.75)

    assert result.estimated_rank == 32
    assert result.rank_variation == 30


def test_rank_variation_spans_only_the_selected_layers() -> None:
    layer_ranks = {0: 20, 1: 16, 2: 18, 3: 40}
    layer_peaks = {0: 5.0, 1: 4.0, 2: 3.0, 3: 0.1}

    result = build_result(layer_ranks, layer_peaks, top_layer_fraction=0.75)

    assert result.rank_variation == 4


def test_min_aggregation_takes_the_smallest_selected_rank() -> None:
    layer_ranks = {0: 20, 1: 16, 2: 18, 3: 40}
    layer_peaks = {0: 5.0, 1: 4.0, 2: 3.0, 3: 0.1}

    result = build_result(
        layer_ranks, layer_peaks, 0.75, aggregation=LayerAggregation.min
    )

    assert result.estimated_rank == 16


def test_picks_top_layers_only_from_the_candidates() -> None:
    layer_ranks = {0: 245, 1: 16, 2: 16}
    layer_peaks = {0: 24.6, 1: 9.0, 2: 8.0}

    result = build_result(layer_ranks, layer_peaks, 0.5, candidate_layers=[1, 2])

    assert result.top_layers == [(1, 16)]
    assert result.layer_ranks == layer_ranks


def test_skips_layers_with_a_nan_peak() -> None:
    layer_ranks = {0: 151, 1: 256, 2: 256}
    layer_peaks = {0: float("nan"), 1: 9.0, 2: 8.0}

    result = build_result(layer_ranks, layer_peaks, 0.5)

    assert result.top_layers == [(1, 256)]
    assert result.estimated_rank == 256


def test_always_inspects_at_least_one_layer() -> None:
    result = build_result({0: 8, 1: 12}, {0: 1.0, 1: 5.0}, top_layer_fraction=0.0)

    assert result.top_layers == [(1, 12)]
    assert result.estimated_rank == 12
